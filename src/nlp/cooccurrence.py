"""
src/nlp/cooccurrence.py
========================
Analyse de co-occurrences gène-maladie dans les textes biomédicaux.

Qu'est-ce que la co-occurrence ?
La co-occurrence de deux entités (gène A et maladie B) dans le même
contexte textuel est un signal statistique fort d'une relation biologique
potentielle. Plus deux entités co-occurrent souvent, plus l'association
est probable.

Fenêtre de co-occurrence :
Une "fenêtre" définit le contexte considéré :
- Phrase complète : co-occurrence si dans la même phrase
- Fenêtre fixe (±k tokens) : les k tokens autour de chaque entité
- Paragraphe : toute la section
- Document : tout l'article (moins précis)

Métriques de co-occurrence :
1. Fréquence brute : n(A,B) — nombre d'articles où A et B co-occurrent
2. PMI (Pointwise Mutual Information) :
   PMI(A,B) = log[ P(A,B) / (P(A) × P(B)) ]
   → Mesure si A et B co-occurrent plus que le hasard
3. NPMI (Normalized PMI) : [-1, 1], normalisé pour la comparaison
4. Jaccard : |A∩B| / |A∪B|

Références:
- Church & Hanks (1990) : Word association norms, MI, and lexicography
- Hearst (1999) : Untangling text data mining
"""

import math
import logging
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════
# STRUCTURES DE DONNÉES
# ════════════════════════════════════════════════════════════

@dataclass
class CooccurrencePair:
    """
    Représente une paire de co-occurrence entre un gène et une maladie.
    
    Attributes:
        entity1     : Premier terme (ex: gène "BRCA1")
        entity2     : Deuxième terme (ex: maladie "breast cancer")
        entity1_type: Type de l'entité 1 ("GENE" ou "DISEASE")
        entity2_type: Type de l'entité 2
        count       : Nombre d'articles où ils co-occurrent
        pmi         : Pointwise Mutual Information
        npmi        : Normalized PMI [-1, 1]
        jaccard     : Indice de Jaccard
        articles    : Liste des PMIDs où ils co-occurrent
    """
    entity1: str
    entity2: str
    entity1_type: str
    entity2_type: str
    count: int
    pmi: float
    npmi: float
    jaccard: float
    articles: List[str]
    confidence: float = 0.0


# ════════════════════════════════════════════════════════════
# ANALYSEUR DE CO-OCCURRENCES
# ════════════════════════════════════════════════════════════

class CooccurrenceAnalyzer:
    """
    Analyse les co-occurrences entre gènes et maladies dans un corpus.
    
    Approche :
    1. Pour chaque article, identifier les gènes et maladies mentionnés
    2. Compter combien d'articles mentionnent A, B, et (A et B ensemble)
    3. Calculer les métriques statistiques (PMI, NPMI, Jaccard)
    4. Filtrer par seuil pour ne garder que les associations significatives
    
    Args:
        window_size: Taille de la fenêtre (0 = niveau document)
        min_count: Co-occurrence minimum pour être considéré
        min_pmi: PMI minimum (filtrer les associations faibles)
    """

    def __init__(
        self,
        window_size: int = 10,    # Fenêtre de ±10 tokens
        min_count: int = 2,       # Au moins 2 co-occurrences
        min_pmi: float = 0.0      # PMI positif
    ):
        self.window_size = window_size
        self.min_count = min_count
        self.min_pmi = min_pmi

        # Compteurs
        self._gene_counts: Counter = Counter()
        self._disease_counts: Counter = Counter()
        self._cooccurrence_counts: Counter = Counter()  # (gene, disease) → count
        self._gene_articles: Dict[str, Set[str]] = defaultdict(set)
        self._disease_articles: Dict[str, Set[str]] = defaultdict(set)
        self._pair_articles: Dict[Tuple, Set[str]] = defaultdict(set)
        self._total_documents: int = 0

        logger.info(f"CooccurrenceAnalyzer: window={window_size}, min_count={min_count}")

    # ── Ajout de documents ────────────────────────────────

    def add_document(
        self,
        article_id: str,
        text: str,
        genes: List[str],
        diseases: List[str],
        tokens: Optional[List[str]] = None
    ):
        """
        Ajoute un document au corpus et met à jour les compteurs.
        
        Mode "document level" (window_size=0) :
        Si un gène et une maladie sont dans le même document,
        c'est une co-occurrence.
        
        Mode "window level" (window_size>0) :
        Co-occurrence seulement si dans une fenêtre de ±k tokens.
        Plus précis mais nécessite les tokens avec positions.
        
        Args:
            article_id: Identifiant unique de l'article (PMID)
            text: Texte complet
            genes: Liste des gènes détectés
            diseases: Liste des maladies détectées
            tokens: Tokens avec position (pour mode fenêtre)
        """
        self._total_documents += 1

        # Normaliser (mettre en minuscules pour les maladies)
        genes_norm = [g.upper() for g in genes]
        diseases_norm = [d.lower() for d in diseases]

        # Déduplication (chaque entité compte une fois par document)
        genes_unique = list(set(genes_norm))
        diseases_unique = list(set(diseases_norm))

        # Mettre à jour les compteurs individuels
        for gene in genes_unique:
            self._gene_counts[gene] += 1
            self._gene_articles[gene].add(article_id)

        for disease in diseases_unique:
            self._disease_counts[disease] += 1
            self._disease_articles[disease].add(article_id)

        # Mettre à jour les co-occurrences
        if self.window_size == 0:
            # Mode document : toutes les paires (gène, maladie) du doc
            self._update_cooccurrences_doc_level(
                article_id, genes_unique, diseases_unique
            )
        else:
            # Mode fenêtre : nécessite les tokens avec positions
            if tokens:
                self._update_cooccurrences_window_level(
                    article_id, genes_unique, diseases_unique, tokens
                )

    def _update_cooccurrences_doc_level(
        self,
        article_id: str,
        genes: List[str],
        diseases: List[str]
    ):
        """
        Co-occurrences au niveau document (toutes les paires possibles).
        
        Pour un article mentionnant [BRCA1, TP53] et [cancer, tumor] :
        Paires : (BRCA1, cancer), (BRCA1, tumor), (TP53, cancer), (TP53, tumor)
        """
        for gene in genes:
            for disease in diseases:
                pair = (gene, disease)
                self._cooccurrence_counts[pair] += 1
                self._pair_articles[pair].add(article_id)

    def _update_cooccurrences_window_level(
        self,
        article_id: str,
        genes: List[str],
        diseases: List[str],
        tokens: List[str]
    ):
        """
        Co-occurrences dans une fenêtre de ±k tokens.
        
        Algorithme :
        1. Trouver la position de chaque entité dans les tokens
        2. Pour chaque gène trouvé à la position i,
           chercher des maladies dans [i-k, i+k]
        3. Si trouvé → co-occurrence
        
        Plus précis que le niveau document car :
        "BRCA1 mutation increases cancer risk, unlike PTEN which is [autre maladie]"
        → (BRCA1, cancer) : oui, mais (BRCA1, autre maladie) : non si hors fenêtre
        """
        tokens_lower = [t.lower() for t in tokens]
        tokens_upper = [t.upper() for t in tokens]

        gene_positions = {}
        disease_positions = {}

        # Trouver positions des gènes
        for gene in genes:
            positions = [i for i, t in enumerate(tokens_upper) if t == gene]
            if positions:
                gene_positions[gene] = positions

        # Trouver positions des maladies
        for disease in diseases:
            disease_words = disease.lower().split()
            positions = []
            for i in range(len(tokens_lower) - len(disease_words) + 1):
                if tokens_lower[i:i+len(disease_words)] == disease_words:
                    positions.append(i)
            if positions:
                disease_positions[disease] = positions

        # Vérifier la co-occurrence dans la fenêtre
        for gene, g_positions in gene_positions.items():
            for disease, d_positions in disease_positions.items():
                # Vérifier si une position gène et une position maladie
                # sont dans la fenêtre ±k
                in_window = False
                for gp in g_positions:
                    for dp in d_positions:
                        if abs(gp - dp) <= self.window_size:
                            in_window = True
                            break
                    if in_window:
                        break

                if in_window:
                    pair = (gene, disease)
                    self._cooccurrence_counts[pair] += 1
                    self._pair_articles[pair].add(article_id)

    # ── Calcul des métriques ──────────────────────────────

    def compute_pmi(
        self,
        gene: str,
        disease: str
    ) -> Tuple[float, float]:
        """
        Calcule PMI et NPMI pour une paire (gène, maladie).
        
        Formules mathématiques :
        
        P(A) = count(A) / N  — probabilité marginale du gène A
        P(B) = count(B) / N  — probabilité marginale de la maladie B  
        P(A,B) = count(A,B) / N  — probabilité jointe
        
        PMI(A,B) = log2[ P(A,B) / (P(A) × P(B)) ]
               = log2[ count(A,B) × N / (count(A) × count(B)) ]
        
        Interprétation :
        - PMI > 0 : A et B co-occurrent plus que le hasard → association
        - PMI = 0 : indépendance (pas d'association)
        - PMI < 0 : évitement mutuel (anti-association)
        
        NPMI = PMI / -log2(P(A,B))  ∈ [-1, 1]
        - NPMI = 1  : co-occurrence parfaite
        - NPMI = 0  : indépendance
        - NPMI = -1 : co-occurrence impossible
        
        Args:
            gene: Symbole du gène (normalisé en majuscules)
            disease: Nom de la maladie (normalisé en minuscules)
            
        Returns:
            Tuple (pmi, npmi)
        """
        N = self._total_documents

        count_gene = self._gene_counts.get(gene, 0)
        count_disease = self._disease_counts.get(disease, 0)
        count_pair = self._cooccurrence_counts.get((gene, disease), 0)

        if count_pair == 0 or count_gene == 0 or count_disease == 0 or N == 0:
            return (-float('inf'), -1.0)

        # Probabilités
        p_a = count_gene / N
        p_b = count_disease / N
        p_ab = count_pair / N

        # PMI
        pmi = math.log2(p_ab / (p_a * p_b))

        # NPMI (normalisé)
        npmi = pmi / (-math.log2(p_ab)) if p_ab < 1 else 1.0

        return (pmi, npmi)

    def compute_jaccard(self, gene: str, disease: str) -> float:
        """
        Coefficient de Jaccard pour une paire (gène, maladie).
        
        Formule :
        Jaccard(A,B) = |docs(A) ∩ docs(B)| / |docs(A) ∪ docs(B)|
        
        Interprétation :
        - Jaccard = 1 : A et B mentionnés dans exactement les mêmes articles
        - Jaccard = 0 : jamais dans les mêmes articles
        
        Avantage : insensible à la taille du corpus (contrairement à la freq brute)
        
        Args:
            gene: Gène
            disease: Maladie
        """
        docs_gene = self._gene_articles.get(gene, set())
        docs_disease = self._disease_articles.get(disease, set())

        intersection = len(docs_gene & docs_disease)
        union = len(docs_gene | docs_disease)

        return intersection / union if union > 0 else 0.0

    # ── Génération des paires significatives ──────────────

    def get_significant_pairs(
        self,
        min_count: Optional[int] = None,
        min_pmi: Optional[float] = None,
        min_jaccard: float = 0.0,
        top_n: Optional[int] = None
    ) -> List[CooccurrencePair]:
        """
        Retourne les paires gène-maladie statistiquement significatives.
        
        Filtrages appliqués :
        1. Fréquence minimum (éliminer le bruit)
        2. PMI minimum (éliminer les associations dues au hasard)
        3. Jaccard minimum (optionnel)
        
        Args:
            min_count: Fréquence minimum (surcharge self.min_count)
            min_pmi: PMI minimum (surcharge self.min_pmi)
            min_jaccard: Jaccard minimum
            top_n: Retourner seulement les N meilleures paires
            
        Returns:
            Liste de CooccurrencePair triée par PMI décroissant
        """
        min_count = min_count or self.min_count
        min_pmi = min_pmi or self.min_pmi

        pairs = []

        for (gene, disease), count in self._cooccurrence_counts.items():
            if count < min_count:
                continue

            pmi, npmi = self.compute_pmi(gene, disease)

            if pmi < min_pmi:
                continue

            jaccard = self.compute_jaccard(gene, disease)

            if jaccard < min_jaccard:
                continue

            articles = list(self._pair_articles.get((gene, disease), set()))

            # Score de confiance composite
            confidence = self._compute_confidence(count, pmi, jaccard)

            pair = CooccurrencePair(
                entity1=gene,
                entity2=disease,
                entity1_type="GENE",
                entity2_type="DISEASE",
                count=count,
                pmi=round(pmi, 4),
                npmi=round(npmi, 4),
                jaccard=round(jaccard, 4),
                articles=articles,
                confidence=round(confidence, 4)
            )
            pairs.append(pair)

        # Trier par PMI décroissant
        pairs.sort(key=lambda x: x.pmi, reverse=True)

        if top_n:
            pairs = pairs[:top_n]

        logger.info(f"Paires significatives trouvées: {len(pairs)}")
        return pairs

    def _compute_confidence(
        self,
        count: int,
        pmi: float,
        jaccard: float
    ) -> float:
        """
        Score de confiance composite pour une association.
        
        Formule : confidence = α×log(count) + β×npmi + γ×jaccard
        
        Normalisation logarithmique de count pour éviter que les gènes
        très étudiés (TP53, BRCA1) dominent.
        """
        alpha, beta, gamma = 0.4, 0.4, 0.2

        # Normaliser count (log-scaling)
        count_score = min(math.log(count + 1) / math.log(100), 1.0)

        # Normaliser PMI
        pmi_score = max(0, min(pmi / 10.0, 1.0))

        return alpha * count_score + beta * pmi_score + gamma * jaccard

    # ── Export ────────────────────────────────────────────

    def to_dataframe(
        self,
        pairs: Optional[List[CooccurrencePair]] = None
    ) -> pd.DataFrame:
        """
        Convertit les paires de co-occurrence en DataFrame pandas.
        
        Le DataFrame peut être utilisé pour :
        - Analyse exploratoire (histogrammes, scatter plots)
        - Export CSV pour Neo4j
        - Filtrage supplémentaire
        """
        if pairs is None:
            pairs = self.get_significant_pairs()

        data = []
        for p in pairs:
            data.append({
                'gene': p.entity1,
                'disease': p.entity2,
                'count': p.count,
                'pmi': p.pmi,
                'npmi': p.npmi,
                'jaccard': p.jaccard,
                'confidence': p.confidence,
                'n_articles': len(p.articles),
                'article_ids': "|".join(p.articles[:10])  # Max 10 pour CSV
            })

        df = pd.DataFrame(data)
        if not df.empty:
            df = df.sort_values('pmi', ascending=False)
        return df

    def get_summary_stats(self) -> Dict:
        """Statistiques résumées du corpus."""
        return {
            'total_documents': self._total_documents,
            'unique_genes': len(self._gene_counts),
            'unique_diseases': len(self._disease_counts),
            'total_pairs': len(self._cooccurrence_counts),
            'top_genes': self._gene_counts.most_common(10),
            'top_diseases': self._disease_counts.most_common(10),
        }


# ════════════════════════════════════════════════════════════
# MATRICE DE CO-OCCURRENCE
# ════════════════════════════════════════════════════════════

class CooccurrenceMatrix:
    """
    Construit et manipule une matrice de co-occurrence dense/sparse.
    
    La matrice C[i,j] représente la co-occurrence entre l'entité i et j.
    Utilisée pour :
    - Visualisation (heatmap)
    - Entrée pour SVD/PCA (réduction dimensionnelle)
    - Calcul de similarité entre entités
    
    Pour des corpus larges (>10k entités), utiliser matrices creuses (scipy.sparse)
    """

    def __init__(self):
        self.matrix: Optional[np.ndarray] = None
        self.gene_index: Dict[str, int] = {}
        self.disease_index: Dict[str, int] = {}

    def build(
        self,
        pairs: List[CooccurrencePair],
        metric: str = 'pmi'
    ):
        """
        Construit la matrice de co-occurrence à partir des paires.
        
        Args:
            pairs: Liste de paires de co-occurrence
            metric: Métrique à utiliser ('count', 'pmi', 'npmi', 'jaccard')
        """
        # Construire les index
        genes = sorted(set(p.entity1 for p in pairs))
        diseases = sorted(set(p.entity2 for p in pairs))

        self.gene_index = {g: i for i, g in enumerate(genes)}
        self.disease_index = {d: i for i, d in enumerate(diseases)}

        # Initialiser la matrice à zéro
        self.matrix = np.zeros((len(genes), len(diseases)))

        # Remplir la matrice
        for pair in pairs:
            i = self.gene_index[pair.entity1]
            j = self.disease_index[pair.entity2]

            if metric == 'count':
                self.matrix[i, j] = pair.count
            elif metric == 'pmi':
                self.matrix[i, j] = max(0, pair.pmi)  # Garder seulement PMI>0
            elif metric == 'npmi':
                self.matrix[i, j] = max(0, pair.npmi)
            elif metric == 'jaccard':
                self.matrix[i, j] = pair.jaccard

        logger.info(f"Matrice co-occurrence: {self.matrix.shape} ({metric})")

    def get_gene_vector(self, gene: str) -> Optional[np.ndarray]:
        """Retourne le vecteur de co-occurrence d'un gène."""
        if gene not in self.gene_index:
            return None
        return self.matrix[self.gene_index[gene], :]

    def get_most_similar_genes(self, gene: str, top_n: int = 10) -> List[Tuple]:
        """
        Trouve les gènes les plus similaires en termes de profil de co-occurrence.
        
        Utilise la similarité cosinus entre les vecteurs de co-occurrence.
        
        Concept : deux gènes sont "similaires" s'ils co-occurrent avec
        les mêmes maladies → suggère une fonction biologique commune.
        
        Formule cosinus :
        cos(A, B) = (A·B) / (||A|| × ||B||)
        """
        if gene not in self.gene_index or self.matrix is None:
            return []

        gene_vec = self.matrix[self.gene_index[gene], :]

        similarities = []
        for other_gene, idx in self.gene_index.items():
            if other_gene == gene:
                continue
            other_vec = self.matrix[idx, :]

            # Similarité cosinus
            norm_product = np.linalg.norm(gene_vec) * np.linalg.norm(other_vec)
            if norm_product == 0:
                sim = 0.0
            else:
                sim = np.dot(gene_vec, other_vec) / norm_product

            similarities.append((other_gene, round(float(sim), 4)))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_n]


# ════════════════════════════════════════════════════════════
# DÉMONSTRATION
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("\n" + "="*60)
    print("📊 DÉMONSTRATION — ANALYSE DE CO-OCCURRENCES")
    print("="*60)

    # Corpus simulé
    corpus = [
        {
            "id": "PMID001",
            "genes": ["BRCA1", "BRCA2"],
            "diseases": ["breast cancer", "ovarian cancer"],
            "text": "BRCA1 and BRCA2 mutations increase breast cancer risk"
        },
        {
            "id": "PMID002",
            "genes": ["TP53", "BRCA1"],
            "diseases": ["lung cancer", "breast cancer"],
            "text": "TP53 and BRCA1 are tumor suppressors implicated in lung cancer"
        },
        {
            "id": "PMID003",
            "genes": ["APOE", "APP"],
            "diseases": ["alzheimer disease", "dementia"],
            "text": "APOE ε4 allele increases Alzheimer disease risk"
        },
        {
            "id": "PMID004",
            "genes": ["BRCA1"],
            "diseases": ["breast cancer"],
            "text": "BRCA1 pathogenic variants in breast cancer patients"
        },
        {
            "id": "PMID005",
            "genes": ["TP53"],
            "diseases": ["breast cancer", "colon cancer"],
            "text": "TP53 mutations found in breast and colon cancer"
        },
        {
            "id": "PMID006",
            "genes": ["EGFR", "KRAS"],
            "diseases": ["lung cancer", "colorectal cancer"],
            "text": "EGFR mutations in lung cancer, KRAS in colorectal cancer"
        },
        {
            "id": "PMID007",
            "genes": ["LRRK2", "SNCA"],
            "diseases": ["parkinson disease"],
            "text": "LRRK2 and alpha-synuclein in Parkinson disease pathogenesis"
        },
        {
            "id": "PMID008",
            "genes": ["BRCA1", "EGFR"],
            "diseases": ["breast cancer"],
            "text": "BRCA1 and EGFR pathway interactions in breast cancer"
        },
    ]

    # Initialiser l'analyseur
    analyzer = CooccurrenceAnalyzer(window_size=0, min_count=1)

    # Ajouter les documents
    for doc in corpus:
        analyzer.add_document(
            article_id=doc["id"],
            text=doc["text"],
            genes=doc["genes"],
            diseases=doc["diseases"]
        )

    # Statistiques du corpus
    stats = analyzer.get_summary_stats()
    print(f"\n📚 CORPUS:")
    print(f"  Documents  : {stats['total_documents']}")
    print(f"  Gènes uniques : {stats['unique_genes']}")
    print(f"  Maladies uniques : {stats['unique_diseases']}")
    print(f"  Paires totales : {stats['total_pairs']}")

    print(f"\n  Top gènes: {stats['top_genes']}")
    print(f"  Top maladies: {stats['top_diseases']}")

    # Paires significatives
    pairs = analyzer.get_significant_pairs(min_count=1, min_pmi=0)
    df = analyzer.to_dataframe(pairs)

    print(f"\n🔗 TOP CO-OCCURRENCES (PMI décroissant):")
    print(df[['gene', 'disease', 'count', 'pmi', 'npmi', 'jaccard', 'confidence']].head(10).to_string(index=False))

    # Matrice de co-occurrence
    matrix_builder = CooccurrenceMatrix()
    matrix_builder.build(pairs, metric='pmi')

    print(f"\n📐 Matrice de co-occurrence: {matrix_builder.matrix.shape}")

    # Gènes similaires
    similar = matrix_builder.get_most_similar_genes("BRCA1", top_n=5)
    print(f"\n🧬 Gènes les plus similaires à BRCA1:")
    for gene, sim in similar:
        print(f"  {gene}: {sim:.4f}")