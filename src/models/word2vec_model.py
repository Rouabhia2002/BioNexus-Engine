"""
src/models/word2vec_model.py
=============================
Implémentation Word2Vec pour les embeddings biomédicaux.

═══════════════════════════════════════════════════════════════
THEORIE WORD2VEC — EXPLICATION MATHÉMATIQUE COMPLÈTE
═══════════════════════════════════════════════════════════════

Word2Vec (Mikolov et al., 2013) apprend des vecteurs denses
pour chaque mot d'un vocabulaire, de sorte que les mots ayant
des contextes similaires aient des vecteurs proches dans l'espace.

Idée fondamentale (Hypothèse distributionnelle) :
"Un mot est caractérisé par la compagnie qu'il fréquente"
— Firth (1957)

Si "BRCA1" et "BRCA2" apparaissent souvent avec les mêmes mots
contextuels ("mutation", "cancer", "DNA repair"), leurs vecteurs
seront proches dans l'espace vectoriel.

─────────────────────────────────────────────────────────────
ARCHITECTURE 1 : CBOW (Continuous Bag of Words)
─────────────────────────────────────────────────────────────

Prédire le MOT CENTRAL à partir des MOTS CONTEXTUELS.

Fenêtre de contexte [-k, ..., -1, MOT, +1, ..., +k] :
  "The [BRCA1] mutation causes breast cancer"
  Contexte : ["The", "mutation", "causes", "breast"]
  Cible    : "BRCA1"

Architecture :
  Input  : vecteurs one-hot des mots contextuels
  Hidden : couche de h neurones (embedding dimension)
  Output : softmax sur le vocabulaire

Objectif : maximiser P(cible | contexte)

Avantage CBOW : rapide, bon pour mots fréquents

─────────────────────────────────────────────────────────────
ARCHITECTURE 2 : Skip-Gram
─────────────────────────────────────────────────────────────

Prédire les MOTS CONTEXTUELS à partir du MOT CENTRAL.

  Input  : "BRCA1" (one-hot)
  Cibles : "mutation", "causes", "breast", "cancer"

Objectif : maximiser Σ log P(contexte_i | BRCA1)

Avantage Skip-Gram : meilleur pour mots rares et spécifiques
→ RECOMMANDÉ pour le biomédical (nombreux termes rares)

─────────────────────────────────────────────────────────────
OPTIMISATION : Negative Sampling
─────────────────────────────────────────────────────────────

Le softmax sur un vocabulaire de 50k mots est trop lent.

Negative Sampling remplace le calcul exact par :
Pour chaque paire positive (mot, contexte) :
  → k paires négatives choisies aléatoirement
  → Entraîner un classifieur binaire : "paire réelle ou bruit?"

Objectif simplifié :
log σ(v_c · v_w) + Σ_{i=1}^{k} E[log σ(-v_ni · v_w)]

où σ est la fonction sigmoïde, v_c le vecteur contexte,
v_w le vecteur mot, v_ni des vecteurs négatifs.

─────────────────────────────────────────────────────────────
PROPRIETES ALGEBRIQUES des embeddings
─────────────────────────────────────────────────────────────

La propriété la plus fascinante :
v(king) - v(man) + v(woman) ≈ v(queen)

En biomédical :
v(BRCA1) - v(breast) + v(lung) ≈ v(EGFR)
→ "BRCA1 est au cancer du sein ce qu'EGFR est au cancer du poumon"

─────────────────────────────────────────────────────────────
SIMILARITE COSINUS
─────────────────────────────────────────────────────────────

cos(A, B) = (A · B) / (||A|| × ||B||)  ∈ [-1, 1]

- cos = 1 : vecteurs identiques (même direction)
- cos = 0 : orthogonaux (aucune relation)
- cos = -1 : opposés (relation antagoniste)

Pour les embeddings Word2Vec, cos > 0.7 indique similarité forte.

═══════════════════════════════════════════════════════════════
"""

import logging
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union

import numpy as np
from gensim.models import Word2Vec, KeyedVectors
from gensim.models.callbacks import CallbackAny2Vec

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════
# CALLBACK POUR SUIVI DE L'ENTRAÎNEMENT
# ════════════════════════════════════════════════════════════

class TrainingCallback(CallbackAny2Vec):
    """Callback pour afficher la progression de l'entraînement."""

    def __init__(self, total_epochs: int):
        self.epoch = 0
        self.total_epochs = total_epochs
        self.losses = []

    def on_epoch_end(self, model):
        loss = model.get_latest_training_loss()
        self.losses.append(loss)
        self.epoch += 1
        if self.epoch % 5 == 0 or self.epoch == self.total_epochs:
            logger.info(f"  Époque {self.epoch}/{self.total_epochs} — Loss: {loss:.2f}")

    def on_train_end(self, model):
        logger.info(f"Entraînement terminé — {self.epoch} époques")


# ════════════════════════════════════════════════════════════
# MODÈLE WORD2VEC BIOMÉDICAL
# ════════════════════════════════════════════════════════════

class BiomedicalWord2Vec:
    """
    Word2Vec adapté pour les embeddings de textes biomédicaux.
    
    Deux architectures disponibles :
    - CBOW  (sg=0) : rapide, bon pour mots fréquents
    - Skip-Gram (sg=1) : recommandé pour terminologie médicale rare
    
    Args:
        vector_size: Dimension des embeddings (200-300 recommandé)
        window: Taille de la fenêtre de contexte
        min_count: Ignorer les mots apparaissant moins de min_count fois
        workers: Nombre de threads CPU
        epochs: Nombre d'époques d'entraînement
        sg: 0=CBOW, 1=Skip-Gram
        negative: Nombre d'exemples négatifs (Negative Sampling)
        sample: Seuil de sous-échantillonnage des mots fréquents
    """

    def __init__(
        self,
        vector_size: int = 200,
        window: int = 10,
        min_count: int = 2,
        workers: int = 4,
        epochs: int = 20,
        sg: int = 1,           # Skip-Gram par défaut (meilleur pour biomédical)
        negative: int = 10,
        sample: float = 1e-4
    ):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.epochs = epochs
        self.sg = sg
        self.negative = negative
        self.sample = sample

        self.model: Optional[Word2Vec] = None
        self.arch_name = "Skip-Gram" if sg == 1 else "CBOW"

        logger.info(f"BiomedicalWord2Vec ({self.arch_name})")
        logger.info(f"  vector_size={vector_size}, window={window}, epochs={epochs}")

    # ── Entraînement ──────────────────────────────────────

    def train(
        self,
        sentences: List[List[str]],
        show_progress: bool = True
    ) -> 'BiomedicalWord2Vec':
        """
        Entraîne le modèle Word2Vec sur un corpus de phrases tokenisées.
        
        Input format : liste de listes de tokens
        [
          ["BRCA1", "mutation", "breast", "cancer"],
          ["TP53", "tumor", "suppressor", "lung", "cancer"],
          ...
        ]
        
        L'entraînement utilise l'algorithme de rétropropagation stochastique
        (SGD — Stochastic Gradient Descent) pour ajuster les poids.
        
        Args:
            sentences: Corpus tokenisé (liste de phrases = liste de tokens)
            show_progress: Afficher la progression
            
        Returns:
            self (pour chaînage)
        """
        logger.info(f"Entraînement Word2Vec {self.arch_name}...")
        logger.info(f"  Corpus: {len(sentences)} phrases")

        # Compter le vocabulaire
        total_words = sum(len(s) for s in sentences)
        logger.info(f"  Total tokens: {total_words:,}")

        # Callback optionnel
        callbacks = [TrainingCallback(self.epochs)] if show_progress else []

        # Créer et entraîner le modèle
        self.model = Word2Vec(
            sentences=sentences,
            vector_size=self.vector_size,   # Dimension des vecteurs
            window=self.window,              # Fenêtre de contexte
            min_count=self.min_count,        # Fréquence minimale
            workers=self.workers,            # Parallélisme
            epochs=self.epochs,              # Nombre d'itérations
            sg=self.sg,                      # 0=CBOW, 1=Skip-Gram
            negative=self.negative,          # Negative sampling
            sample=self.sample,              # Downsampling mots fréquents
            compute_loss=True,               # Pour le callback
            callbacks=callbacks
        )

        vocab_size = len(self.model.wv)
        logger.info(f"Vocabulaire appris: {vocab_size} termes")

        return self

    # ── Accès aux vecteurs ────────────────────────────────

    def get_vector(self, word: str) -> Optional[np.ndarray]:
        """
        Retourne le vecteur embedding d'un mot.
        
        Args:
            word: Terme (ex: "BRCA1", "breast_cancer")
            
        Returns:
            Vecteur numpy de dimension self.vector_size, ou None
        """
        if self.model is None:
            raise RuntimeError("Modèle non entraîné")

        word_lower = word.lower()
        if word in self.model.wv:
            return self.model.wv[word]
        elif word_lower in self.model.wv:
            return self.model.wv[word_lower]
        else:
            logger.warning(f"Terme '{word}' hors vocabulaire")
            return None

    def get_vocabulary(self) -> List[str]:
        """Retourne le vocabulaire complet du modèle."""
        if self.model is None:
            return []
        return list(self.model.wv.key_to_index.keys())

    # ── Similarité cosinus ────────────────────────────────

    def similarity(self, word1: str, word2: str) -> float:
        """
        Calcule la similarité cosinus entre deux termes.
        
        cos(A, B) = (A · B) / (||A|| × ||B||)
        
        Valeurs typiques en biomédical :
        - > 0.85 : quasi-synonymes (BRCA1, BRCA2)
        - 0.7-0.85 : fortement liés (cancer, tumor)
        - 0.5-0.7 : liés (gene, mutation)
        - < 0.5 : peu ou pas liés
        
        Args:
            word1: Premier terme
            word2: Deuxième terme
        """
        if self.model is None:
            raise RuntimeError("Modèle non entraîné")

        try:
            return float(self.model.wv.similarity(word1.lower(), word2.lower()))
        except KeyError as e:
            logger.warning(f"Terme hors vocabulaire: {e}")
            return 0.0

    def most_similar(
        self,
        positive: List[str],
        negative: List[str] = None,
        top_n: int = 10
    ) -> List[Tuple[str, float]]:
        """
        Trouve les termes les plus similaires (avec analogies possibles).
        
        Usage simple (termes similaires) :
          most_similar(["BRCA1"]) → [("BRCA2", 0.92), ("breast_cancer", 0.85), ...]
        
        Analogies vectorielles :
          most_similar(positive=["king", "woman"], negative=["man"])
          → queen (célèbre exemple Word2Vec)
          
          En biomédical :
          most_similar(positive=["BRCA1", "lung"], negative=["breast"])
          → EGFR, ALK (gènes impliqués dans le cancer du poumon)
          
        Args:
            positive: Termes à additionner
            negative: Termes à soustraire
            top_n: Nombre de résultats
            
        Returns:
            Liste (terme, score_similarité)
        """
        if self.model is None:
            raise RuntimeError("Modèle non entraîné")

        # Normaliser les termes
        positive_norm = [p.lower() for p in positive]
        negative_norm = [n.lower() for n in negative] if negative else []

        try:
            results = self.model.wv.most_similar(
                positive=positive_norm,
                negative=negative_norm,
                topn=top_n
            )
            return [(word, round(score, 4)) for word, score in results]
        except KeyError as e:
            logger.warning(f"Terme hors vocabulaire: {e}")
            return []

    def compute_similarity_matrix(
        self,
        entities: List[str]
    ) -> np.ndarray:
        """
        Calcule la matrice de similarité cosinus entre entités.
        
        Matrice S[i,j] = cos(v_i, v_j)
        
        Utile pour :
        - Clustering des gènes similaires
        - Visualisation (heatmap)
        - Analyse des réseaux
        
        Args:
            entities: Liste de termes biomédicaux
            
        Returns:
            Matrice symétrique (n_entities × n_entities)
        """
        if self.model is None:
            raise RuntimeError("Modèle non entraîné")

        n = len(entities)
        sim_matrix = np.zeros((n, n))

        for i, e1 in enumerate(entities):
            for j, e2 in enumerate(entities):
                if i == j:
                    sim_matrix[i, j] = 1.0
                elif i < j:
                    sim = self.similarity(e1, e2)
                    sim_matrix[i, j] = sim
                    sim_matrix[j, i] = sim  # Matrice symétrique

        return sim_matrix

    # ── Analogies biomédicales ────────────────────────────

    def find_disease_gene_analogy(
        self,
        gene1: str,
        disease1: str,
        disease2: str
    ) -> List[Tuple[str, float]]:
        """
        Analogie biomédicale : "gene1 : disease1 :: ? : disease2"
        
        Question : "Quel gène est à disease2 ce que gene1 est à disease1?"
        
        Exemple :
        "BRCA1 est au cancer du sein ce que [?] est au cancer du poumon"
        → Réponse attendue : EGFR, ALK, KRAS...
        
        Calcul : v(gene1) - v(disease1) + v(disease2)
        
        Args:
            gene1: Gène de référence (ex: "BRCA1")
            disease1: Maladie associée au gène de référence (ex: "breast_cancer")
            disease2: Maladie cible (ex: "lung_cancer")
        """
        return self.most_similar(
            positive=[gene1.lower(), disease2.lower()],
            negative=[disease1.lower()],
            top_n=10
        )

    # ── Clustering ────────────────────────────────────────

    def cluster_genes(
        self,
        genes: List[str],
        n_clusters: int = 5
    ) -> Dict[int, List[str]]:
        """
        Clustering K-means des gènes basé sur leurs embeddings.
        
        Les gènes avec des embeddings proches ont des contextes
        biologiques similaires → même cluster = même fonction probable.
        
        Args:
            genes: Liste de gènes à clustériser
            n_clusters: Nombre de clusters K-means
            
        Returns:
            Dictionnaire {cluster_id: [gènes]}
        """
        from sklearn.cluster import KMeans

        # Récupérer les vecteurs
        valid_genes = []
        vectors = []

        for gene in genes:
            vec = self.get_vector(gene)
            if vec is not None:
                valid_genes.append(gene)
                vectors.append(vec)

        if len(vectors) < n_clusters:
            logger.warning(f"Pas assez de gènes ({len(vectors)}) pour {n_clusters} clusters")
            n_clusters = max(2, len(vectors) // 2)

        # K-means
        X = np.array(vectors)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)

        # Grouper par cluster
        clusters = {}
        for gene, label in zip(valid_genes, labels):
            if label not in clusters:
                clusters[label] = []
            clusters[label].append(gene)

        return clusters

    # ── Réduction dimensionnelle ──────────────────────────

    def reduce_dimensions(
        self,
        words: Optional[List[str]] = None,
        method: str = 'umap',
        n_components: int = 2
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Réduit les embeddings en 2D/3D pour visualisation.
        
        Méthodes disponibles :
        - 'tsne' : t-SNE, préserve les clusters locaux, lent
        - 'umap' : UMAP, préserve structure globale et locale, rapide
        - 'pca'  : PCA, linéaire, très rapide mais moins expressif
        
        t-SNE pour Word2Vec :
        Objectif : trouver une disposition 2D qui préserve les distances
        dans l'espace d'origine. Les termes similaires sont proches en 2D.
        
        Args:
            words: Liste de mots à visualiser (None = tout le vocabulaire)
            method: Méthode de réduction ('tsne', 'umap', 'pca')
            n_components: Dimension cible (2 ou 3)
            
        Returns:
            Tuple (coordonnées 2D/3D, liste des mots)
        """
        if self.model is None:
            raise RuntimeError("Modèle non entraîné")

        if words is None:
            words = self.get_vocabulary()[:500]  # Limiter à 500 pour perfs

        # Filtrer les mots hors vocabulaire
        valid_words = [w for w in words if w.lower() in self.model.wv]
        vectors = np.array([self.model.wv[w.lower()] for w in valid_words])

        if len(vectors) == 0:
            return np.array([]), []

        if method == 'tsne':
            from sklearn.manifold import TSNE
            reducer = TSNE(
                n_components=n_components,
                perplexity=min(30, len(vectors)//2),
                n_iter=1000,
                random_state=42
            )
            coords = reducer.fit_transform(vectors)

        elif method == 'umap':
            try:
                import umap
                reducer = umap.UMAP(
                    n_components=n_components,
                    n_neighbors=min(15, len(vectors)-1),
                    min_dist=0.1,
                    random_state=42
                )
                coords = reducer.fit_transform(vectors)
            except ImportError:
                logger.warning("UMAP non disponible, utilisation PCA")
                method = 'pca'

        if method == 'pca':
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=n_components, random_state=42)
            coords = reducer.fit_transform(vectors)

        return coords, valid_words

    # ── Sauvegarde ────────────────────────────────────────

    def save(self, filepath: str):
        """Sauvegarde le modèle Word2Vec."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(filepath)
        logger.info(f"Modèle Word2Vec sauvegardé: {filepath}")

    def save_vectors(self, filepath: str):
        """Sauvegarde uniquement les vecteurs (format binaire efficace)."""
        self.model.wv.save_word2vec_format(filepath, binary=True)
        logger.info(f"Vecteurs sauvegardés: {filepath}")

    @classmethod
    def load(cls, filepath: str) -> 'BiomedicalWord2Vec':
        """Charge un modèle Word2Vec sauvegardé."""
        instance = cls()
        instance.model = Word2Vec.load(filepath)
        logger.info(f"Modèle Word2Vec chargé: {filepath}")
        return instance


# ════════════════════════════════════════════════════════════
# DÉMONSTRATION
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("\n" + "="*60)
    print("🧬 DÉMONSTRATION WORD2VEC BIOMÉDICAL")
    print("="*60)

    # Corpus biomédical simulé (phrases tokenisées)
    corpus = [
        ["brca1", "mutation", "breast", "cancer", "susceptibility", "gene"],
        ["brca2", "mutation", "ovarian", "cancer", "dna", "repair"],
        ["tp53", "tumor", "suppressor", "cancer", "mutation", "apoptosis"],
        ["egfr", "lung", "cancer", "targeted", "therapy", "mutation"],
        ["apoe", "alzheimer", "disease", "risk", "neurodegeneration"],
        ["lrrk2", "parkinson", "disease", "kinase", "mutation"],
        ["brca1", "brca2", "homologous", "recombination", "repair"],
        ["egfr", "erlotinib", "lung", "cancer", "treatment"],
        ["tp53", "brca1", "cancer", "dna", "damage", "response"],
        ["alzheimer", "amyloid", "beta", "tau", "protein", "brain"],
        ["parkinson", "alpha", "synuclein", "dopamine", "neuron"],
        ["cancer", "gene", "mutation", "cell", "proliferation"],
        ["breast", "cancer", "hormone", "receptor", "estrogen"],
        ["lung", "cancer", "smoking", "carcinogen", "cell"],
        ["diabetes", "insulin", "glucose", "pancreas", "beta", "cell"],
        ["cftr", "cystic", "fibrosis", "chloride", "channel", "mutation"],
        ["kras", "colorectal", "cancer", "ras", "pathway", "mutation"],
        ["brca1", "breast", "cancer", "hereditary", "genetic", "testing"],
        ["tp53", "colon", "cancer", "mutation", "mismatch", "repair"],
        ["vegf", "angiogenesis", "tumor", "blood", "vessel", "growth"],
        ["her2", "breast", "cancer", "amplification", "targeted", "therapy"],
        ["akt", "mtor", "pathway", "cancer", "proliferation", "survival"],
        ["gene", "expression", "mrna", "protein", "transcription"],
        ["snp", "gwas", "polymorphism", "allele", "association"],
        ["methylation", "epigenetic", "gene", "silencing", "cancer"],
        ["microRNA", "gene", "regulation", "cancer", "expression"],
        ["bioinformatics", "genomics", "sequencing", "genome", "analysis"],
        ["clinical", "trial", "patient", "treatment", "survival"],
        ["biomarker", "diagnosis", "prognosis", "cancer", "detection"],
        ["immune", "checkpoint", "immunotherapy", "cancer", "pd1"],
    ]

    print(f"\nCorpus: {len(corpus)} phrases")

    # ── Test Skip-Gram ────────────────────────────────────
    print("\n" + "─"*40)
    print("📊 SKIP-GRAM (sg=1) — Recommandé pour biomédical")
    print("─"*40)

    sg_model = BiomedicalWord2Vec(
        vector_size=50,      # Réduit pour démo
        window=5,
        min_count=1,
        epochs=50,           # Plus d'époques sur petit corpus
        sg=1                 # Skip-Gram
    )
    sg_model.train(corpus)

    vocab = sg_model.get_vocabulary()
    print(f"\nVocabulaire: {len(vocab)} termes")

    # Termes similaires
    print(f"\n🔗 Termes similaires à 'brca1':")
    for term, score in sg_model.most_similar(["brca1"], top_n=5):
        print(f"  {term:<20} cos: {score:.4f}")

    print(f"\n🔗 Termes similaires à 'cancer':")
    for term, score in sg_model.most_similar(["cancer"], top_n=5):
        print(f"  {term:<20} cos: {score:.4f}")

    # Similarités spécifiques
    print(f"\n📐 Similarités cosinus:")
    pairs = [
        ("brca1", "brca2"),
        ("brca1", "tp53"),
        ("egfr", "lung"),
        ("alzheimer", "parkinson"),
        ("cancer", "tumor"),
        ("mutation", "polymorphism"),
    ]
    for w1, w2 in pairs:
        try:
            sim = sg_model.similarity(w1, w2)
            print(f"  {w1:<15} vs {w2:<15} : {sim:.4f}")
        except Exception:
            print(f"  {w1:<15} vs {w2:<15} : N/A")

    # Clustering
    print(f"\n🗂️  Clustering des gènes (K=3):")
    genes_to_cluster = ["brca1", "brca2", "tp53", "egfr", "apoe", "lrrk2", "cftr", "kras"]
    clusters = sg_model.cluster_genes(genes_to_cluster, n_clusters=3)
    for cluster_id, genes_in_cluster in clusters.items():
        print(f"  Cluster {cluster_id}: {genes_in_cluster}")

    # Réduction dimensionnelle
    print(f"\n📉 Réduction dimensionnelle (PCA 2D):")
    words_to_viz = ["brca1", "brca2", "tp53", "egfr", "apoe", "lrrk2",
                    "cancer", "alzheimer", "parkinson", "mutation"]
    coords, valid_words = sg_model.reduce_dimensions(
        words=words_to_viz, method='pca', n_components=2
    )
    if len(coords) > 0:
        print(f"  {len(valid_words)} termes réduits en 2D")
        print(f"  Exemple: '{valid_words[0]}' → [{coords[0][0]:.3f}, {coords[0][1]:.3f}]")

    # ── Test CBOW ─────────────────────────────────────────
    print("\n" + "─"*40)
    print("📊 CBOW (sg=0) — Rapide pour mots fréquents")
    print("─"*40)

    cbow_model = BiomedicalWord2Vec(
        vector_size=50,
        window=5,
        min_count=1,
        epochs=50,
        sg=0               # CBOW
    )
    cbow_model.train(corpus)

    print(f"\n🔗 Termes similaires à 'cancer' (CBOW):")
    for term, score in cbow_model.most_similar(["cancer"], top_n=5):
        print(f"  {term:<20} cos: {score:.4f}")

    # Comparaison Skip-Gram vs CBOW
    print(f"\n📊 COMPARAISON Skip-Gram vs CBOW:")
    print(f"  {'Paire':<30} {'Skip-Gram':>12} {'CBOW':>10}")
    print("  " + "─"*54)
    for w1, w2 in pairs[:4]:
        try:
            sg_sim = sg_model.similarity(w1, w2)
            cb_sim = cbow_model.similarity(w1, w2)
            print(f"  {w1+' vs '+w2:<30} {sg_sim:>12.4f} {cb_sim:>10.4f}")
        except Exception:
            pass

    print(f"\n✅ Word2Vec terminé avec succès!")