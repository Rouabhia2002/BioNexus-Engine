"""
src/models/tfidf_model.py
==========================
Implémentation TF-IDF pour l'analyse de textes biomédicaux.

═══════════════════════════════════════════════════════════════
THEORIE TF-IDF — EXPLICATION MATHÉMATIQUE COMPLÈTE
═══════════════════════════════════════════════════════════════

TF-IDF = Term Frequency × Inverse Document Frequency

Problème que résout TF-IDF :
Dans un corpus de textes biomédicaux, le mot "gene" apparaît dans
PRESQUE TOUS les articles. Si on utilise la fréquence brute,
"gene" serait toujours très important, mais il ne discrimine pas
les articles.

Solution TF-IDF : donner un poids faible aux mots qui apparaissent
partout, et un poids fort aux mots caractéristiques de peu d'articles.

─────────────────────────────────────────────────────────────
TF (Term Frequency) — Fréquence du terme dans le document
─────────────────────────────────────────────────────────────

TF(t, d) = count(t, d) / |d|

où :
- count(t, d) = nombre de fois que le terme t apparaît dans d
- |d| = nombre total de termes dans d

Variante "sublinear TF" (réduit l'effet des très fréquents) :
TF_sublinear(t, d) = 1 + log(count(t, d))  si count > 0, sinon 0

─────────────────────────────────────────────────────────────
IDF (Inverse Document Frequency) — Rareté dans le corpus
─────────────────────────────────────────────────────────────

IDF(t, D) = log( N / df(t) )  +  1

où :
- N = nombre total de documents
- df(t) = nombre de documents contenant t
- +1 : "smooth IDF" pour éviter log(1)=0 pour les termes très rares

Variante "smooth IDF" de scikit-learn :
IDF(t) = log((1 + N) / (1 + df(t))) + 1

─────────────────────────────────────────────────────────────
TF-IDF final
─────────────────────────────────────────────────────────────

TF-IDF(t, d, D) = TF(t, d) × IDF(t, D)

Puis normalisation L2 (cosinus) :
TF-IDF_norm(t, d) = TF-IDF(t, d) / sqrt( Σ TF-IDF(t', d)² )

Cette normalisation permet la comparaison par similarité cosinus.

─────────────────────────────────────────────────────────────
Exemple biomédical
─────────────────────────────────────────────────────────────

Corpus = 1000 articles sur les cancers

Terme "BRCA1" :
- Apparaît dans 200 articles (sur 1000)
- DF = 200, IDF = log(1000/200) + 1 = 2.61
→ Assez fréquent mais PAS universel : IDF moyen

Terme "gene" :
- Apparaît dans 950 articles
- DF = 950, IDF = log(1000/950) + 1 ≈ 1.05
→ Quasi-universel : IDF très faible → peu d'importance

Terme "PALB2" (partenaire de BRCA2, moins connu) :
- Apparaît dans 15 articles
- DF = 15, IDF = log(1000/15) + 1 ≈ 5.2
→ Rare et spécifique : IDF élevé → très discriminant

Pour un article spécifique sur BRCA1 :
TF("BRCA1") = 0.05, IDF = 2.61 → TF-IDF = 0.13
TF("gene")  = 0.08, IDF = 1.05 → TF-IDF = 0.08
TF("PALB2") = 0.02, IDF = 5.20 → TF-IDF = 0.10

═══════════════════════════════════════════════════════════════
"""

import logging
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD   # LSA (Latent Semantic Analysis)

logger = logging.getLogger(__name__)


class BiomedicalTFIDF:
    """
    TF-IDF adapté aux textes biomédicaux avec analyse de similarité
    et identification des termes caractéristiques.
    
    Utilise scikit-learn TfidfVectorizer avec paramètres optimisés
    pour le domaine biomédical.
    
    Args:
        max_features: Taille maximale du vocabulaire
        ngram_range: (min, max) — (1,1)=unigrammes, (1,3)=jusqu'aux trigrammes
        min_df: Ignorer les termes dans moins de min_df documents
                (int = nombre absolu, float = proportion)
        max_df: Ignorer les termes dans plus de max_df documents
        sublinear_tf: Utiliser log(TF) pour réduire l'impact des termes répétitifs
        use_idf: Activer IDF (si False → TF seulement)
        lsa_components: Nombre de composantes LSA (0 = pas de LSA)
    """

    def __init__(
        self,
        max_features: int = 50000,
        ngram_range: Tuple[int, int] = (1, 3),
        min_df: int = 2,
        max_df: float = 0.95,
        sublinear_tf: bool = True,
        use_idf: bool = True,
        lsa_components: int = 100
    ):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.sublinear_tf = sublinear_tf
        self.use_idf = use_idf
        self.lsa_components = lsa_components

        # Initialiser le vectoriseur
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=sublinear_tf,  # TF = 1 + log(TF)
            use_idf=use_idf,
            smooth_idf=True,            # IDF lissé (évite division par zéro)
            norm='l2',                  # Normalisation cosinus
            analyzer='word',
            token_pattern=r'\b[\w][\w\-/]*\b',  # Garder traits d'union
            lowercase=True
        )

        # Attributs post-fit
        self.tfidf_matrix = None        # Matrice document-terme
        self.feature_names = None       # Vocabulaire (noms des features)
        self.lsa_model = None           # Modèle LSA (si lsa_components > 0)
        self.lsa_matrix = None          # Matrice réduite par LSA
        self.document_ids = []          # IDs des documents (PMIDs)
        self.is_fitted = False

        logger.info(f"BiomedicalTFIDF — features={max_features}, ngrams={ngram_range}")

    # ── Entraînement ──────────────────────────────────────

    def fit_transform(
        self,
        documents: List[str],
        document_ids: Optional[List[str]] = None
    ) -> np.ndarray:
        """
        Entraîne le modèle TF-IDF et transforme les documents.
        
        Opérations :
        1. Construction du vocabulaire (tous les n-grammes)
        2. Calcul des scores TF pour chaque document
        3. Calcul des scores IDF pour chaque terme du vocabulaire
        4. Multiplication TF × IDF + normalisation L2
        5. Optionnel : réduction dimensionnelle par LSA
        
        Args:
            documents: Liste des textes (abstracts nettoyés)
            document_ids: Identifiants des documents (PMIDs)
            
        Returns:
            Matrice TF-IDF de forme (n_documents, n_features)
        """
        if document_ids:
            self.document_ids = document_ids
        else:
            self.document_ids = [f"doc_{i}" for i in range(len(documents))]

        logger.info(f"Fitting TF-IDF sur {len(documents)} documents...")

        # Fit + Transform (calcule TF-IDF pour tous les documents)
        self.tfidf_matrix = self.vectorizer.fit_transform(documents)
        self.feature_names = self.vectorizer.get_feature_names_out()

        logger.info(f"Matrice TF-IDF: {self.tfidf_matrix.shape}")
        logger.info(f"Vocabulaire: {len(self.feature_names)} termes")

        # LSA : Latent Semantic Analysis
        # Réduit la dimensionnalité et capture la sémantique latente
        # LSA = SVD (Singular Value Decomposition) sur la matrice TF-IDF
        if self.lsa_components > 0:
            self._apply_lsa()

        self.is_fitted = True
        return self.tfidf_matrix.toarray()

    def transform(self, documents: List[str]) -> np.ndarray:
        """
        Transforme de nouveaux documents avec le modèle entraîné.
        
        Args:
            documents: Nouveaux textes à vectoriser
        """
        if not self.is_fitted:
            raise RuntimeError("Modèle non entraîné. Appeler fit_transform() d'abord.")

        return self.vectorizer.transform(documents).toarray()

    def _apply_lsa(self):
        """
        LSA (Latent Semantic Analysis) = SVD tronqué sur la matrice TF-IDF.
        
        Pourquoi LSA ?
        La matrice TF-IDF a des dizaines de milliers de dimensions.
        LSA réduit à ~100-300 dimensions en capturant les thèmes latents.
        
        Avantages :
        - Réduction du bruit
        - Capture la synonymie : "cancer" et "tumor" proches dans l'espace LSA
        - Calcul de similarité plus rapide
        
        LSA ≈ PCA pour données textuelles
        La décomposition SVD : X = U × Σ × V^T
        On garde les k premières composantes → X_k = U_k × Σ_k × V_k^T
        """
        logger.info(f"Application LSA ({self.lsa_components} composantes)...")

        self.lsa_model = TruncatedSVD(
            n_components=self.lsa_components,
            random_state=42,
            algorithm='randomized'
        )

        self.lsa_matrix = self.lsa_model.fit_transform(self.tfidf_matrix)

        # Variance expliquée (qualité de la réduction)
        variance = self.lsa_model.explained_variance_ratio_.sum()
        logger.info(f"LSA: variance expliquée = {variance:.2%}")

    # ── Analyse des termes importants ─────────────────────

    def get_top_terms_per_document(
        self,
        doc_index: int,
        top_n: int = 20
    ) -> List[Tuple[str, float]]:
        """
        Retourne les termes les plus importants pour un document.
        
        Utile pour :
        - Comprendre le sujet principal d'un article
        - Extraire des mots-clés automatiquement
        - Vérifier que TF-IDF fonctionne correctement
        
        Args:
            doc_index: Index du document dans le corpus
            top_n: Nombre de termes à retourner
            
        Returns:
            Liste (terme, score_tfidf) triée par score décroissant
        """
        if self.tfidf_matrix is None:
            raise RuntimeError("Modèle non entraîné")

        # Extraire le vecteur TF-IDF du document
        doc_vector = self.tfidf_matrix[doc_index].toarray().flatten()

        # Obtenir les indices des termes avec les scores les plus élevés
        top_indices = doc_vector.argsort()[::-1][:top_n]

        # Filtrer les zéros
        top_terms = [
            (self.feature_names[i], round(float(doc_vector[i]), 6))
            for i in top_indices
            if doc_vector[i] > 0
        ]

        return top_terms

    def get_top_terms_for_query(
        self,
        query: str,
        top_n: int = 20
    ) -> List[Tuple[str, float]]:
        """
        Retourne les termes TF-IDF les plus importants pour une requête.
        
        Args:
            query: Texte de la requête
            top_n: Nombre de termes
        """
        query_vector = self.vectorizer.transform([query]).toarray().flatten()
        top_indices = query_vector.argsort()[::-1][:top_n]

        return [
            (self.feature_names[i], round(float(query_vector[i]), 6))
            for i in top_indices
            if query_vector[i] > 0
        ]

    def get_corpus_term_stats(self, top_n: int = 50) -> pd.DataFrame:
        """
        Statistiques globales des termes du corpus.
        
        Retourne les termes avec :
        - Fréquence dans le corpus (DF)
        - Score IDF moyen
        - Score TF-IDF moyen
        
        Permet de visualiser quels termes biomédicaux dominent le corpus.
        """
        if self.tfidf_matrix is None:
            raise RuntimeError("Modèle non entraîné")

        # Fréquence documentaire (DF)
        df_values = (self.tfidf_matrix > 0).sum(axis=0).A1

        # Score TF-IDF moyen par terme
        mean_tfidf = self.tfidf_matrix.mean(axis=0).A1

        # IDF brut
        idf_values = self.vectorizer.idf_

        stats_df = pd.DataFrame({
            'term': self.feature_names,
            'document_frequency': df_values,
            'idf': idf_values,
            'mean_tfidf': mean_tfidf
        })

        stats_df = stats_df.sort_values('mean_tfidf', ascending=False)
        return stats_df.head(top_n)

    # ── Recherche par similarité ───────────────────────────

    def find_similar_documents(
        self,
        query: str,
        top_n: int = 10
    ) -> List[Tuple[str, float]]:
        """
        Trouve les documents les plus similaires à une requête.
        
        Méthode : similarité cosinus entre le vecteur TF-IDF
        de la requête et les vecteurs de chaque document.
        
        Cos(q, d) = (q · d) / (||q|| × ||d||)
        
        Les vecteurs étant déjà normalisés (norm='l2'),
        la similarité cosinus = produit scalaire simple.
        
        Args:
            query: Texte de recherche (ex: "BRCA1 breast cancer mutation")
            top_n: Nombre de documents similaires à retourner
            
        Returns:
            Liste (document_id, score_similarité) triée par similarité
        """
        query_vector = self.vectorizer.transform([query])

        # Similarité cosinus entre la requête et tous les documents
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()

        # Trier par similarité décroissante
        top_indices = similarities.argsort()[::-1][:top_n]

        results = []
        for idx in top_indices:
            if similarities[idx] > 0:
                doc_id = self.document_ids[idx] if idx < len(self.document_ids) else f"doc_{idx}"
                results.append((doc_id, round(float(similarities[idx]), 4)))

        return results

    def find_similar_documents_lsa(
        self,
        query: str,
        top_n: int = 10
    ) -> List[Tuple[str, float]]:
        """
        Recherche dans l'espace LSA (sémantique latente).
        
        Avantage vs TF-IDF brut :
        "breast neoplasm" et "breast cancer" sont synonymes médicaux.
        En TF-IDF, ils ont des vecteurs différents.
        En LSA, ils sont dans des directions similaires car ils
        co-occurrent avec les mêmes autres termes.
        """
        if self.lsa_model is None or self.lsa_matrix is None:
            logger.warning("LSA non configuré, utilisation TF-IDF simple")
            return self.find_similar_documents(query, top_n)

        # Projeter la requête dans l'espace LSA
        query_tfidf = self.vectorizer.transform([query])
        query_lsa = self.lsa_model.transform(query_tfidf)

        # Similarité cosinus dans l'espace LSA
        similarities = cosine_similarity(query_lsa, self.lsa_matrix).flatten()
        top_indices = similarities.argsort()[::-1][:top_n]

        return [
            (self.document_ids[idx], round(float(similarities[idx]), 4))
            for idx in top_indices
            if similarities[idx] > 0
        ]

    # ── Représentation des gènes et maladies ─────────────

    def get_entity_representation(
        self,
        entity: str,
        entity_type: str = "gene"
    ) -> np.ndarray:
        """
        Représentation TF-IDF d'un gène ou d'une maladie.
        
        On calcule le vecteur moyen TF-IDF de tous les documents
        qui mentionnent l'entité. Ce vecteur capte le "contexte
        typique" de l'entité dans la littérature biomédicale.
        
        Args:
            entity: Nom de l'entité (ex: "BRCA1" ou "breast cancer")
            entity_type: "gene" ou "disease"
            
        Returns:
            Vecteur de représentation de l'entité
        """
        if self.tfidf_matrix is None:
            raise RuntimeError("Modèle non entraîné")

        # Trouver les documents qui mentionnent l'entité
        entity_lower = entity.lower()

        # Chercher le terme dans le vocabulaire
        term_idx = None
        for i, term in enumerate(self.feature_names):
            if term == entity_lower:
                term_idx = i
                break

        if term_idx is None:
            logger.warning(f"Entité '{entity}' non trouvée dans le vocabulaire")
            return np.zeros(self.tfidf_matrix.shape[1])

        # Documents contenant l'entité (colonne non nulle)
        doc_indices = self.tfidf_matrix[:, term_idx].nonzero()[0]

        if len(doc_indices) == 0:
            return np.zeros(self.tfidf_matrix.shape[1])

        # Vecteur moyen des documents contenant l'entité
        entity_matrix = self.tfidf_matrix[doc_indices]
        return np.asarray(entity_matrix.mean(axis=0)).flatten()

    def compute_entity_similarity(
        self,
        entity1: str,
        entity2: str
    ) -> float:
        """
        Similarité cosinus entre deux entités (gènes ou maladies).
        
        Si deux gènes ont des représentations TF-IDF similaires,
        ils apparaissent dans des contextes biomédicaux similaires
        → probable relation fonctionnelle.
        
        Args:
            entity1: Premier terme (ex: "BRCA1")
            entity2: Deuxième terme (ex: "BRCA2")
        """
        vec1 = self.get_entity_representation(entity1).reshape(1, -1)
        vec2 = self.get_entity_representation(entity2).reshape(1, -1)

        sim = cosine_similarity(vec1, vec2)[0][0]
        return round(float(sim), 4)

    # ── Sauvegarde et chargement ──────────────────────────

    def save(self, filepath: str):
        """Sauvegarde le modèle TF-IDF entraîné."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        model_data = {
            'vectorizer': self.vectorizer,
            'tfidf_matrix': self.tfidf_matrix,
            'feature_names': self.feature_names,
            'document_ids': self.document_ids,
            'lsa_model': self.lsa_model,
            'lsa_matrix': self.lsa_matrix,
            'config': {
                'max_features': self.max_features,
                'ngram_range': self.ngram_range,
                'lsa_components': self.lsa_components
            }
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        logger.info(f"Modèle TF-IDF sauvegardé: {filepath}")

    @classmethod
    def load(cls, filepath: str) -> 'BiomedicalTFIDF':
        """Charge un modèle TF-IDF depuis un fichier."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        config = model_data['config']
        instance = cls(
            max_features=config['max_features'],
            ngram_range=tuple(config['ngram_range']),
            lsa_components=config['lsa_components']
        )
        instance.vectorizer = model_data['vectorizer']
        instance.tfidf_matrix = model_data['tfidf_matrix']
        instance.feature_names = model_data['feature_names']
        instance.document_ids = model_data['document_ids']
        instance.lsa_model = model_data['lsa_model']
        instance.lsa_matrix = model_data['lsa_matrix']
        instance.is_fitted = True

        logger.info(f"Modèle TF-IDF chargé: {filepath}")
        return instance


# ════════════════════════════════════════════════════════════
# DÉMONSTRATION
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Corpus simulé d'abstracts biomédicaux
    documents = [
        "BRCA1 and BRCA2 mutations significantly increase breast cancer and ovarian cancer risk in women. Gene expression profiling revealed altered TP53 pathways.",
        "Alzheimer disease is associated with APOE epsilon4 allele. Amyloid beta plaques and tau protein accumulation are key biomarkers of neurodegeneration.",
        "EGFR mutations drive non-small cell lung cancer progression. Targeted therapy with erlotinib shows significant survival benefit.",
        "TP53 tumor suppressor gene mutations occur in over 50% of human cancers. Loss of p53 function impairs DNA damage response.",
        "LRRK2 kinase mutations are the most common genetic cause of familial Parkinson disease. SNCA alpha-synuclein aggregation contributes to neuronal death.",
        "Breast cancer susceptibility genes BRCA1 and BRCA2 encode proteins involved in DNA double-strand break repair by homologous recombination.",
        "Type 2 diabetes mellitus involves insulin resistance and beta-cell dysfunction. TCF7L2 gene variants increase susceptibility significantly.",
        "CFTR mutations cause cystic fibrosis. Over 2000 CFTR variants identified, with F508del being the most prevalent mutation worldwide.",
        "Colorectal cancer involves mutations in APC KRAS and TP53 genes. Microsatellite instability status predicts immunotherapy response.",
        "VEGF overexpression promotes tumor angiogenesis in multiple cancer types including breast lung and colorectal cancer.",
    ]

    pmids = [f"PMID{str(i).zfill(8)}" for i in range(1, len(documents)+1)]

    print("\n" + "="*60)
    print("📊 DÉMONSTRATION TF-IDF BIOMÉDICAL")
    print("="*60)

    # Initialiser et entraîner
    tfidf = BiomedicalTFIDF(
        max_features=1000,
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        sublinear_tf=True,
        lsa_components=5  # Réduit pour démo
    )

    matrix = tfidf.fit_transform(documents, document_ids=pmids)
    print(f"\nMatrice TF-IDF: {matrix.shape}")
    print(f"Vocabulaire: {len(tfidf.feature_names)} termes")

    # Top termes du premier document
    print(f"\n📝 Top 10 termes du document 1 (BRCA1):")
    top_terms = tfidf.get_top_terms_per_document(0, top_n=10)
    for term, score in top_terms:
        print(f"  {term:<25} TF-IDF: {score:.4f}")

    # Statistiques du corpus
    print(f"\n📊 Top 15 termes du corpus:")
    stats = tfidf.get_corpus_term_stats(top_n=15)
    print(stats[['term', 'document_frequency', 'idf', 'mean_tfidf']].to_string(index=False))

    # Recherche similaire
    print(f"\n🔍 Documents similaires à 'BRCA1 breast cancer mutation':")
    results = tfidf.find_similar_documents("BRCA1 breast cancer mutation", top_n=5)
    for doc_id, score in results:
        print(f"  {doc_id}: {score:.4f}")

    # Similarité entre entités
    print(f"\n🧬 Similarité entre gènes:")
    print(f"  BRCA1 vs BRCA2 : {tfidf.compute_entity_similarity('brca1', 'brca2'):.4f}")
    print(f"  BRCA1 vs EGFR  : {tfidf.compute_entity_similarity('brca1', 'egfr'):.4f}")
    print(f"  TP53  vs KRAS  : {tfidf.compute_entity_similarity('tp53', 'kras'):.4f}")

    print(f"\n✅ TF-IDF terminé avec succès!")