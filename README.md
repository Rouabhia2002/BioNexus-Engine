# 🧬 Analyse de Co-occurrences et Découverte de Relations Gène-Maladie

> **Projet universitaire — Niveau Master/Ingénieur**  
> Big Data · Bioinformatique · NLP Biomédical · Knowledge Graphs · Neo4j

---

## 📋 Table des matières

1. [Description du projet](#description)
2. [Objectifs scientifiques](#objectifs)
3. [Architecture du système](#architecture)
4. [Installation](#installation)
5. [Structure du projet](#structure)
6. [Pipeline de données](#pipeline)
7. [Utilisation](#utilisation)
8. [Résultats](#resultats)
9. [Rapport scientifique](#rapport)
10. [Références](#references)

---

## 📌 Description du projet <a name="description"></a>

Ce projet explore les **relations potentielles entre gènes et maladies** en combinant :

- **Text Mining biomédical** sur des millions d'articles PubMed/PMC
- **NLP avancé** : TF-IDF, Word2Vec, BioBERT pour la représentation sémantique
- **Graphe de connaissances Neo4j** pour modéliser et interroger les relations
- **Analyse de co-occurrences** pour découvrir des associations non documentées

### 🎯 Question de recherche principale

> *"Quelles relations cachées entre gènes et maladies peut-on découvrir automatiquement  
> en analysant la littérature biomédicale et les bases de données publiques ?"*

---

## 🧪 Objectifs scientifiques <a name="objectifs"></a>

| # | Objectif | Méthode |
|---|----------|---------|
| 1 | Collecter des données biomédicales structurées | OMIM, DisGeNET, Gene Ontology, PubMed |
| 2 | Extraire les entités gènes/maladies | NER biomédical (BioBERT) |
| 3 | Calculer les co-occurrences | Fenêtre glissante, TF-IDF |
| 4 | Représenter sémantiquement | Word2Vec, BioBERT embeddings |
| 5 | Construire un Knowledge Graph | Neo4j + Cypher |
| 6 | Découvrir des relations cachées | PageRank, centralité, motifs |
| 7 | Évaluer les résultats | Précision, Rappel, F1, similarité cosinus |

---

## 🏗️ Architecture du système <a name="architecture"></a>

```
┌─────────────────────────────────────────────────────────────────────┐
│                     SOURCES DE DONNÉES                               │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────┐   │
│  │  OMIM    │  │DisGeNET  │  │Gene Onto.│  │  PubMed / PMC    │   │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────────┬─────────┘   │
└───────┼─────────────┼─────────────┼──────────────────┼─────────────┘
        │             │             │                  │
        └─────────────┴─────────────┴──────────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │     COUCHE D'INGESTION         │
                    │  (APIs REST + Web Scraping)    │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │    PIPELINE NLP BIOMÉDICAL     │
                    │  Preprocessing → Tokenization  │
                    │  Stopwords → Lemmatization     │
                    │  NER → Co-occurrences          │
                    └───────────────┬───────────────┘
                                    │
              ┌─────────────────────┼──────────────────────┐
              │                     │                       │
    ┌─────────▼──────┐   ┌─────────▼──────┐   ┌──────────▼──────┐
    │    TF-IDF      │   │   Word2Vec     │   │    BioBERT      │
    │  (Pondération) │   │  (CBOW/SG)    │   │  (Transformers) │
    └─────────┬──────┘   └─────────┬──────┘   └──────────┬──────┘
              └─────────────────────┴──────────────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │     KNOWLEDGE GRAPH NEO4J      │
                    │   Nœuds: Gènes, Maladies,     │
                    │   Voies, Articles, Auteurs     │
                    │   Relations: ASSOCIE_A,        │
                    │   CO_OCCUR, IMPLIQUE, etc.     │
                    └───────────────┬───────────────┘
                                    │
              ┌─────────────────────┼──────────────────────┐
              │                     │                       │
    ┌─────────▼──────┐   ┌─────────▼──────┐   ┌──────────▼──────┐
    │   PageRank     │   │  Centralité    │   │  Détection de   │
    │  (GDS Plugin) │   │  (Betweenness) │   │  Communautés    │
    └─────────┬──────┘   └─────────┬──────┘   └──────────┬──────┘
              └─────────────────────┴──────────────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │    DASHBOARD STREAMLIT         │
                    │  Visualisation interactive     │
                    │  Exploration du graphe         │
                    └───────────────────────────────┘
```

---

## ⚙️ Installation <a name="installation"></a>

### Prérequis

- Python 3.9+
- Neo4j 5.x (Community ou Enterprise)
- 8 Go RAM minimum (16 Go recommandé pour BioBERT)

### 1. Cloner et configurer l'environnement

```bash
git clone https://github.com/votre-repo/gene-disease-project.git
cd gene-disease-project

# Créer l'environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Installer les dépendances
pip install -r requirements.txt
```

### 2. Télécharger les modèles NLP

```bash
python scripts/download_models.py
```

### 3. Configurer Neo4j

```bash
# Démarrer Neo4j (Docker recommandé)
docker run -d \
  --name neo4j-biomed \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/password123 \
  -e NEO4J_PLUGINS='["graph-data-science"]' \
  neo4j:5.15.0

# Vérifier: http://localhost:7474
```

### 4. Configurer les clés API

```bash
cp config/config.yaml.example config/config.yaml
# Éditer config/config.yaml avec vos clés API
```

### 5. Lancer le pipeline complet

```bash
python scripts/run_pipeline.py --all
```

### 6. Lancer le dashboard

```bash
streamlit run dashboard/app.py
```

---

## 📁 Structure du projet <a name="structure"></a>

```
gene_disease_project/
│
├── 📄 README.md                    # Documentation principale
├── 📄 requirements.txt             # Dépendances Python
├── 📄 .env.example                 # Variables d'environnement
│
├── 📁 config/
│   └── config.yaml                 # Configuration globale
│
├── 📁 data/
│   ├── raw/                        # Données brutes téléchargées
│   │   ├── omim/
│   │   ├── disgenet/
│   │   ├── go/
│   │   └── pubmed/
│   ├── processed/                  # Données nettoyées
│   ├── embeddings/                 # Vecteurs Word2Vec/BioBERT
│   └── graphs/                     # Exports Neo4j (CSV)
│
├── 📁 src/
│   ├── __init__.py
│   ├── data_collection/
│   │   ├── omim_collector.py       # Collecte OMIM via API
│   │   ├── disgenet_collector.py   # Collecte DisGeNET
│   │   ├── go_collector.py         # Gene Ontology
│   │   └── pubmed_collector.py     # Articles PubMed/PMC
│   ├── nlp/
│   │   ├── preprocessor.py         # Preprocessing biomédical
│   │   ├── ner_extractor.py        # Extraction d'entités
│   │   └── cooccurrence.py         # Analyse de co-occurrences
│   ├── models/
│   │   ├── tfidf_model.py          # TF-IDF complet
│   │   ├── word2vec_model.py       # Word2Vec CBOW + Skip-Gram
│   │   └── biobert_model.py        # BioBERT HuggingFace
│   ├── graph/
│   │   ├── neo4j_connector.py      # Connexion et import Neo4j
│   │   └── graph_analysis.py       # Analyses GDS
│   └── evaluation/
│       └── metrics.py              # Métriques d'évaluation
│
├── 📁 notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_nlp_pipeline.ipynb
│   ├── 03_tfidf_word2vec.ipynb
│   ├── 04_biobert_ner.ipynb
│   ├── 05_neo4j_graph.ipynb
│   └── 06_evaluation_results.ipynb
│
├── 📁 dashboard/
│   └── app.py                      # Dashboard Streamlit interactif
│
├── 📁 scripts/
│   ├── download_models.py          # Téléchargement des modèles
│   └── run_pipeline.py             # Pipeline principal
│
├── 📁 reports/
│   └── rapport_scientifique.md     # Rapport de 20 pages
│
└── 📁 tests/
    ├── test_nlp.py
    ├── test_models.py
    └── test_graph.py
```

---

## 🔄 Pipeline de données <a name="pipeline"></a>

```
Étape 1: Collecte     → OMIM + DisGeNET + GO + PubMed
Étape 2: Nettoyage    → Déduplication, normalisation, format unifié
Étape 3: NLP          → NER, co-occurrences, relations
Étape 4: Modélisation → TF-IDF, Word2Vec, BioBERT
Étape 5: Graphe       → Import Neo4j, requêtes Cypher
Étape 6: Analyse      → PageRank, centralité, communautés
Étape 7: Évaluation   → Métriques, visualisation
Étape 8: Dashboard    → Streamlit interactif
```

---

## 📊 Résultats attendus <a name="resultats"></a>

| Métrique | Valeur attendue |
|----------|----------------|
| Précision NER | > 0.85 |
| Rappel NER | > 0.80 |
| F1-score global | > 0.82 |
| Similarité cosinus (BioBERT) | > 0.75 |
| Nœuds dans le graphe | 10,000+ |
| Relations découvertes | 50,000+ |
| Relations nouvelles découvertes | > 15% |

---

## 📚 Références <a name="references"></a>

1. Lee, J. et al. (2020). **BioBERT**: a pre-trained biomedical language representation model. *Bioinformatics*.
2. Mikolov, T. et al. (2013). **Word2Vec**: Efficient Estimation of Word Representations. *arXiv*.
3. Pinero, J. et al. (2020). **DisGeNET**: a comprehensive platform integrating information on human disease-associated genes. *NAR*.
4. Rodriguez, M. & Neubauer, P. (2010). **The Graph Traversal Pattern**. *Graph Data Management*.
5. Friedman, C. et al. (2001). **GENIES**: a natural-language processing system for the extraction of molecular pathways from journal articles. *Bioinformatics*.

---

*Projet réalisé dans le cadre du Master Big Data & Bioinformatique*  
*Encadrant : [Nom du directeur] — [Université]*