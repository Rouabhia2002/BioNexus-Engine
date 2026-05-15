import streamlit as st
from neo4j import GraphDatabase
import pandas as pd
import yaml
import os

# --- FONCTION DE CHARGEMENT DE LA CONFIG ---
def load_config():
    # On remonte d'un niveau depuis dashboard/ pour trouver la racine
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(current_dir)
    config_path = os.path.join(base_dir, 'config', 'config.yaml')
    
    if not os.path.exists(config_path):
        st.error(f"❌ Fichier de configuration introuvable : {config_path}")
        return None
        
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

# --- INITIALISATION ---
config = load_config()

if config:
    # Connexion au driver Neo4j
    driver = GraphDatabase.driver(
        config['db']['uri'], 
        auth=(config['db']['user'], config['db']['password'])
    )

    # --- INTERFACE STREAMLIT ---
    st.set_page_config(page_title="Bio-Info Knowledge Graph", layout="wide")
    
    st.title("🧬 Bio-Informatics Discovery Dashboard")
    st.markdown("---")

    # Barre latérale pour la recherche
    st.sidebar.header("🔍 Recherche")
    gene_input = st.sidebar.text_input("Entrez le symbole d'un gène (ex: APP, BRCA2, TNF) :", "APP")
    search_button = st.sidebar.button("Analyser le Graphe")

    if search_button:
        st.header(f"Résultats pour le gène : **{gene_input}**")
        
        with driver.session() as session:
            # 1. Requête pour DisGeNET (Vérité terrain)
            query_disgenet = """
            MATCH (g:Gene)-[r:ASSOCIATED_WITH]->(d:Disease)
            WHERE g.symbol = $symbol OR g.name = $symbol
            RETURN d.name AS Maladie, r.score AS Score_DisGeNET
            ORDER BY r.score DESC
            """
            res_dis = session.run(query_disgenet, symbol=gene_input)
            df_dis = pd.DataFrame([dict(record) for record in res_dis])

            # 2. Requête pour PubMed (Découvertes NLP)
            query_pubmed = """
            MATCH (g:Gene)-[r:MENTIONED_IN]->(d:Disease)
            WHERE g.symbol = $symbol OR g.name = $symbol
            RETURN d.name AS Maladie, r.count AS Nb_Mentions_PubMed, r.pmids AS Articles_PMID
            ORDER BY r.count DESC
            """
            res_pub = session.run(query_pubmed, symbol=gene_input)
            df_pub = pd.DataFrame([dict(record) for record in res_pub])

            # --- AFFICHAGE ---
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("✅ Associations Connues (DisGeNET)")
                if not df_dis.empty:
                    st.dataframe(df_dis, use_container_width=True)
                else:
                    st.warning("Aucune donnée officielle trouvée dans DisGeNET.")

            with col2:
                st.subheader("🔬 Mentions Littérature (PubMed NLP)")
                if not df_pub.empty:
                    st.dataframe(df_pub, use_container_width=True)
                    # Petit bonus : Histogramme des mentions
                    st.bar_chart(df_pub.set_index('Maladie')['Nb_Mentions_PubMed'])
                else:
                    st.info("Aucune mention récente trouvée via le moteur NLP.")

    else:
        st.info("👈 Entrez un nom de gène dans la barre latérale pour commencer l'exploration.")

    driver.close()

# --- FOOTER ---
st.sidebar.markdown("---")
st.sidebar.caption("Projet Master 1 Bio-informatique - USTHB")
st.sidebar.caption("Base de données : Neo4j (Docker)")