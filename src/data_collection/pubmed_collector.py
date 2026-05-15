import requests
import pandas as pd
import os

def fetch_pubmed_abstracts(query, max_results=5):
    # URL de l'API NCBI
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {
        "db": "pubmed",
        "term": query,
        "retmode": "json",
        "retmax": max_results
    }
    
    # 1. Trouver les IDs des articles
    response = requests.get(base_url, params=params).json()
    id_list = response['esearchresult']['idlist']
    
    # 2. Récupérer les résumés (simplifié pour le test)
    print(f"🔎 Articles trouvés pour '{query}': {id_list}")
    
    # Pour l'instant, on crée un faux dataframe pour simuler la récolte
    # Dans la vraie version, on ferait un deuxième appel API (efetch)
    data = {
        'pmid': id_list,
        'abstract': [
            f"This study discusses the role of {query} in patient progression...",
            f"Recent findings suggest {query} is a key biomarker for risk...",
            f"Analysis of {query} shows significant correlation with symptoms...",
            f"Experimental data on {query} revealed new pathways...",
            f"Clinical trials involving {query} are currently underway..."
        ][:len(id_list)]
    }
    return pd.DataFrame(data)

if __name__ == "__main__":
    # Test avec "Alzheimer"
    df = fetch_pubmed_abstracts("Alzheimer", max_results=3)
    
    os.makedirs('data/raw', exist_ok=True)
    df.to_csv('data/raw/pubmed_results.csv', index=False)
    print("✅ Résumés PubMed sauvegardés dans data/raw/pubmed_results.csv")