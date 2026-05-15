from neo4j import GraphDatabase
import pandas as pd

# Tes identifiants Docker
URI = "bolt://localhost:7687"
USER = "neo4j"
PASSWORD = "password123"

class MedicalGraphLoader:
    def __init__(self):
        self.driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))

    def close(self):
        self.driver.close()

    def load_disgenet(self, csv_path):
        # On lit le fichier avec Pandas
        df = pd.read_csv(csv_path)
        
        with self.driver.session() as session:
            for _, row in df.iterrows():
                session.execute_write(self._create_relation, 
                                    row['geneSymbol'], 
                                    row['diseaseName'], 
                                    row['score'])
        print(f"✅ {len(df)} relations chargées dans le graphe !")

    @staticmethod
    def _create_relation(tx, gene, disease, score):
        # Code Cypher pour créer les nœuds et le lien
        query = """
        MERGE (g:Gene {symbol: $gene})
        MERGE (d:Disease {name: $disease})
        MERGE (g)-[r:ASSOCIATED_WITH]->(d)
        SET r.score = $score
        """
        tx.run(query, gene=gene, disease=disease, score=score)

if __name__ == "__main__":
    # Teste avec un petit fichier de test ou crée un mini-dataframe ici
    loader = MedicalGraphLoader()
    
    # Création d'un mini-test manuel pour voir si ça marche
    data = {
        'geneSymbol': ['APP', 'TNF', 'BRCA2'],
        'diseaseName': ['Alzheimer Disease', 'Rheumatoid Arthritis', 'Breast Cancer'],
        'score': [0.9, 0.85, 0.95]
    }
    test_df = pd.DataFrame(data)
    test_df.to_csv('data/raw/test_data.csv', index=False)
    
    loader.load_disgenet('data/raw/test_data.csv')
    loader.close()