from neo4j import GraphDatabase
import pandas as pd
import ast # To convert the string list back to a real list
import yaml
import os

class PubMedLinker:
    def __init__(self):
        # Path logic (same as preprocessor)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        base_dir = os.path.dirname(os.path.dirname(current_dir))
        config_path = os.path.join(base_dir, 'config', 'config.yaml')

        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.driver = GraphDatabase.driver(
            self.config['db']['uri'], 
            auth=(self.config['db']['user'], self.config['db']['password'])
        )

    def close(self):
        self.driver.close()

    def link_entities(self):
        file_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 
                                 'data/processed/entities_extracted.csv')
        df = pd.read_csv(file_path)

        with self.driver.session() as session:
            for _, row in df.iterrows():
                pmid = row['pmid']
                # Convert string representation of list back to list
                entities = ast.literal_eval(row['entities']) 
                
                # Logic: If we find a Gene and a Disease in the same entities list, link them
                session.execute_write(self._create_cooccurrence, entities, pmid)
        
        print("✅ PubMed co-occurrences successfully linked in Neo4j!")

    @staticmethod
    def _create_cooccurrence(tx, entities, pmid):
        # This query looks for existing Genes/Diseases and links them via the PubMed ID
        query = """
        UNWIND $entities AS ent1
        UNWIND $entities AS ent2
        WITH ent1, ent2 WHERE ent1 < ent2
        MATCH (g:Gene) WHERE g.symbol = ent1 OR g.name = ent1
        MATCH (d:Disease) WHERE d.name = ent2
        MERGE (g)-[r:MENTIONED_IN]->(d)
        ON CREATE SET r.pmids = [$pmid], r.count = 1
        ON MATCH SET r.pmids = r.pmids + $pmid, r.count = r.count + 1
        """
        tx.run(query, entities=entities, pmid=pmid)

if __name__ == "__main__":
    linker = PubMedLinker()
    linker.link_entities()
    linker.close()