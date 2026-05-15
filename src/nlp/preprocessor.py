import spacy
import pandas as pd
import yaml
import os

class BioPreprocessor:
    def __init__(self):
        # --- GESTION DES CHEMINS ---
        # On trouve la racine du projet (deux niveaux au-dessus de src/nlp/)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        self.base_dir = os.path.dirname(os.path.dirname(current_dir))
        
        # On pointe vers le dossier config/ à la racine
        config_path = os.path.join(self.base_dir, 'config', 'config.yaml')
        
        print(f"📂 Racine du projet : {self.base_dir}")
        print(f"📂 Lecture de la config : {config_path}")

        if not os.path.exists(config_path):
            raise FileNotFoundError(f"❌ Impossible de trouver le fichier : {config_path}")

        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        print(f"🧠 Chargement du modèle Spacy : {self.config['nlp']['model']}...")
        self.nlp = spacy.load(self.config['nlp']['model'])

    def extract_entities(self, text):
        if pd.isna(text): return []
        doc = self.nlp(text)
        # On extrait les entités détectées par Spacy
        return [ent.text for ent in doc.ents]

    def run(self):
        # Utilisation des chemins définis dans le YAML
        input_file = os.path.join(self.base_dir, self.config['paths']['raw_data'], 'pubmed_results.csv')
        output_dir = os.path.join(self.base_dir, self.config['paths']['processed_data'])
        output_file = os.path.join(output_dir, 'entities_extracted.csv')

        if not os.path.exists(input_file):
            print(f"❌ Fichier d'entrée manquant : {input_file}")
            return

        os.makedirs(output_dir, exist_ok=True)

        df = pd.read_csv(input_file)
        print(f"🧪 Analyse de {len(df)} articles en cours...")
        
        df['entities'] = df['abstract'].apply(self.extract_entities)
        
        df.to_csv(output_file, index=False)
        print(f"✅ Terminé ! Résultat dans : {output_file}")

if __name__ == "__main__":
    try:
        preprocessor = BioPreprocessor()
        preprocessor.run()
    except Exception as e:
        print(f"💥 Erreur : {e}")