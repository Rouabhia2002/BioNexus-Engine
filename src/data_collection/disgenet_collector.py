"""
src/data_collection/disgenet_collector.py
==========================================
Collecte des associations gène-maladie depuis DisGeNET.

DisGeNET est la base de données de référence pour les associations
gène-maladie. Elle intègre des données provenant de :
- OMIM (hérédité mendélienne)
- UniProt (annotations protéiques)
- ClinVar (variants cliniques)
- GWAS Catalog (études d'association génome-entier)
- Animal QTL DB (modèles animaux)
- Littérature biomédicale (text mining)

Score GDA (Gene-Disease Association) : 0 à 1
  - 1.0 : Association très bien documentée
  - 0.3+ : Seuil minimum recommandé
  - Score composite : evidence_index × dsi × dpi
  
DSI (Disease Specificity Index) : 0-1, mesure la spécificité 
      d'un gène pour une maladie (proche de 1 = très spécifique)
DPI (Disease Pleiotropy Index) : proportion des catégories de maladies
"""

import time
import json
import logging
import requests
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)


@dataclass
class GeneDiseaseAssociation:
    """
    Association gène-maladie depuis DisGeNET.
    
    Attributes:
        gene_symbol   : Symbole HGNC du gène (ex: BRCA1, TP53)
        gene_id       : NCBI Gene ID
        disease_name  : Nom de la maladie
        disease_id    : Identifiant UMLS (ex: C0006142 = breast cancer)
        score         : Score GDA composite [0,1]
        dsi           : Disease Specificity Index
        dpi           : Disease Pleiotropy Index
        sources       : Sources de données soutenant l'association
        pmid_count    : Nombre d'articles PubMed cités
        association_type : Type (Biomarker, GeneticVariation, etc.)
    """
    gene_symbol: str
    gene_id: str
    disease_name: str
    disease_id: str
    score: float
    dsi: float
    dpi: float
    sources: List[str]
    pmid_count: int
    association_type: str
    year_initial: Optional[int] = None
    year_final: Optional[int] = None

    def to_dict(self) -> Dict:
        return asdict(self)


class DisGeNETCollector:
    """
    Collecteur de données DisGeNET via API REST v7.
    
    Documentation API: https://www.disgenet.com/api
    
    Endpoints principaux :
    - /gda/gene/{gene_id}    : Associations pour un gène
    - /gda/disease/{umls}    : Associations pour une maladie
    - /gene/search/{symbol}  : Recherche de gènes par symbole
    - /disease/search/{name} : Recherche de maladies par nom
    
    Args:
        api_key: Clé API DisGeNET (créer un compte sur disgenet.com)
        score_threshold: Score GDA minimum (recommandé: 0.3)
    """

    BASE_URL = "https://www.disgenet.com/api"

    def __init__(
        self,
        api_key: str,
        score_threshold: float = 0.3,
        save_dir: str = "data/raw/disgenet"
    ):
        self.api_key = api_key
        self.score_threshold = score_threshold
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        })

        logger.info(f"DisGeNETCollector — Score threshold: {score_threshold}")

    def authenticate(self) -> bool:
        """
        Authentification et obtention du token JWT.
        
        DisGeNET v7 utilise JWT (JSON Web Token) pour l'authentification.
        Le token expire après 24h.
        """
        try:
            response = requests.post(
                f"{self.BASE_URL}/auth/",
                data={"email": "user@example.com", "password": "password"},
                headers={"Content-Type": "application/x-www-form-urlencoded"}
            )
            if response.status_code == 200:
                token = response.json().get("token")
                self.session.headers["Authorization"] = f"Bearer {token}"
                logger.info("Authentification DisGeNET réussie")
                return True
        except Exception as e:
            logger.error(f"Erreur authentification: {e}")
        return False

    def get_gene_associations(
        self,
        gene_symbol: str,
        limit: int = 100
    ) -> List[GeneDiseaseAssociation]:
        """
        Récupère toutes les maladies associées à un gène.
        
        Exemple: gene_symbol="BRCA1" → liste des cancers associés
        
        Args:
            gene_symbol: Symbole du gène (ex: "BRCA1", "TP53", "APOE")
            limit: Nombre maximum d'associations
            
        Returns:
            Liste d'associations gène-maladie triées par score
        """
        url = f"{self.BASE_URL}/gda/gene/{gene_symbol}"
        params = {
            "source": "ALL",            # Toutes les sources
            "format": "json",
            "limit": limit,
            "min_score": self.score_threshold
        }

        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            associations = []
            for item in data:
                try:
                    assoc = self._parse_association(item)
                    if assoc and assoc.score >= self.score_threshold:
                        associations.append(assoc)
                except Exception as e:
                    logger.warning(f"Erreur parsing association: {e}")

            # Trier par score décroissant
            associations.sort(key=lambda x: x.score, reverse=True)
            logger.info(f"Gène {gene_symbol}: {len(associations)} associations trouvées")
            return associations

        except requests.RequestException as e:
            logger.error(f"Erreur API DisGeNET pour {gene_symbol}: {e}")
            return []

    def get_disease_associations(
        self,
        disease_umls: str,
        limit: int = 100
    ) -> List[GeneDiseaseAssociation]:
        """
        Récupère tous les gènes associés à une maladie (par UMLS ID).
        
        UMLS (Unified Medical Language System) : système de codage médical
        Exemples :
        - C0006142 : Breast Neoplasms (cancer du sein)
        - C0002395 : Alzheimer Disease
        - C0011854 : Diabetes Mellitus, Type 2
        
        Args:
            disease_umls: Code UMLS de la maladie
        """
        url = f"{self.BASE_URL}/gda/disease/{disease_umls}"
        params = {
            "source": "ALL",
            "format": "json",
            "limit": limit,
            "min_score": self.score_threshold
        }

        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            associations = [self._parse_association(item) for item in data]
            associations = [a for a in associations if a is not None]
            associations.sort(key=lambda x: x.score, reverse=True)

            return associations

        except requests.RequestException as e:
            logger.error(f"Erreur API DisGeNET pour maladie {disease_umls}: {e}")
            return []

    def _parse_association(self, item: Dict) -> Optional[GeneDiseaseAssociation]:
        """Parse un item JSON de l'API DisGeNET."""
        try:
            return GeneDiseaseAssociation(
                gene_symbol=item.get("gene_symbol", ""),
                gene_id=str(item.get("ncbi_gene_id", "")),
                disease_name=item.get("disease_name", ""),
                disease_id=item.get("disease_id", ""),
                score=float(item.get("score", 0)),
                dsi=float(item.get("dsi", 0)),
                dpi=float(item.get("dpi", 0)),
                sources=item.get("source", "").split(";") if item.get("source") else [],
                pmid_count=int(item.get("pmid_count", 0)),
                association_type=item.get("type", ""),
                year_initial=item.get("year_initial"),
                year_final=item.get("year_final")
            )
        except Exception:
            return None

    def collect_for_gene_list(
        self,
        genes: List[str],
        save: bool = True
    ) -> pd.DataFrame:
        """
        Collecte les associations pour une liste de gènes.
        Retourne un DataFrame pandas pour l'analyse.
        
        Args:
            genes: Liste de symboles de gènes
            save: Sauvegarder en CSV
        """
        all_associations = []

        for gene in genes:
            assocs = self.get_gene_associations(gene)
            all_associations.extend([a.to_dict() for a in assocs])
            time.sleep(0.5)  # Respecter le rate limit

        df = pd.DataFrame(all_associations)

        if save and not df.empty:
            output_path = self.save_dir / "gene_disease_associations.csv"
            df.to_csv(output_path, index=False)
            logger.info(f"Sauvegardé: {output_path}")

        return df

    def create_mock_data(self) -> pd.DataFrame:
        """
        Crée des données simulées pour tester le pipeline sans API.
        Utile pour le développement et les tests.
        
        Dans un vrai projet, remplacer par la vraie API.
        """
        mock_data = [
            {"gene_symbol": "BRCA1", "gene_id": "672",
             "disease_name": "Breast Neoplasms", "disease_id": "C0006142",
             "score": 0.9, "dsi": 0.7, "dpi": 0.3,
             "sources": ["OMIM", "ClinVar"], "pmid_count": 450, 
             "association_type": "GeneticVariation"},
            {"gene_symbol": "BRCA2", "gene_id": "675",
             "disease_name": "Breast Neoplasms", "disease_id": "C0006142",
             "score": 0.88, "dsi": 0.72, "dpi": 0.28,
             "sources": ["OMIM"], "pmid_count": 380,
             "association_type": "GeneticVariation"},
            {"gene_symbol": "TP53", "gene_id": "7157",
             "disease_name": "Lung Neoplasms", "disease_id": "C0024117",
             "score": 0.85, "dsi": 0.4, "dpi": 0.6,
             "sources": ["UniProt", "literature"], "pmid_count": 620,
             "association_type": "Biomarker"},
            {"gene_symbol": "APOE", "gene_id": "348",
             "disease_name": "Alzheimer Disease", "disease_id": "C0002395",
             "score": 0.92, "dsi": 0.8, "dpi": 0.2,
             "sources": ["OMIM", "GWAS"], "pmid_count": 890,
             "association_type": "GeneticVariation"},
            {"gene_symbol": "LRRK2", "gene_id": "120892",
             "disease_name": "Parkinson Disease", "disease_id": "C0030567",
             "score": 0.87, "dsi": 0.85, "dpi": 0.15,
             "sources": ["OMIM", "ClinVar", "GWAS"], "pmid_count": 340,
             "association_type": "GeneticVariation"},
            {"gene_symbol": "INS", "gene_id": "3630",
             "disease_name": "Diabetes Mellitus, Type 2", "disease_id": "C0011860",
             "score": 0.78, "dsi": 0.6, "dpi": 0.4,
             "sources": ["UniProt"], "pmid_count": 250,
             "association_type": "Biomarker"},
            {"gene_symbol": "CFTR", "gene_id": "1080",
             "disease_name": "Cystic Fibrosis", "disease_id": "C0010674",
             "score": 0.95, "dsi": 0.95, "dpi": 0.05,
             "sources": ["OMIM", "ClinVar"], "pmid_count": 520,
             "association_type": "GeneticVariation"},
            {"gene_symbol": "EGFR", "gene_id": "1956",
             "disease_name": "Lung Neoplasms", "disease_id": "C0024117",
             "score": 0.83, "dsi": 0.5, "dpi": 0.5,
             "sources": ["literature"], "pmid_count": 410,
             "association_type": "Biomarker"},
        ]

        df = pd.DataFrame(mock_data)
        output_path = self.save_dir / "gene_disease_mock.csv"
        df.to_csv(output_path, index=False)
        logger.info(f"Données mock créées: {output_path}")
        return df


# ════════════════════════════════════════════════════════════
# COLLECTEUR OMIM
# ════════════════════════════════════════════════════════════

class OMIMCollector:
    """
    Collecte des données depuis OMIM (Online Mendelian Inheritance in Man).
    
    OMIM est la référence en génétique médicale mendélienne.
    Il catalogue les gènes et les phénotypes génétiques héréditaires.
    
    Types d'entrées OMIM :
    * : Gène avec fonction connue
    # : Description phénotypique avec base moléculaire connue
    % : Description phénotypique sans base moléculaire connue
    ^ : Entrée obsolète
    + : Gène avec description phénotypique incluse
    
    API OMIM : https://www.omim.org/api (clé requise, gratuite pour recherche)
    """

    BASE_URL = "https://api.omim.org/api"

    def __init__(
        self,
        api_key: str,
        save_dir: str = "data/raw/omim"
    ):
        self.api_key = api_key
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def search_gene(self, gene_symbol: str) -> List[Dict]:
        """
        Recherche les entrées OMIM pour un gène.
        
        Args:
            gene_symbol: Symbole du gène (ex: "BRCA1")
        """
        params = {
            "search": gene_symbol,
            "filter": "gene",
            "format": "json",
            "apiKey": self.api_key
        }

        try:
            response = requests.get(
                f"{self.BASE_URL}/entry/search",
                params=params,
                timeout=15
            )
            response.raise_for_status()
            data = response.json()
            return data.get("omim", {}).get("searchResponse", {}).get("entryList", [])

        except requests.RequestException as e:
            logger.error(f"Erreur OMIM search {gene_symbol}: {e}")
            return []

    def get_entry(self, mim_number: str, include: str = "all") -> Optional[Dict]:
        """
        Récupère une entrée OMIM complète par son numéro MIM.
        
        Args:
            mim_number: Numéro MIM (ex: "113705" pour BRCA1)
            include: Données à inclure ("all", "text", "allelicVariantList")
        """
        params = {
            "mimNumber": mim_number,
            "include": include,
            "format": "json",
            "apiKey": self.api_key
        }

        try:
            response = requests.get(
                f"{self.BASE_URL}/entry",
                params=params,
                timeout=15
            )
            response.raise_for_status()
            return response.json()

        except requests.RequestException as e:
            logger.error(f"Erreur OMIM get {mim_number}: {e}")
            return None

    def create_mock_data(self) -> List[Dict]:
        """Données OMIM simulées pour tests."""
        mock_entries = [
            {
                "mim_number": "113705",
                "gene_symbol": "BRCA1",
                "title": "Breast Cancer, Familial 1",
                "gene_name": "Breast Cancer 1, Early Onset",
                "phenotypes": ["Breast-ovarian cancer, familial 1"],
                "inheritance": "Autosomal dominant",
                "chromosome": "17q21",
                "description": "Tumor suppressor gene involved in DNA repair..."
            },
            {
                "mim_number": "104311",
                "gene_symbol": "APOE",
                "title": "Apolipoprotein E",
                "gene_name": "Apolipoprotein E",
                "phenotypes": ["Alzheimer disease 2", "Lipoprotein disorders"],
                "inheritance": "Complex",
                "chromosome": "19q13.2",
                "description": "Risk factor for late-onset Alzheimer disease..."
            },
            {
                "mim_number": "191170",
                "gene_symbol": "TP53",
                "title": "Tumor Protein p53",
                "gene_name": "Tumor Protein p53",
                "phenotypes": ["Li-Fraumeni syndrome"],
                "inheritance": "Autosomal dominant",
                "chromosome": "17p13.1",
                "description": "Critical tumor suppressor and transcription factor..."
            }
        ]

        output_path = self.save_dir / "omim_mock.json"
        with open(output_path, 'w') as f:
            json.dump(mock_entries, f, indent=2)

        return mock_entries


if __name__ == "__main__":
    """Test rapide des collecteurs."""
    logging.basicConfig(level=logging.INFO)

    print("\n" + "="*50)
    print("TEST DISGENET — Données mock")
    print("="*50)

    collector = DisGeNETCollector(
        api_key="DEMO_KEY",
        score_threshold=0.3,
        save_dir="data/raw/disgenet"
    )

    df = collector.create_mock_data()
    print(f"\n{df[['gene_symbol', 'disease_name', 'score']].to_string()}")

    print("\n" + "="*50)
    print("TEST OMIM — Données mock")
    print("="*50)

    omim = OMIMCollector(api_key="DEMO_KEY", save_dir="data/raw/omim")
    entries = omim.create_mock_data()
    print(f"Entrées OMIM créées: {len(entries)}")
    for e in entries:
        print(f"  {e['gene_symbol']}: {e['title']}")