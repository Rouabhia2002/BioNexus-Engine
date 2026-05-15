from neo4j import GraphDatabase

# Identifiants directs de ton Docker
URI = "bolt://localhost:7687"
USER = "neo4j"
PASSWORD = "password123"

try:
    # 1. Établir la connexion
    driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))
    
    # 2. Ouvrir une session et envoyer une commande
    with driver.session() as session:
        # On demande à Neo4j de nous renvoyer un message
        result = session.run("RETURN 'Bravo ! Python et Neo4j sont connectés !' AS message")
        
        # Afficher le résultat
        print(f"✅ Résultat : {result.single()['message']}")
        
    # 3. Fermer proprement
    driver.close()

except Exception as e:
    print(f"❌ Erreur de connexion : {e}")
    print("\n💡 Rappel : Vérifie que ton container Docker tourne (sudo docker ps)")