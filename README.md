# Assistant RAG pour l'ingénierie des données

Projet académique visant à créer un assistant de recherche bilingue (français
et anglais) dans les domaines de l'ingénierie des données et du Big Data. Le
corpus comprend 17 documents sélectionnés. Les sources, leurs
métadonnées et leur état de collecte sont suivis dans
[`data/manifest.csv`](data/manifest.csv).

## État du projet

Le corpus initial est collecté et vérifié. L'extraction, le nettoyage, le
découpage en segments traçables, la génération d'embeddings, l'indexation FAISS,
la recherche sémantique et la génération de réponses sourcées sont implémentés.
L'évaluation reste à réaliser.

## Démonstration Docker (L3)

Pour utiliser l'interface web locale, renseigner `GROQ_API_KEY` dans
`.env`, puis lancer `docker compose up --build -d ui` et ouvrir
[l’assistant](http://localhost:8080). Le formulaire utilise la même génération
que la CLI et affiche les sources citées. Pour arrêter l'interface, exécuter
`docker compose stop ui`.

Depuis la racine d'un clone vierge, avec Docker et Compose en mode conteneurs
Linux, lancer la démonstration en une commande :

```sh
docker compose run --build --rm assistant
```

La première construction nécessite Internet. Elle installe les dépendances
verrouillées, télécharge le modèle et construit l'index à partir du corpus.
Les exécutions suivantes réutilisent l'image. Sans clé, la démo affiche le
passage PostgreSQL qui explique `ROLLBACK`, puis vérifie qu'une question météo
ne renvoie aucun passage avec un seuil de démonstration de 0,99.

Pour la génération en direct, renseigner `GROQ_API_KEY` dans l'environnement
ou dans un fichier local `.env` (voir `.env.example`), puis relancer la même
commande. La réponse PostgreSQL doit citer ses sources, puis l'assistant doit
s'abstenir sur la météo. Seul l'appel à Groq nécessite Internet à l'exécution.
Pour poser une autre question dans l'image construite :

```sh
docker compose run --rm assistant python -m de_rag_assistant.generation "Comment fonctionne une transaction PostgreSQL ?"
```

La CI GitHub Actions construit l'image depuis un checkout propre, exécute
la démonstration sans clé et lance les tests dans cette image. Le journal
du job `clean-clone` conserve le résultat pour le commit testé.

## Environnement de développement

Le projet utilise Python 3.13 et `uv` pour déclarer les dépendances, produire
le fichier de verrouillage et synchroniser l'environnement virtuel.

```powershell
uv sync --locked
uv run python -m unittest discover -s tests
```

PyMuPDF est utilisé pour extraire le texte des PDF et Beautiful Soup pour
extraire le contenu principal des pages HTML. Le texte est normalisé sans
effacer les retours à la ligne utiles, puis découpé par défaut en segments de
1 200 caractères avec un chevauchement de 150 caractères. Les frontières de
paragraphe, de phrase ou de ligne sont privilégiées. Les métadonnées du
manifeste et les numéros de page des PDF sont conservés.

Les embeddings utilisent `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
sur CPU. FAISS indexe les vecteurs normalisés avec `IndexFlatIP`; le produit
scalaire correspond ainsi à la similarité cosinus. Les fichiers d'index
conservent les métadonnées et le texte de chaque segment dans `data/index/`.
Le premier lancement télécharge le modèle.

Pour extraire le corpus et enregistrer le résultat dans
`data/processed/documents.json`:

```powershell
uv run python -m de_rag_assistant.ingestion
```

Pour générer les segments dans `data/processed/chunks.json`:

```powershell
uv run python -m de_rag_assistant.chunking
```

Pour générer les embeddings et enregistrer l'index FAISS:

```powershell
uv run python -m de_rag_assistant.indexing
```

Pour rechercher les cinq segments les plus proches d'une question:

```powershell
uv run python -m de_rag_assistant.retrieval "Comment fonctionnent les transactions SQL ?"
```

Le seuil de similarité est désactivé par défaut afin de ne pas imposer une
valeur arbitraire avant l'évaluation; il peut être fourni avec `--min-score`.

La génération utilise le SDK `groq` et le modèle `openai/gpt-oss-120b` par
défaut, via l'API Groq. La clé doit être ajoutée dans le fichier local `.env`, chargé via
`python-dotenv`. Le fichier `.env` est ignoré par Git; ne partagez et ne
commitez jamais sa valeur. `.env.example` indique les variables attendues.
`GROQ_MODEL` permet de remplacer le modèle sans modifier le code.

Pour générer une réponse avec ses citations:

```powershell
uv run python -m de_rag_assistant.generation "Comment fonctionnent les transactions SQL ?"
```

## Organisation

- `data/raw/html/` et `data/raw/pdf/` : documents sources collectés.
- `data/processed/` : futurs documents extraits et nettoyés.
- `data/index/` : index FAISS persisté et métadonnées des segments.
- `src/de_rag_assistant/` : code source Python.
- `tests/` : tests automatisés.

