# Assistant RAG pour l'ingénierie des données

Projet académique visant à créer un assistant de recherche bilingue (français
et anglais) dans les domaines de l'ingénierie des données et du Big Data. Le
corpus initial est limité à 15 documents sélectionnés. Les sources, leurs
métadonnées et leur état de collecte sont suivis dans
[`data/manifest.csv`](data/manifest.csv).

## État du projet

Le corpus initial est collecté et vérifié. L'extraction, le nettoyage, le
découpage en segments traçables, la génération d'embeddings et l'indexation
FAISS sont implémentés. La recherche, la génération de réponses et l'évaluation
restent à réaliser.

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

## Organisation

- `data/raw/html/` et `data/raw/pdf/` : documents sources collectés.
- `data/processed/` : futurs documents extraits et nettoyés.
- `data/index/` : index FAISS persisté et métadonnées des segments.
- `src/de_rag_assistant/` : code source Python.
- `tests/` : tests automatisés.

La documentation du projet et les docstrings sont rédigées en français. Les
titres originaux et les métadonnées des documents sources restent dans leur
langue d'origine dans le manifeste.