# Assistant RAG pour l'ingénierie des données

Projet académique visant à créer un assistant de recherche bilingue (français
et anglais) dans les domaines de l'ingénierie des données et du Big Data. Le
corpus initial est limité à 15 documents sélectionnés. Les sources, leurs
métadonnées et leur état de collecte sont suivis dans
[`data/manifest.csv`](data/manifest.csv).

## État du projet

Le corpus initial est collecté et vérifié. Le projet Python est initialisé, mais
le pipeline RAG n'est pas encore implémenté.

## Environnement de développement

Le projet utilise Python 3.13 et `uv` pour déclarer les dépendances, produire
le fichier de verrouillage et synchroniser l'environnement virtuel.

```powershell
uv sync --locked
uv run python -c "import de_rag_assistant; print('Import du paquet réussi')"
```

Les dépendances applicatives seront ajoutées au fur et à mesure de
l'implémentation des phases correspondantes.

## Organisation

- `data/raw/html/` et `data/raw/pdf/` : documents sources collectés.
- `data/processed/` : futurs documents extraits et nettoyés.
- `data/index/` : futurs index de recherche persistés.
- `src/de_rag_assistant/` : code source Python.
- `tests/` : tests automatisés.

La documentation du projet et les docstrings sont rédigées en français. Les
titres originaux et les métadonnées des documents sources restent dans leur
langue d'origine dans le manifeste.