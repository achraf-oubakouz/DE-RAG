# Assistant RAG pour l'ingénierie des données

Projet académique visant à créer un assistant de recherche bilingue (français
et anglais) dans les domaines de l'ingénierie des données et du Big Data. Le
corpus comprend 17 documents publics (pages HTML et articles PDF) dont les
sources, métadonnées et état de collecte sont suivis dans
[`data/manifest.csv`](data/manifest.csv), et une base documentaire interne
([`data/raw/internal/`](data/raw/internal/)).

## Fonctionnalités

| Exigence | Mise en œuvre |
|---|---|
| Chercher dans des PDF, des articles et des bases internes | PDF (PyMuPDF), pages HTML (Beautiful Soup), documents internes Markdown, texte, Word et PDF (LlamaIndex `SimpleDirectoryReader`) |
| Répondre avec des références | Chaîne LangChain (retriever FAISS → prompt → `ChatGroq`) ; chaque citation [S1] doit désigner un passage fourni, sinon la réponse est rejetée |
| Résumer les sources | Bouton « Résumer » sur chaque source citée et commande `summarization` : résumé du document entier, chaque point cite ses passages |
| Qualité du découpage | `SentenceSplitter` de LlamaIndex, taille mesurée en jetons du modèle d'embeddings ; aucun segment tronqué |
| Choix de l'embedding | `intfloat/multilingual-e5-small`, retenu après comparaison chiffrée |
| Évaluation de la pertinence des citations | Jeu de 41 questions annotées, métriques de recherche, notation des citations par cross-encoder |

Les choix et les résultats sont détaillés dans
[`docs/evaluation.md`](docs/evaluation.md).

## Architecture

```text
Manifeste (HTML, PDF) ─┐
                       ├─ ingestion ─ découpage LlamaIndex ─ embeddings E5 ─ index FAISS
data/raw/internal/ ────┘   (250 jetons, chevauchement 40)

Question ─ retriever LangChain (FAISS) ─ prompt ─ ChatGroq ─ vérification des citations ─ réponse
Document ─ sélection MMR des passages ─ prompt ─ ChatGroq ─ vérification des citations ─ résumé (cache)
```

- **LlamaIndex** prend en charge l'ingestion de la base interne et le découpage.
- **LangChain** prend en charge la recherche (un `BaseRetriever` sur l'index FAISS)
  et les chaînes de génération et de résumé avec `ChatGroq`.
- **FAISS** sert de base vectorielle locale (`IndexFlatIP` sur vecteurs normalisés).

## Démonstration Docker (L3)

Pour utiliser l'interface web locale, renseigner `GROQ_API_KEY` dans
`.env`, puis lancer `docker compose up --build -d ui` et ouvrir
[l’assistant](http://localhost:8080). Le formulaire utilise la même génération
que la CLI, affiche les sources citées et propose de résumer chaque document
cité. L'historique des questions est gardé dans le navigateur : rouvrir une
réponse ne consomme aucune requête. Les résumés sont mis en cache dans un
volume Docker et survivent aux reconstructions de l'image. Pour arrêter l'interface, exécuter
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
extraire le contenu principal des pages HTML : menus, bandeaux, fils d'Ariane et
commentaires sont retirés, et le texte en ligne (code, liens) reste sur sa ligne.
Le `SentenceSplitter` de LlamaIndex découpe ensuite le texte en segments de
250 jetons du modèle d'embeddings, avec un chevauchement de 40 jetons, en
privilégiant les frontières de paragraphe puis de phrase. Les métadonnées et
les numéros de page des PDF sont conservés.

Les embeddings utilisent `intfloat/multilingual-e5-small` (512 jetons au
maximum) sur CPU, avec les préfixes `query:` et `passage:` attendus par le
modèle. L'indexation refuse de construire un index si un segment dépasse la
limite du modèle : aucun texte n'est tronqué en silence. FAISS indexe les
vecteurs normalisés avec `IndexFlatIP`; le produit scalaire correspond ainsi à
la similarité cosinus. Les fichiers d'index conservent les métadonnées et le
texte de chaque segment dans `data/index/`. Le premier lancement télécharge le
modèle.

Pour ajouter un document à la base interne, déposez un fichier `.md`, `.txt`,
`.docx` ou `.pdf` dans `data/raw/internal/` puis relancez les trois étapes
ci-dessous (ou reconstruisez l'image Docker).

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

La génération est une chaîne LangChain qui utilise `ChatGroq`
(`langchain-groq`) et le modèle `openai/gpt-oss-120b` par défaut. La clé doit être ajoutée dans le fichier local `.env`, chargé via
`python-dotenv`. Le fichier `.env` est ignoré par Git; ne partagez et ne
commitez jamais sa valeur. `.env.example` indique les variables attendues.
`GROQ_MODEL` permet de remplacer le modèle sans modifier le code.

Pour générer une réponse avec ses citations:

```powershell
uv run python -m de_rag_assistant.generation "Comment fonctionnent les transactions SQL ?"
```

Pour résumer un document du corpus (une requête, puis mise en cache) :

```powershell
uv run python -m de_rag_assistant.summarization POSTGRES-03
```

## Évaluation

Pour vérifier une réponse avant de l'afficher, ajouter `--verify` à la
commande de génération. Cette option, désactivée par défaut, demande au modèle
de confronter chaque affirmation aux mêmes passages. Une affirmation conservée
doit être accompagnée d'un extrait retrouvé dans le passage indiqué. La présence
de cet extrait ne garantit pas à elle seule que l'affirmation est exacte.

```powershell
# Compare découpages et embeddings : local, aucune requête au LLM.
uv run python -m de_rag_assistant.evaluation retrieval
# Note la pertinence des citations : une requête par question non encore en cache.
uv run python -m de_rag_assistant.evaluation citations --max-questions 12
```

Les questions annotées sont dans `data/eval/questions.jsonl`, les résultats
dans `data/eval/results/` et les réponses générées pour l'évaluation dans
`data/eval/answers_cache.json` (relancer l'évaluation ne consomme alors aucune
requête). L'analyse est dans [`docs/evaluation.md`](docs/evaluation.md).

## Organisation

- `data/raw/html/` et `data/raw/pdf/` : documents sources collectés.
- `data/raw/internal/` : base documentaire interne (Markdown, texte, Word, PDF).
- `data/eval/` : questions annotées, résultats et réponses de l'évaluation.
- `data/processed/` : documents extraits et segments.
- `data/index/` : index FAISS persisté et métadonnées des segments.
- `src/de_rag_assistant/` : code source Python.
- `tests/` : tests automatisés.

