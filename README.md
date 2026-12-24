# DataLoom : assistant RAG pour l'ingénierie des données

Assistant de recherche bilingue (français et anglais) qui répond aux questions
techniques sur l'ingénierie des données à partir d'un corpus de documents
hétérogènes, et **cite la source de chaque affirmation**. Projet d'agent IA du
cours *Développement et déploiement d'applications intelligentes*.

- **Corpus** : 17 documents publics (16 pages HTML de documentations officielles
  et 1 article PDF) suivis dans [`data/manifest.csv`](data/manifest.csv), et une
  base documentaire interne ([`data/raw/internal/`](data/raw/internal/)).
- **Thèmes** : Spark, Kafka, Airflow, PostgreSQL, Python, Apache Beam, Azure
  Data Factory.
- **Fiche de cadrage** : [`docs/Oubakouz-Sadoumi_ProjetXX.md`](docs/Oubakouz-Sadoumi_ProjetXX.md)

![Réponse sourcée et résumé d'un document](docs/images/maquette-reponse.png)

## Sommaire

1. [Démarrage rapide](#démarrage-rapide)
2. [Fonctionnalités](#fonctionnalités)
3. [Architecture](#architecture)
4. [Utilisation](#utilisation)
5. [Configuration](#configuration)
6. [Résultats mesurés](#résultats-mesurés)
7. [Tests et intégration continue](#tests-et-intégration-continue)
8. [Sécurité et garde-fous](#sécurité-et-garde-fous)
9. [Limites et pistes d'amélioration](#limites-et-pistes-damélioration)
10. [Développement local](#développement-local)
11. [Organisation du dépôt](#organisation-du-dépôt)
12. [Équipe](#équipe)

## Démarrage rapide

Prérequis : Docker et Docker Compose (conteneurs Linux), une connexion Internet
pour la première construction.

```sh
git clone https://github.com/achraf-oubakouz/DE-RAG.git
cd DE-RAG
docker compose run --build --rm assistant
```

Cette commande unique installe les dépendances figées (`uv.lock`), télécharge
le modèle d'embeddings, construit l'index à partir du corpus puis lance une
démonstration :

1. **Scénario principal** : la question « Comment annuler une transaction
   PostgreSQL avant sa validation ? » retrouve le passage du tutoriel
   PostgreSQL 17 qui explique `ROLLBACK`.
2. **Scénario dégradé** : une question hors corpus (« Quelle météo est prévue
   demain à Casablanca ? ») ne renvoie aucun passage au seuil de démonstration
   de 0,99, et l'assistant s'abstient.

Sans clé API, la démonstration s'arrête à la recherche locale. Avec une clé,
elle génère aussi la réponse citée.

### Interface web

1. Créer une clé gratuite sur [console.groq.com](https://console.groq.com).
2. Copier `.env.example` en `.env` et y renseigner `GROQ_API_KEY`.
3. Lancer l'interface puis ouvrir [http://localhost:8080](http://localhost:8080) :

```sh
docker compose up --build -d ui
```

Pour l'arrêter : `docker compose stop ui`.

## Fonctionnalités

| Exigence du sujet | Mise en œuvre |
|---|---|
| Interroger un corpus hétérogène en langage naturel | Questions en français ou en anglais ; recherche sémantique interlingue (une question en français trouve un document anglais) |
| Chercher dans des PDF, des articles et des bases internes | PDF (PyMuPDF), pages HTML (Beautiful Soup), base interne Markdown, texte, Word et PDF (LlamaIndex `SimpleDirectoryReader`) |
| Répondre avec des références | Chaque affirmation cite son passage ([S1], [S2]…) avec un lien vers la page d'origine ; une citation vers un passage non fourni fait rejeter la réponse |
| Résumer les sources | Bouton « Résumer » sur chaque source citée : résumé du document entier, chaque point cité ; mis en cache |
| Qualité du découpage | `SentenceSplitter` de LlamaIndex, 250 jetons du modèle d'embeddings ; aucun segment tronqué |
| Choix de l'embedding | `intfloat/multilingual-e5-small`, retenu après comparaison de six configurations |
| Évaluation de la pertinence des citations | 41 questions annotées, métriques de recherche, citations notées par un cross-encoder, relecture manuelle |
| Partie apprentissage automatique | Détecteur de questions hors corpus (régression logistique, scikit-learn) : une question hors corpus reçoit une réponse immédiate, sans appel au LLM |

Autres fonctions : abstention quand le corpus ne répond pas, historique des
questions dans le navigateur (rouvrir une réponse ne consomme aucune requête),
vérificateur facultatif des affirmations (`--verify`).

## Architecture

### Indexation (à la construction de l'image)

```mermaid
flowchart LR
    M[Manifeste<br/>16 HTML + 1 PDF] --> I[Ingestion<br/>Beautiful Soup, PyMuPDF]
    B[Base interne<br/>Markdown, texte, Word, PDF] --> L[LlamaIndex<br/>SimpleDirectoryReader]
    L --> I
    I --> C[Nettoyage<br/>menus, bandeaux, commentaires retirés]
    C --> D[Découpage LlamaIndex<br/>SentenceSplitter, 250 jetons, chevauchement 40]
    D --> E[Embeddings<br/>multilingual-e5-small, CPU]
    E --> F[(Index FAISS<br/>IndexFlatIP, 1 029 segments)]
```

### Réponse à une question

```mermaid
flowchart LR
    U[Utilisateur] -->|question| W[Interface web / CLI]
    W --> R[Retriever LangChain]
    R -->|query: + question| F[(Index FAISS)]
    F -->|5 passages + provenance| D{Détecteur<br/>hors corpus}
    D -->|hors corpus| H[Réponse immédiate<br/>sans appel au LLM]
    D -->|dans le corpus| P[Prompt LangChain<br/>passages = données non fiables]
    P --> G[ChatGroq<br/>openai/gpt-oss-120b]
    G --> V{Contrôle des citations}
    V -->|citations valides| W
    V -->|citation inventée| X[Réponse rejetée]
    V -->|aucune preuve| A[Abstention]
```

### Parcours d'une requête

1. L'interface envoie la question au serveur (`POST /api/question`), qui vérifie
   sa longueur (1 à 2 000 caractères) et la présence de la clé.
2. Le retriever LangChain encode `query: <question>` avec E5-small et récupère
   les 5 segments les plus proches dans FAISS, avec titre, URL et page.
   Un segment contenant un identifiant technique de la question
   (`spark.sql.shuffle.partitions`) est remonté en tête.
3. Si aucun segment n'est retrouvé, l'assistant s'abstient sans appeler le
   modèle. Le détecteur hors corpus (régression logistique sur 12 signaux tirés
   des scores et du vocabulaire) décide ensuite si la question relève du
   corpus ; sinon, l'assistant répond aussitôt qu'elle en sort, sans requête
   Groq, et l'interface affiche « HORS CORPUS · SANS APPEL AU LLM ».
4. Le prompt présente les passages numérotés [S1] à [S5] comme des données non
   fiables ; `ChatGroq` rédige la réponse dans la langue de la question.
5. Le code normalise les marqueurs (`【S1】`, `[**S1**]` → `[S1]`) et rejette la
   réponse si elle cite un passage non fourni.
6. L'interface affiche la réponse, les citations cliquables et les sources, et
   l'enregistre dans l'historique du navigateur.

Rôle des bibliothèques :

- **LlamaIndex** : lecture de la base interne et découpage en jetons.
- **LangChain** : retriever sur l'index FAISS, prompts et chaînes `ChatGroq`
  pour les réponses et les résumés.
- **FAISS** : base vectorielle locale, recherche exacte par similarité cosinus.
- **scikit-learn** : détecteur de questions hors corpus, entraîné à la
  construction de l'image.

## Utilisation

### Interface web

- Poser une question ou choisir une suggestion ; cliquer sur une citation pour
  ouvrir la source.
- « Résumer » à côté d'une source : résumé du document entier, avec ses
  citations. Un résumé déjà demandé est servi depuis le cache, sans requête.
- Le menu de gauche (repliable) contient l'historique : cliquer sur une question
  rouvre sa réponse, « × » la supprime.

### Ligne de commande (dans l'image)

```sh
# Réponse citée
docker compose run --rm assistant python -m de_rag_assistant.generation "Comment fonctionne une transaction PostgreSQL ?"
# Avec le vérificateur des affirmations (un second appel au modèle)
docker compose run --rm assistant python -m de_rag_assistant.generation --verify "What is log compaction in Kafka?"
# Recherche seule, sans appel au modèle
docker compose run --rm assistant python -m de_rag_assistant.retrieval "Qu'est-ce qu'une PCollection ?"
# Résumé d'un document
docker compose run --rm assistant python -m de_rag_assistant.summarization POSTGRES-03
```

### Ajouter un document à la base interne

Déposer un fichier `.md`, `.txt`, `.docx` ou `.pdf` dans `data/raw/internal/`,
puis reconstruire l'image (`docker compose up --build -d ui`). Aucun manifeste
n'est nécessaire : l'identifiant, le titre et la langue sont déduits du fichier.
Pour un document public, ajouter une ligne au manifeste avec sa source et sa
licence.

## Configuration

| Variable | Rôle | Défaut |
|---|---|---|
| `GROQ_API_KEY` | Clé de l'API Groq ; sans elle, seule la recherche locale fonctionne | aucune |
| `GROQ_MODEL` | Modèle de génération | `openai/gpt-oss-120b` |
| `DE_RAG_CACHE_DIR` | Dossier du cache des résumés | `data/cache` (volume `summaries-cache` dans Docker) |
| `DE_RAG_SCOPE` | `off` désactive le détecteur de questions hors corpus | activé |

La clé se place dans `.env` (voir [`.env.example`](.env.example)). Ce fichier
est ignoré par Git et n'est pas copié dans l'image : ne jamais le commiter.

## Résultats mesurés

Détails, méthode et analyse des erreurs : [`docs/evaluation.md`](docs/evaluation.md).
Résultats bruts : [`data/eval/results/`](data/eval/results/).

**Recherche** (41 questions annotées, dont 19 posées dans l'autre langue que
leur document ; calcul local, sans LLM) :

| Configuration | Part du segment encodée | hit@1 | hit@5 | MRR@10 |
|---|---|---|---|---|
| Version initiale : MiniLM, 1 200 caractères | 48 % | 87,8 % | 100 % | 0,929 |
| **Version actuelle : E5-small, 250 jetons** | **100 %** | **95,1 %** | 95,1 % | **0,951** |

**Citations** (12 questions réparties sur tous les thèmes, pipeline complet) :

| Mesure | Résultat |
|---|---|
| Réponses qui citent leurs sources | 100 % (12/12) |
| Citations vers un document attendu | 97 % |
| Citations jugées pertinentes par le cross-encoder | 81 % |

**Détection des questions hors corpus** (137 questions étiquetées, validation
croisée à 5 plis répétée 10 fois, calcul local) :

| Approche | Exactitude équilibrée | Vraies questions refusées | AUC |
|---|---|---|---|
| Seuil sur le meilleur score | 85,7 % | 17,5 % | 0,857 |
| Règle manuelle (nom inconnu ou score faible) | 90,4 % | 17,5 % | 0,904 |
| **Régression logistique (retenue)** | **95,7 %** | **4,4 %** | **0,984** |

Au seuil de production (0,6), 95 % des questions hors sujet et 97 % des
questions sur des outils absents du corpus sont bloquées avant tout appel au
LLM, pour 3,9 % de vraies questions refusées.

**Vérificateur** : sur 12 questions inédites, 11/12 réponses entièrement
correctes sans vérification contre 8/12 avec ; il reste donc désactivé par
défaut.

Reproduire :

```powershell
uv run python -m de_rag_assistant.evaluation retrieval          # local, aucune requête au LLM
uv run python -m de_rag_assistant.evaluation citations --max-questions 12
uv run python -m de_rag_assistant.scope evaluate                # détecteur hors corpus, local
```

Les réponses générées pour l'évaluation sont en cache
(`data/eval/answers_cache.json`) : relancer l'évaluation ne consomme aucune
requête.

## Tests et intégration continue

```powershell
uv run python -m unittest discover -s tests
```

60 tests couvrent l'extraction, le découpage, l'indexation, la recherche, la
génération, les résumés, la vérification, l'évaluation et le détecteur hors
corpus. Ils utilisent un
modèle de chat simulé : **aucun test n'appelle Groq**.

La CI GitHub Actions ([`deployment.yml`](.github/workflows/deployment.yml))
s'exécute à chaque push et pull request : construction de l'image depuis un
checkout propre, démonstration sans clé, puis tests dans la même image.
[`docs/verification-l3.md`](docs/verification-l3.md) consigne la vérification
manuelle d'un clone vierge du 7 décembre (version initiale, avant le passage à
Groq).

## Sécurité et garde-fous

- **Réponses limitées au corpus** : le modèle ne reçoit que les passages
  retrouvés et doit s'abstenir s'ils ne suffisent pas ; une question détectée
  hors corpus n'est pas envoyée au modèle.
- **Citations contrôlées** : une réponse qui cite un passage non fourni est
  rejetée ; une réponse vide aussi.
- **Injection de consignes** : le contenu des documents est présenté au modèle
  comme des données non fiables, dont il ne doit jamais suivre les instructions.
- **Agent en lecture seule** : l'assistant n'exécute aucun code, n'écrit dans
  aucune base et n'agit sur aucun système ; il lit le corpus et répond.
- **Données envoyées** : seuls la question et les passages retenus sont transmis
  à Groq, ce que l'interface indique.
- **Entrées validées** : longueur des questions, format JSON, identifiants de
  document ; messages d'erreur sans détail technique.
- **Exposition locale** : l'interface n'écoute que sur `127.0.0.1:8080`.
- **Secrets** : la clé reste dans `.env`, hors de Git et de l'image.

## Limites et pistes d'amélioration

**Limites constatées**

1. **Questions en anglais sur un document français** : E5-small manque
   complètement deux questions de ce type (Q20 sur `DISTINCT`, Q41 sur le guide
   interne), que la version initiale classait encore dans ses 5 premiers
   résultats.
2. **Citations trop larges** : le modèle cite parfois des passages d'exemples de
   code pour une affirmation générale. Le juge automatique sous-estime aussi la
   pertinence des paraphrases et des passages bilingues : les 81 % sont une
   borne basse.
3. **Vérificateur peu fiable** : sur des questions inédites, il a retiré des
   informations utiles (3 régressions sur 12) ; il reste facultatif.
4. **Pas de mémoire de conversation** : chaque question est traitée seule.
5. **Pas de journal des requêtes** : les questions, sources retenues et temps de
   réponse ne sont pas enregistrés.
6. **Quota de l'offre gratuite Groq** et serveur qui traite une question à la
   fois : non adapté à plusieurs utilisateurs simultanés.
7. **Corpus figé** : documents à une version donnée ; ajouter un document
   demande de reconstruire l'index.
8. **Évaluation limitée** : 41 questions rédigées par le binôme, pertinence
   mesurée au niveau du document et non du passage.

**Pistes, par priorité**

1. Recherche hybride (dense + lexicale) ou reranker multilingue sur les
   20 premiers candidats, pour les questions interlingues (limite 1).
2. Demander une citation par affirmation, vers le passage qui la contient
   (limite 2).
3. Journal structuré de chaque requête : question, passages, réponse, latence
   (limite 5).
4. Élargir le jeu d'évaluation avec des questions écrites par d'autres
   personnes et annoter le passage de réponse (limite 8).
5. Mémoire de conversation pour les questions de suivi (limite 4).

## Développement local

Python 3.13 et [`uv`](https://docs.astral.sh/uv/) :

```powershell
uv sync --locked
uv run python -m de_rag_assistant.ingestion   # documents -> data/processed/documents.json
uv run python -m de_rag_assistant.chunking    # segments  -> data/processed/chunks.json
uv run python -m de_rag_assistant.indexing    # index     -> data/index/
uv run python -m web.server                   # interface -> http://127.0.0.1:8080
```

Détails du pipeline :

- **Extraction** : Beautiful Soup garde le contenu principal des pages HTML et
  retire menus, barres d'outils, fils d'Ariane, bandeaux et commentaires ; le
  texte en ligne (code, liens) reste dans sa phrase. PyMuPDF extrait les PDF
  page par page.
- **Découpage** : `SentenceSplitter` de LlamaIndex, 250 jetons du tokenizer
  d'E5 avec 40 jetons de chevauchement, en privilégiant paragraphes puis
  phrases. Le découpeur de phrases est une expression régulière
  français/anglais, sans dépendance à des fichiers NLTK.
- **Embeddings** : `intfloat/multilingual-e5-small` (512 jetons au maximum) sur
  CPU, avec les préfixes `query:` et `passage:`. L'indexation refuse de
  construire l'index si un segment dépasse la limite du modèle.
- **Index** : FAISS `IndexFlatIP` sur vecteurs normalisés (produit scalaire =
  similarité cosinus) ; métadonnées et texte des segments dans `data/index/`.
- **Seuil** : aucun seuil de similarité par défaut ; `--min-score` dans la CLI.

## Organisation du dépôt

```text
.github/workflows/   CI : construction depuis un clone vierge, démo, tests
data/manifest.csv    inventaire du corpus public (source, version, licence)
data/raw/            documents HTML, PDF et base interne
data/eval/           questions annotées, réponses en cache, résultats
docs/                fiche de cadrage, évaluation, vérification, maquettes
src/de_rag_assistant/
  ingestion.py       extraction HTML, PDF et base interne (LlamaIndex)
  chunking.py        nettoyage et découpage (LlamaIndex SentenceSplitter)
  indexing.py        embeddings E5 et index FAISS
  retrieval.py       recherche sémantique
  generation.py      chaîne LangChain + ChatGroq, contrôle des citations
  summarization.py   résumé d'un document (sélection MMR, cache)
  verification.py    vérificateur facultatif des affirmations
  evaluation.py      évaluation de la recherche et des citations
  scope.py           détecteur de questions hors corpus (scikit-learn)
  demo.py            démonstration de la CI
web/                 serveur HTTP et interface (HTML, CSS, JavaScript)
tests/               tests unitaires (modèle de chat simulé)
```

## Équipe

| Membre | Contributions principales (historique Git) |
|---|---|
| Achraf Oubakouz | Corpus et manifeste, ingestion et découpage initiaux, embeddings et index FAISS, recherche et génération initiale, Docker, Compose et CI, première interface, vérificateur et évaluation du vérificateur |
| Hala Sadoumi | Refonte de l'interface, passage à Groq, historique, LangChain et LlamaIndex, base interne, résumés, évaluation de la recherche et des citations |
