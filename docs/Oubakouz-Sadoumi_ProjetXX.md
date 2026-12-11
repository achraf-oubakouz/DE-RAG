# Fiche de cadrage du projet

**Cours** : Développement et déploiement d'applications intelligentes **Projet d'agent IA en binôme**

---

## 1. Identification du binôme

|  | Membre 1 | Membre 2 |
| :---- | :---- | :---- |
| Nom | Oubakouz | Sadoumi |
| Prénom | Achraf | Hala |
| Adresse courriel | **À COMPLÉTER** | **À COMPLÉTER** |
| Groupe / Section | **À COMPLÉTER** | **À COMPLÉTER** |

---

## 2. Projet choisi

- **Numéro du projet** : **À COMPLÉTER** (numéro exact dans `projets-agents-ia.md`)
- **Intitulé du projet** : **À COMPLÉTER** (intitulé exact de la liste officielle)
- **Type** : ☒ Informatique (1 à 20)  ☐ Industriel (21 à 40)
- **Catégorie** : **À COMPLÉTER** (par exemple : Recherche documentaire / RAG)

Objectif du sujet : permettre à un utilisateur d'interroger en langage naturel un
corpus de documents hétérogènes et d'obtenir des réponses sourcées.
Fonctionnalités attendues : chercher dans des PDF, des articles et des bases
internes, résumer les sources, répondre avec des références. Points clés :
qualité du découpage, choix de l'embedding, évaluation de la pertinence des
citations.

---

## 3. Descriptif proposé

**Problème à résoudre**

Un ingénieur des données passe beaucoup de temps à chercher une information
précise dans des documentations dispersées (Spark, Kafka, Airflow, PostgreSQL,
Python, Apache Beam, Azure Data Factory), en français ou en anglais, et dans les
documents internes de son équipe. Une recherche par mots-clés rate les
reformulations et les questions posées dans une autre langue que le document ;
un chatbot généraliste répond sans source vérifiable et peut inventer.

**Utilisateurs cibles**

Étudiants et ingénieurs des données qui consultent régulièrement ces
documentations, et équipes data qui veulent interroger leurs propres guides
internes.

**Fonctionnalités principales de l'agent**

1. Répondre en français ou en anglais à une question technique, uniquement à partir des passages retrouvés dans le corpus.
2. Citer chaque affirmation ([S1], [S2]…) avec un lien vers le document d'origine ; rejeter toute citation vers un passage non fourni.
3. Résumer un document cité, chaque point du résumé renvoyant à ses passages.
4. S'abstenir clairement quand le corpus ne contient pas la réponse.

**Périmètre retenu pour le cours**

| Inclus dans le projet | Exclu du projet (hors périmètre) |
| :---- | :---- |
| Corpus de 17 documents publics (HTML, PDF) et base interne (Markdown, texte, Word, PDF) | Exploration du web en direct, documents ajoutés pendant une conversation |
| Interface web locale, CLI, historique des questions dans le navigateur | Comptes utilisateurs, authentification, conversation à plusieurs tours |
| Évaluation chiffrée de la recherche et des citations sur un jeu de questions annoté | Hébergement public sur Internet, montée en charge multi-utilisateurs |

---

## 4. Dataset

| Élément | Réponse |
| :---- | :---- |
| Nom du fichier CSV joint ou lien | `data/manifest.csv` (inventaire du corpus) ; documents dans `data/raw/` ; jeu d'évaluation `data/eval/questions.jsonl` |
| Source (site, organisme, génération propre) | Documentations officielles (Apache Spark, Kafka, Airflow, Beam, PostgreSQL, Python, Microsoft Learn), traduction communautaire PostgreSQL, article de recherche en accès libre (arXiv 2404.06203) ; base interne et questions d'évaluation rédigées par le binôme |
| Taille approximative (lignes, colonnes, Mo) | Manifeste : 17 lignes × 14 colonnes (6,5 Ko). Documents bruts : 6,8 Mo. Après traitement : 18 documents, 1 029 segments. Évaluation : 41 questions |
| Licence ou conditions d'utilisation | Apache-2.0 (8 documents), CC-BY-4.0 (3), PostgreSQL License (3), PSF License v2 (2) ; conditions de la traduction PostgreSQL non vérifiées (signalé dans le manifeste) |
| Format des données (CSV, JSON, PDF, logs, images) | 16 pages HTML, 1 PDF, 1 document Markdown interne ; manifeste CSV ; questions JSONL |

**Description des colonnes ou champs principaux**

| Colonne / Champ | Type | Description | Exemple de valeur |
| :---- | :---- | :---- | :---- |
| `document_id` | texte | Identifiant stable du document, repris dans les citations | `POSTGRES-03` |
| `title` | texte | Titre du document | `3.4. Transactions` |
| `subject` | texte | Thème | `PostgreSQL/SQL` |
| `language` | texte | Langue du document | `en` |
| `format` | texte | Format du fichier source | `HTML` |
| `source_url` | URL | Page d'origine, utilisée pour le lien de la citation | `https://www.postgresql.org/docs/17/tutorial-transactions.html` |
| `version` | texte | Version de la documentation | `17` |
| `license` / `license_url` | texte / URL | Licence et lien vers son texte | `PostgreSQL License` |
| `local_path` | chemin | Copie locale du document | `data\raw\html\postgres\postgresql-tutorial-transactions-17.html` |
| `checked_at` | date | Date de collecte et de vérification | `2026-12-03` |

Champs du jeu d'évaluation (`questions.jsonl`) : `id`, `question`, `language`,
`expected_documents` (documents qui contiennent la réponse).

**Si les données sont générées ou simulées, décrivez la méthode :**

Le corpus n'est pas simulé : ce sont des copies de documentations publiques.
Deux éléments ont été rédigés par le binôme :

- le guide interne (`data/raw/internal/guide-interne-dataloom.md`), qui décrit
  le fonctionnement réel de l'assistant et sert d'exemple de base interne ;
- les 41 questions d'évaluation, écrites à partir du contenu réel des documents
  (20 en français, 21 en anglais, dont 19 posées dans l'autre langue que leur
  document). La présence de la réponse dans le document attendu a été vérifiée
  pour chaque thème.

---

## 5. Proposition de maquette

### 5.1 Interface et flux d'interaction

**Type d'interface** : ☒ Application web  ☒ Interface en ligne de commande  ☐ API  ☐ Chatbot (Slack, Teams, etc.)  ☐ Tableau de bord  ☐ Autre :

**Écrans ou étapes principales**

| Écran / Étape | Ce que l'utilisateur fait (entrée) | Ce que l'agent renvoie (sortie) |
| :---- | :---- | :---- |
| 1. Accueil | Saisit une question (2 000 caractères maximum) ou choisit une suggestion | Indique l'état de la recherche |
| 2. Réponse | Lit la réponse, clique sur une citation [S1] | Réponse dans la langue de la question, citations cliquables, liste des sources citées ; ou abstention si le corpus ne répond pas |
| 3. Résumé | Clique sur « Résumer » à côté d'une source | Résumé du document entier, chaque point cité ; indique s'il vient du cache |
| 4. Historique | Rouvre une question précédente depuis le menu | Réponse et sources enregistrées, sans nouvel appel au modèle |

**Lien ou fichier de la maquette** : captures de l'interface réalisée,
[`docs/images/maquette-accueil.png`](images/maquette-accueil.png) et
[`docs/images/maquette-reponse.png`](images/maquette-reponse.png).

![Question, réponse avec citations cliquables et sources citées](images/maquette-reponse-detail.png)

### 5.2 Schéma d'architecture de l'agent

```mermaid
flowchart TB
    subgraph IDX["1. Indexation, à la construction de l'image"]
        direction LR
        M["Manifeste<br/>16 HTML + 1 PDF"] --> I["Ingestion<br/>et nettoyage"]
        B["Base interne<br/>LlamaIndex"] --> I
        I --> D["Découpage LlamaIndex<br/>250 jetons"]
        D --> E["Embeddings<br/>E5-small, CPU"]
        E --> V[("Index FAISS<br/>1 029 segments")]
    end
    subgraph REQ["2. Réponse à une question"]
        direction LR
        U["Utilisateur<br/>web ou CLI"] -->|question| R["Retriever<br/>LangChain"]
        F[("Index FAISS")] -.-> R
        R -->|5 passages| G["ChatGroq<br/>gpt-oss-120b"]
        G -->|brouillon| C{"Contrôle des<br/>citations"}
        C -->|valides| A["Réponse citée"]
        C -->|citation inventée| X["Réponse rejetée"]
        A -.->|Résumer| S["Résumé MMR<br/>+ cache"]
    end
    IDX --> REQ
```

**Explication du schéma**

L'indexation se fait une fois, à la construction de l'image Docker : les pages
HTML et PDF du manifeste et les documents internes sont extraits, nettoyés
(menus et bandeaux retirés), découpés par LlamaIndex en segments de 250 jetons,
encodés par `multilingual-e5-small` et rangés dans un index FAISS.

À chaque question, le retriever LangChain encode la question et récupère les
5 passages les plus proches avec leur provenance. Le prompt présente ces
passages comme des données non fiables, numérotées [S1] à [S5]. Le modèle Groq
rédige la réponse ; le code vérifie ensuite que chaque citation désigne un
passage réellement fourni, sinon la réponse est rejetée. Seuls la question et
les passages retenus quittent la machine.

---

## 6. Technologies et outils

### 6.1 Développement

| Catégorie | Outil ou technologie choisi | Justification du choix |
| :---- | :---- | :---- |
| Langage de programmation | Python 3.13 | Écosystème de référence pour le RAG (embeddings, FAISS, LangChain, LlamaIndex) |
| Framework d'agents | LangChain (retriever, prompts, chaînes `ChatGroq`) et LlamaIndex (lecture de la base interne, `SentenceSplitter`) | Chacun là où il est le plus fort : LlamaIndex pour l'ingestion et un découpage mesuré en jetons, LangChain pour composer recherche, prompt et LLM |
| Modèle LLM (fournisseur et modèle) | Groq, `openai/gpt-oss-120b` (modifiable par `GROQ_MODEL`) | Offre gratuite compatible avec un projet étudiant, réponses rapides, bon niveau en français et en anglais |
| Base vectorielle (si RAG) | FAISS `IndexFlatIP` sur vecteurs normalisés (similarité cosinus) | Recherche exacte, locale, sans serveur ; suffisante pour environ 1 000 segments |
| Bibliothèques principales | sentence-transformers (`intfloat/multilingual-e5-small`), PyMuPDF, Beautiful Soup, python-dotenv | Embeddings multilingues sur CPU, extraction fiable du texte PDF et HTML, clé lue depuis `.env` |
| Outils de test | unittest (46 tests), modèle de chat simulé (aucun appel réel en test), script d'évaluation sur 41 questions | Tests rapides et gratuits en CI ; évaluation reproductible avec réponses en cache |
| Gestion de version (Git, plateforme) | Git, GitHub (`achraf-oubakouz/DE-RAG`) | Historique partagé du binôme, CI GitHub Actions |

### 6.2 Déploiement

| Catégorie | Outil ou technologie choisi | Justification du choix |
| :---- | :---- | :---- |
| Conteneurisation (Docker, etc.) | Docker et Docker Compose ; dépendances figées par `uv.lock` | Même environnement sur toute machine ; l'index est construit dans l'image |
| Hébergement (cloud, serveur, local) | Local (poste de l'utilisateur) | Les documents restent sur la machine ; aucun coût d'hébergement |
| CI/CD | GitHub Actions : construction depuis un clone vierge, démonstration sans clé, tests dans l'image | Prouve à chaque push que l'application s'installe et fonctionne hors de nos machines |
| Monitoring et journalisation | Journal du serveur HTTP (requêtes et erreurs) ; journaux de la CI | **À compléter** si un journal des questions, sources et temps de réponse est ajouté |
| Gestion des secrets et clés API | `GROQ_API_KEY` dans `.env`, ignoré par Git ; transmis au conteneur par Compose | La clé n'apparaît ni dans le dépôt ni dans l'image |
| Exposition de l'application (API, interface web) | Interface web sur `http://localhost:8080` (liée à 127.0.0.1) et CLI | Accès local uniquement, pas d'exposition sur le réseau |

---

## 7. Répartition des tâches et calendrier

*Répartition reconstituée à partir de l'historique Git ; à vérifier et compléter
par le binôme.*

| Étape | Responsable | Date de début | Date de fin | Livrable |
| :---- | :---- | :---- | :---- | :---- |
| Cadrage et choix des données | **À COMPLÉTER** | **À COMPLÉTER** | 2026-12-03 | Cette fiche |
| Préparation du dataset | Membre 1 | 2026-12-03 | 2026-12-03 | Corpus de 17 documents, `data/manifest.csv` |
| Développement du cœur de l'agent | Membre 1 (ingestion, découpage, FAISS, recherche, génération) ; Membre 2 (passage à Groq, LangChain et LlamaIndex, résumés) | 2026-12-04 | 2026-12-10 | Pipeline RAG sourcé |
| Intégration des outils et de la mémoire | Membre 2 (base interne, cache des résumés, historique) ; Membre 1 (vérificateur facultatif) | 2026-12-09 | 2026-12-10 | Base interne, résumés, vérification |
| Interface utilisateur | Membre 1 (première version) ; Membre 2 (refonte, historique, résumés) | 2026-12-07 | 2026-12-10 | Interface web |
| Tests et évaluation | Les deux | 2026-12-04 | 2026-12-10 | 46 tests, `docs/evaluation.md` |
| Conteneurisation et déploiement | Membre 1 | 2026-12-07 | 2026-12-07 | Dockerfile, Compose, CI |
| Documentation et présentation | **À COMPLÉTER** | **À COMPLÉTER** | **À COMPLÉTER** | README, compte rendu, diapositives |

---

## 8. Questionnaire de cadrage

### Compréhension du besoin

**Q1. Quel problème concret votre agent résout-il, et comment ce problème est-il traité aujourd'hui sans agent IA ?**

L'agent permet de trouver rapidement une réponse fiable dans un ensemble de
documentations techniques hétérogènes : pages HTML de documentations
officielles, article PDF, documents internes, en français et en anglais.
Aujourd'hui, l'utilisateur ouvre chaque documentation, utilise la recherche du
site ou de son navigateur par mots-clés, puis lit plusieurs pages pour
reconstituer la réponse. Cette méthode échoue quand la question est reformulée
(« annuler une transaction » ne contient pas le mot `ROLLBACK`) ou posée dans une
autre langue que le document. L'alternative, un chatbot généraliste, répond vite
mais sans source vérifiable et peut inventer une option ou une API.

**Q2. Qui est l'utilisateur final de votre agent, et comment interagit-il avec lui au quotidien ?**

L'utilisateur final est un étudiant ou un ingénieur des données qui travaille
avec Spark, Kafka, Airflow, PostgreSQL ou Python. Il ouvre l'interface web locale
dans son navigateur, tape sa question dans sa langue et lit une réponse courte
dont chaque affirmation renvoie à sa source. Il peut cliquer sur une citation
pour ouvrir la page d'origine, demander le résumé d'un document cité, ou
retrouver une question passée dans l'historique. Un utilisateur plus technique
peut utiliser la CLI pour intégrer l'assistant à ses scripts.

**Q3. Quelle valeur ajoutée apporte l'agent par rapport à une solution classique (script, règles fixes, recherche manuelle) ?**

Par rapport à une recherche par mots-clés, la recherche sémantique retrouve le
bon passage malgré les reformulations et entre les langues : sur notre jeu
d'évaluation, le bon document arrive en premier pour 95,1 % des questions, et
pour 89,5 % des questions posées dans l'autre langue que le document. Par
rapport à un chatbot généraliste, chaque réponse est limitée au corpus et
vérifiable : une citation vers un passage non fourni fait rejeter la réponse, et
l'agent s'abstient quand les sources ne suffisent pas. Enfin, l'agent synthétise
plusieurs passages et peut résumer un document entier, ce qu'un script à règles
fixes ne sait pas faire.

### Raisonnement et comportement de l'agent

**Q4. Quelles sont les entrées de l'agent et quelles sorties produit-il ? Donnez un exemple complet d'interaction.**

Entrée : une question en langage naturel (1 à 2 000 caractères), en français ou
en anglais ; en option le nombre de passages et un seuil de similarité (CLI).
Sortie : une réponse dans la langue de la question, des citations [S1], [S2]
cliquables et la liste des sources (titre, page pour les PDF, lien).

Exemple : l'utilisateur demande « Comment annuler une transaction PostgreSQL
avant sa validation ? ». L'agent retrouve cinq passages, dont le tutoriel
PostgreSQL 17 sur les transactions. Il répond qu'on exécute `ROLLBACK` à la
place de `COMMIT` pour abandonner toutes les modifications faites depuis
`BEGIN` [S1], et qu'un point de sauvegarde permet une annulation partielle [S2].
La source « 3.4. Transactions » s'affiche avec son lien et un bouton
« Résumer ». À la question « Quelle météo est prévue demain à Casablanca ? »,
avec le seuil de démonstration, aucun passage n'est retenu et l'agent répond
qu'il n'a trouvé aucun passage pertinent.

**Q5. Quelles décisions l'agent prend-il de façon autonome, et quels outils externes appelle-t-il pour y parvenir (recherche, base de données, exécution de code, API) ?**

L'agent décide seul quels passages retenir (les plus proches dans l'index
FAISS, avec un rang favorisé pour les identifiants techniques exacts comme
`spark.sql.shuffle.partitions`), quels passages citer et s'il doit s'abstenir.
Pour un résumé, il choisit lui-même des passages représentatifs et variés
(sélection MMR) dans la limite du budget de la requête. Il appelle deux outils :
l'index vectoriel local, et l'API Groq pour la rédaction. Il n'exécute aucun
code, n'écrit dans aucune base et n'agit sur aucun système : il lit et répond.

**Q6. Quel type de mémoire votre agent utilise-t-il (contexte de conversation, mémoire à long terme, base vectorielle) et pourquoi ?**

La mémoire à long terme est la base vectorielle FAISS : elle contient les
1 029 segments du corpus et leur provenance, et elle est construite une fois
avec l'image. Chaque question est traitée sans contexte de conversation, pour
que la réponse ne dépende que des passages retrouvés et reste vérifiable.
L'historique des questions et réponses est gardé dans le navigateur
(stockage local) pour que l'utilisateur rouvre une réponse sans nouvel appel au
modèle. Les résumés sont mis en cache sur disque, dans un volume Docker, pour la
même raison.

### Données

**Q7. Décrivez la qualité de vos données : valeurs manquantes, bruit, déséquilibre, biais potentiels. Quelles étapes de préparation sont prévues ?**

Le manifeste est complet : l'ingestion vérifie que les colonnes et valeurs
obligatoires sont présentes et refuse un chemin de fichier invalide. Le
principal bruit venait des pages HTML : menus de site, barres d'outils, fils
d'Ariane, bandeaux de version et commentaires HTML, ainsi que du code découpé
en une ligne par élément. Ils sont retirés ou recollés à l'extraction. Le corpus
est déséquilibré : la documentation Apache Beam représente à elle seule une
grande partie des segments, l'anglais domine (12 documents sur 17), et un seul
document est un PDF. La préparation comprend la normalisation Unicode et des
espaces, le découpage par paragraphes puis phrases en segments de 250 jetons, et
un contrôle qui refuse tout segment trop long pour le modèle d'embeddings.

**Q8. Quelles sont les limites de votre dataset, et comment ces limites influencent-elles les résultats attendus de l'agent ?**

Le corpus couvre 17 documents choisis : l'agent ne peut répondre qu'aux
questions dont la réponse s'y trouve, et doit s'abstenir sinon. Les documents
sont figés à une version (par exemple PostgreSQL 17, Spark 4.0.1) : une
fonctionnalité plus récente est inconnue. Les questions en anglais sur un
document français sont les plus difficiles : sur notre jeu, les deux questions
complètement manquées sont de ce type. Le jeu d'évaluation (41 questions) est
écrit par le binôme, ce qui peut favoriser des formulations proches des
documents. Les conditions de licence de la traduction PostgreSQL n'ont pas pu
être vérifiées.

### Architecture et choix techniques

**Q9. Justifiez le choix de votre framework d'agents et de votre modèle LLM. Quelles alternatives avez-vous écartées et pourquoi ?**

LlamaIndex est utilisé pour lire les documents internes de plusieurs formats et
pour son `SentenceSplitter`, qui mesure la taille des segments avec le
tokenizer du modèle d'embeddings. LangChain compose le retriever, le prompt et
le modèle de chat, et permet de remplacer le LLM sans toucher au reste. Le LLM
initial était Gemini ; il a été remplacé par `openai/gpt-oss-120b` via Groq,
dont l'offre gratuite convient au projet. Pour les embeddings, nous avons
comparé six configurations : MiniLM multilingue a été écarté car il ne lit que
128 jetons (seuls 48 % de chaque segment étaient pris en compte) ;
`multilingual-e5-base` a été écarté car il classe moins souvent le bon document
en premier (92,7 % contre 95,1 %) pour un encodage 5,5 fois plus lent.
`multilingual-e5-small` a été retenu.

**Q10. Comment votre architecture gère-t-elle les erreurs (outil indisponible, réponse du LLM incohérente, données manquantes) ?**

Si la clé Groq est absente, le serveur répond par un message explicite
(HTTP 503) et la démonstration passe en mode recherche locale. Si l'API Groq
échoue, le client réessaie deux fois puis l'interface affiche un message
d'indisponibilité (HTTP 502) sans exposer de détail technique. Une réponse vide,
ou qui cite un passage non fourni, est rejetée ; les variantes de marqueurs
produites par le modèle (`【S1】`, `[**S1**]`) sont normalisées. Si aucun passage
n'est retrouvé, l'agent s'abstient sans appeler le modèle. Les entrées
invalides (question vide ou trop longue, JSON incorrect, identifiant de document
invalide) sont refusées avec un message clair. À l'indexation, un document vide,
un identifiant en double ou un segment trop long arrête la construction.

### Déploiement

**Q11. Décrivez l'environnement de déploiement cible. Comment un utilisateur accède-t-il à l'agent une fois déployé ?**

L'agent tourne en local dans Docker. Depuis un clone vierge,
`docker compose run --build --rm assistant` construit l'image (dépendances
figées, téléchargement du modèle, construction de l'index) et lance une
démonstration. L'utilisateur ajoute sa clé dans `.env`, lance
`docker compose up --build -d ui` puis ouvre `http://localhost:8080`. L'interface
n'écoute que sur la machine locale. La CI GitHub Actions refait la construction
depuis un clone vierge à chaque push.

**Q12. Quels sont les coûts d'exploitation attendus (appels au LLM, hébergement, stockage) et comment comptez-vous les maîtriser ? Que se passe-t-il si le nombre d'utilisateurs augmente ?**

L'hébergement et le stockage sont gratuits (exécution locale, quelques Mo
d'index). Le seul coût est l'appel au LLM : une requête par question et une par
résumé, dans l'offre gratuite de Groq, limitée en requêtes et en jetons par
minute et par jour. Pour rester sous ces limites : cinq passages de 250 jetons
au plus par question, résumés limités à environ 12 000 caractères de passages et
mis en cache, historique rouvert sans appel, tests automatisés sans aucun appel
réel, réponses d'évaluation en cache. Avec beaucoup d'utilisateurs, la limite
de l'offre gratuite serait atteinte : il faudrait une offre payante, un cache des
réponses et un serveur hébergé ; le serveur actuel traite les questions une par
une.

### Évaluation

**Q13. Quelles métriques utiliserez-vous pour évaluer votre agent (exactitude, pertinence des réponses, temps de réponse, taux de résolution) et quel est votre critère de réussite ?**

Recherche : hit@1, hit@5 et MRR@10 au niveau du document sur 41 questions,
séparés selon que la question est dans la langue du document ou non. Citations :
part des réponses qui citent, part des citations vers un document attendu, et
part des citations jugées pertinentes par un cross-encoder multilingue.
Réponses : part des réponses entièrement correctes après relecture. Critères de
réussite : **À VALIDER PAR LE BINÔME**, par exemple hit@5 ≥ 90 % (mesuré :
95,1 %), 100 % des réponses citées (mesuré : 12/12), au moins 80 % des citations
jugées pertinentes (mesuré : 81 %) et aucune citation inventée affichée.

**Q14. Quels tests prévoyez-vous (tests unitaires, scénarios de bout en bout, jeu de questions de référence) et comment seront-ils automatisés ?**

46 tests unitaires couvrent l'extraction, le découpage, l'indexation, la
recherche, la génération (avec un modèle de chat simulé), les résumés, la
vérification et l'évaluation ; aucun n'appelle Groq. Le scénario de bout en
bout est la démonstration Docker : question PostgreSQL avec passage attendu,
puis question hors corpus qui ne doit renvoyer aucun passage. La CI exécute à
chaque push la construction depuis un clone vierge, cette démonstration et les
tests dans l'image. Le jeu de référence de 41 questions est évalué par la
commande `python -m de_rag_assistant.evaluation`, localement pour la recherche
et avec des réponses mises en cache pour les citations.

### Risques

**Q15. Identifiez les principaux risques de votre projet (hallucinations, sécurité, fuite de données, éthique, dépendance aux API externes) et décrivez les mesures prévues pour chacun.**

Hallucinations : le modèle ne reçoit que les passages retrouvés, doit citer
chaque affirmation, et toute citation vers un passage non fourni fait rejeter la
réponse ; il doit s'abstenir si les sources ne suffisent pas ; un vérificateur
facultatif contrôle chaque affirmation par un extrait exact. Injection de
consignes : le contenu des documents est présenté au modèle comme des données
non fiables à ne jamais suivre. Fuite de données : seuls la question et les
passages retenus sont envoyés à Groq, ce que l'interface signale ; la clé reste
dans `.env`, ignoré par Git. Dépendance à l'API : sans clé ou en cas de panne, la
recherche locale fonctionne et l'interface l'indique ; le modèle se change par
`GROQ_MODEL`. Droits d'auteur : chaque document a sa source et sa licence dans
le manifeste, et la seule licence non vérifiée est signalée.

---

## 9. Liste de vérification avant de remettre

- [ ] Le fichier est nommé selon la convention `NomBinome_ProjetXX.md` (remplacer `XX` par le numéro du projet)
- [ ] Les informations des deux membres et le groupe sont renseignés
- [ ] Le numéro et l'intitulé du projet correspondent exactement à la liste officielle
- [x] Le descriptif fait entre 150 et 300 mots et précise le périmètre
- [x] Le dataset est joint (CSV) ou le lien est fonctionnel, avec description des colonnes
- [x] La maquette est incluse (lien ou image) ainsi que le schéma d'architecture
- [x] Les deux tableaux de technologies (développement et déploiement) sont remplis avec justifications
- [ ] La répartition des tâches et le calendrier sont complétés
- [x] Les 15 questions ont reçu une réponse détaillée
- [ ] Le document a été relu par les deux membres du binôme
