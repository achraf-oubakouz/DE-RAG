# Guide interne de l'assistant DataLoom

Ce guide décrit le fonctionnement de l'assistant de recherche DataLoom pour l'équipe qui le maintient. Il fait partie de la base documentaire interne : tout fichier Markdown, texte, Word ou PDF déposé dans le dossier `data/raw/internal/` est indexé avec le corpus public lors de la reconstruction de l'index.

## Ajouter un document à la base interne

Déposez le fichier dans `data/raw/internal/`, puis reconstruisez l'image Docker ou relancez les trois étapes d'indexation : ingestion, découpage et indexation. Aucun manifeste n'est nécessaire pour un document interne. L'identifiant du document est construit à partir du nom du fichier, préfixé par INTERNE. Le titre est la première ligne du document et la langue est détectée automatiquement entre le français et l'anglais.

Les documents publics, eux, sont déclarés dans le manifeste `data/manifest.csv` avec leur URL d'origine, leur licence et leur date de collecte.

## Chaîne de traitement

L'extraction lit les pages HTML avec Beautiful Soup et les PDF avec PyMuPDF. Les menus, bandeaux, fils d'Ariane et commentaires HTML sont retirés. Les documents internes sont chargés avec le lecteur SimpleDirectoryReader de LlamaIndex.

Le découpage utilise le SentenceSplitter de LlamaIndex. La taille des segments est mesurée en jetons du modèle d'embeddings : 250 jetons par segment avec un chevauchement de 40 jetons. Les frontières de paragraphe puis de phrase sont privilégiées. Un segment ne dépasse jamais la limite du modèle d'embeddings : l'indexation refuse de construire un index si un segment serait tronqué.

Les embeddings sont calculés avec le modèle multilingue intfloat/multilingual-e5-small, sur CPU. Les vecteurs normalisés sont stockés dans un index FAISS et comparés par similarité cosinus.

La génération est une chaîne LangChain : un retriever interroge l'index FAISS, un gabarit de prompt assemble la question et les passages, puis le modèle de chat Groq rédige la réponse. Chaque citation [S1], [S2] doit désigner un passage réellement fourni, sinon la réponse est rejetée.

## Résumés de documents

Le bouton Résumer d'une source produit un résumé du document entier. Pour un long document, des passages représentatifs et variés sont choisis par sélection MMR dans la limite d'environ 12 000 caractères. Un résumé coûte une seule requête au modèle et il est ensuite gardé en cache : le redemander est gratuit.

## Évaluation

Le jeu d'évaluation `data/eval/questions.jsonl` contient 39 questions en français et en anglais, chacune associée au document qui contient la réponse. La commande `python -m de_rag_assistant.evaluation retrieval` compare les configurations de découpage et d'embeddings sans appeler le modèle de langage. La commande `python -m de_rag_assistant.evaluation citations` vérifie avec un cross-encoder local que chaque passage cité soutient la phrase qui le cite. Les réponses générées pour l'évaluation sont mises en cache.

## Quota de l'offre gratuite Groq

L'offre gratuite limite le nombre de requêtes et de jetons par minute et par jour. Rouvrir une réponse depuis l'historique de l'interface ne consomme aucune requête. Les tests automatisés n'appellent jamais Groq.
