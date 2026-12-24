# Évaluation : découpage, embeddings et pertinence des citations

Ce document justifie les choix clés du pipeline RAG avec des mesures
reproductibles : la qualité du découpage, le choix du modèle d'embeddings, la
pertinence des citations et la détection des questions hors corpus
(apprentissage supervisé). Toutes les commandes sont dans le README ; les
résultats bruts sont dans `data/eval/results/`.

## Jeu d'évaluation

`data/eval/questions.jsonl` contient **41 questions** rédigées à partir du
contenu réel du corpus, chacune associée au(x) document(s) qui contiennent la
réponse :

- les 18 documents sont couverts (17 publics et 1 document interne) ;
- 20 questions en français, 21 en anglais ;
- **19 questions sont posées dans l'autre langue que leur document** (par
  exemple une question en français sur la documentation anglaise de Kafka),
  pour mesurer la recherche interlingue.

Les métriques de recherche sont calculées au niveau du document : le passage
retrouvé provient-il d'un document attendu ?

- **hit@k** : part des questions dont un passage du bon document figure dans
  les k premiers résultats ;
- **MRR@10** : moyenne de 1/rang du premier passage pertinent (1 si toujours
  premier).

## 1. Qualité du découpage

### Problèmes constatés dans la version initiale

1. **Texte HTML fragmenté.** L'extraction plaçait chaque élément HTML sur sa
   propre ligne : `list.append(x)` devenait cinq lignes (`list.` / `append` /
   `(` / `x` / `)`). Les phrases contenant du code ou des liens étaient coupées.
2. **Menus et bandeaux indexés.** Le premier segment de plusieurs documents
   ne contenait que la navigation du site (« Accueil Actualités Documentation
   Forums… » sur la traduction PostgreSQL, « Table des matières Quitter le mode
   éditeur Demander à Learn… » sur Microsoft Learn, bandeau de version de Kafka).
3. **Segments plus longs que le modèle d'embeddings** (voir partie 2).

### Corrections

- Le texte HTML est reconstruit bloc par bloc : un paragraphe, un titre, un
  élément de liste ou une ligne de tableau devient une ligne ; le texte en ligne
  (code, liens, emphase) reste dans sa phrase. Les blocs `<pre>` gardent leur
  mise en forme. Les commentaires HTML sont supprimés.
- Les menus, barres d'outils, fils d'Ariane, bandeaux et boutons des sites
  sources sont retirés par des sélecteurs ciblés ; pour PostgreSQL, seul le
  chapitre (`div.sect1`) est conservé.
- Le découpage utilise le `SentenceSplitter` de **LlamaIndex** : il privilégie
  les frontières de paragraphe, puis de phrase, et mesure la taille **en jetons
  du modèle d'embeddings** et non plus en caractères. Le découpeur de phrases
  par défaut (NLTK) est remplacé par une expression régulière français/anglais
  qui conserve les espaces : le résultat est identique sur toutes les machines
  et ne dépend d'aucun fichier de données.
- L'indexation **refuse de construire l'index** si un segment dépasse la
  limite du modèle : aucune troncature silencieuse n'est possible.

### Taille des segments

| Taille (jetons E5) | Segments | hit@1 | hit@5 | MRR@10 | Interlingue hit@1 |
|---|---|---|---|---|---|
| 120, chevauchement 20 | 2 199 | 92,7 % | 92,7 % | 0,931 | 84,2 % |
| **250, chevauchement 40** | **1 029** | **95,1 %** | **95,1 %** | **0,951** | **89,5 %** |
| 480, chevauchement 70 | 506 | 90,2 % | 95,1 % | 0,930 | 78,9 % |

Des segments trop courts perdent le contexte (une définition est séparée de
son explication) ; des segments trop longs diluent le sujet principal dans un
seul vecteur. **250 jetons avec 40 jetons de chevauchement** donnent les
meilleurs résultats et restent largement sous la limite de 512 jetons
(segment le plus long : 254 jetons).

## 2. Choix de l'embedding

### Problème de la version initiale

Le modèle initial, `paraphrase-multilingual-MiniLM-L12-v2`, **ne lit que les
128 premiers jetons** d'un texte. Les segments de 1 200 caractères en
comptaient 283 en médiane : **723 segments sur 744 dépassaient la limite et, en
moyenne, seuls 48 % de chaque segment étaient pris en compte** dans son
vecteur. La fin d'un segment ne pouvait jamais être retrouvée, même si le LLM la
recevait ensuite.

### Comparaison

| Configuration | Segments | Part encodée | hit@1 | hit@5 | MRR@10 | Interlingue hit@1 | Même langue hit@1 |
|---|---|---|---|---|---|---|---|
| Référence : MiniLM, 1 200 caractères | 744 | 48 % | 87,8 % | **100 %** | 0,929 | 78,9 % | 95,5 % |
| MiniLM, 120 jetons | 2 199 | 100 % | 90,2 % | 95,1 % | 0,926 | **89,5 %** | 90,9 % |
| **E5-small, 250 jetons** | 1 029 | 100 % | **95,1 %** | 95,1 % | **0,951** | **89,5 %** | **100 %** |
| E5-base, 250 jetons | 1 029 | 100 % | 92,7 % | 97,6 % | 0,944 | **89,5 %** | 95,5 % |

**Choix : `intfloat/multilingual-e5-small`**, pour quatre raisons :

1. **Meilleur classement** : le bon document arrive en premier pour 95,1 % des
   questions (contre 87,8 % pour la référence) et 100 % des questions posées
   dans la langue du document.
2. **Fenêtre de 512 jetons** : des segments assez longs pour garder leur
   contexte, sans troncature.
3. **Même coût que MiniLM** : 118 M de paramètres, 384 dimensions, exécution sur
   CPU dans le conteneur ; l'index et l'image restent légers.
4. **Multilingue** : entraîné sur des paires question/passage en ~100 langues,
   avec les préfixes `query:` / `passage:` que le code ajoute automatiquement.

**E5-base** (278 M de paramètres, 768 dimensions) ne fait pas mieux : il
classe moins souvent le bon document en premier (92,7 % contre 95,1 %) et
n'améliore que le hit@5 (il retrouve Q20 au 5ᵉ rang). En contrepartie,
l'encodage du corpus prend **745 s contre 136 s** (5,5 fois plus lent), et le
modèle n'a pu être évalué sur la machine de démonstration (8 Go de RAM) qu'en
le chargeant seul, après un premier échec par manque de mémoire. Le gain ne
justifie pas ce coût dans le conteneur.

### Limite observée

La référence ne manque jamais le bon document dans ses 5 premiers résultats,
alors qu'E5-small manque complètement deux questions, toutes deux **posées en
anglais sur un document français** :

- Q20, « How do I remove duplicate rows from a query result in PostgreSQL? »
  (la réponse, `DISTINCT`, est dans le tutoriel PostgreSQL traduit) ;
- Q41, sur le résumé des longs documents (guide interne en français).

Dans les deux cas, des mots anglais très présents dans un autre document
(« PostgreSQL », « cost », « query ») attirent la recherche vers la
documentation anglaise d'EXPLAIN. Pistes d'amélioration : une recherche hybride
(dense + lexicale), un reranker multilingue sur les 20 premiers candidats, ou
la traduction de la question avant la recherche.

## 3. Pertinence des citations

### Méthode

`python -m de_rag_assistant.evaluation citations` pose 12 questions réparties
sur tous les thèmes au pipeline complet (recherche E5 + chaîne LangChain +
`openai/gpt-oss-120b` via Groq). Les réponses sont mises en cache
(`data/eval/answers_cache.json`) : relancer l'évaluation ne coûte aucune
requête.

Chaque phrase citée est associée à ses étiquettes [S1], [S2]… puis notée par un
**cross-encoder multilingue local** (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`)
qui estime si le passage cité répond à la phrase (score entre 0 et 1).

| Mesure | Résultat |
|---|---|
| Réponses qui citent leurs sources | **100 %** (12/12) |
| Citations analysées | 36 |
| Citations vers un document attendu | **97 %** |
| Citations jugées pertinentes (score ≥ 0,5) | **81 %** |
| Score moyen de pertinence | 0,76 |
| Citations du passage le plus pertinent parmi les 5 fournis | 69 % |

En plus de cette mesure, l'application **rejette toute réponse qui cite un
passage non fourni** : une citation inventée n'atteint jamais l'utilisateur.

### Défaut découvert grâce à l'évaluation

La première exécution ne trouvait des citations que dans **50 % des
réponses**. L'analyse a montré que `gpt-oss-120b` écrit souvent ses citations
avec des crochets pleine chasse (`【S2】`, `【S1†L3-L5】`). L'application ne les
reconnaissait pas : **dans l'interface, ces réponses perdaient leurs liens vers
les sources**. Les marqueurs sont désormais normalisés en `[S2]` et le prompt
demande explicitement des crochets ASCII. Les réponses en cache ont été
re-notées avec la correction, sans nouvelle requête.

### Analyse des citations faibles

Sept citations ont un score inférieur à 0,5 ou pointent vers un autre document
que celui attendu. Leur relecture manuelle :

| Question | Constat | Cause |
|---|---|---|
| Q21 (left outer join) | Le passage contient mot pour mot la définition citée | Faux négatif du juge : le passage est surtout un tableau de données |
| Q28 (×3, listes en compréhension) | Phrases générales (« concise et lisible ») qui citent des passages ne contenant que des exemples de code | **Faiblesse réelle du modèle** : citations trop larges |
| Q31 (paramètres positionnels) | Score 0,47, à la limite | Paraphrase en anglais d'un passage en français |
| Q35 (fenêtrage Beam) | La « phrase » citée est un fragment de code | Limite de l'analyse automatique des phrases |
| Q14 (Airflow) | Cite le tutoriel TaskFlow (AIRFLOW-02) au lieu du tutoriel attendu | Citation plausible : l'information y figure aussi |

Le juge automatique sous-estime la pertinence pour les paraphrases, les
passages bilingues et les passages surtout composés de code : les 81 % sont une
**borne basse**. La faiblesse réelle relevée (citations trop générales sur Q28)
pourrait être réduite en demandant au modèle de ne citer que le passage qui
contient l'affirmation.

## Vérification des réponses et choix du mode par défaut

Le vérificateur facultatif effectue une seconde lecture du brouillon et des
passages déjà retrouvés. Pour conserver une affirmation, il demande au modèle
un extrait justificatif et contrôle que cet extrait figure dans le passage
indiqué. Un extrait authentique peut toutefois être mal interprété.

Chaque comparaison porte sur **le même brouillon et les mêmes passages**.
Le critère est la proportion de réponses entièrement correctes : la réponse
doit traiter toute la question dans sa langue, avec des affirmations exactes
et étayées. Une abstention est correcte si les sources ne permettent pas de
répondre. Une réponse partiellement correcte reste hors du numérateur.

| Expérience | Sans vérification | Avec vérification | Changements de note |
|---|---:|---:|---|
| Pilote sur 12 brouillons déjà examinés | 6/12 (50 %) | 8/12 (66,7 %) | 2 améliorations, aucune régression |
| 12 questions inédites, critères fixés avant génération | 11/12 (91,7 %) | 8/12 (66,7 %) | Aucune amélioration, 3 régressions |

Dans le pilote, la vérification a supprimé une généralisation sur les répliques
Kafka (Q11) et un exemple incompatible avec la version d’Airflow (Q14).
Ces questions avaient déjà guidé le développement. [Résultats du pilote](../data/eval/results/verifier_pilot.json)

Le second essai comprenait six questions en français et six en anglais, dont
deux sans réponse dans le corpus. Les réponses ont été examinées par paires
présentées dans un ordre aléatoire. Sur F02, la vérification a conservé l’effet
de `break` mais retiré l’explication du cas normal prévue dans le corrigé.
Sur F05, elle a basculé en anglais. Sur F10, elle a conservé la règle de
jointure mais omis le résultat demandé : deux lignes. Même en acceptant F02,
le score avec vérification serait de 9/12. Les deux abstentions étaient
correctes dès le premier passage. [Questions et critères](../data/eval/verifier_fresh_questions.json) · [Résultats détaillés](../data/eval/results/verifier_fresh.json)

**Décision : conserver la vérification désactivée par défaut.** Sur les questions
inédites, elle a retiré des informations utiles et ajouté dix appels au modèle,
avec une latence médiane supplémentaire de 2,3 secondes par réponse vérifiée.
Ces deux petits échantillons ne suffisent pas à estimer le taux de réussite
général. L’option `--verify` reste disponible dans la CLI pour les essais.

## 4. Détection des questions hors corpus (apprentissage supervisé)

### Problème

La recherche renvoie toujours les cinq passages « les plus proches », même pour
une question sans rapport avec le corpus. Dans l'interface, aucun seuil n'était
appliqué : chaque question partait vers Groq, qui seul décidait de s'abstenir.
Cela coûtait une requête et dépendait du bon jugement du LLM.

Un simple seuil sur le score ne suffit pas, car les scores cosinus d'E5 sont
très resserrés :

| Question | Nature | Meilleur score |
|---|---|---:|
| « Qu'est-ce qu'un DAG dans Airflow ? » | dans le corpus | 0,910 |
| « Comment annuler une transaction PostgreSQL ? » | dans le corpus | 0,873 |
| « Comment configurer un entrepôt Snowflake ? » | piège : data, absent du corpus | 0,851 |
| « Donne-moi une recette de couscous » | hors sujet | 0,834 |

### Données

137 questions étiquetées ([`scope_questions.jsonl`](../data/eval/scope_questions.jsonl)
et les 41 questions d'évaluation) :

| Catégorie | Nombre | Exemple |
|---|---:|---|
| Dans le corpus | 77 | « How do I use the REPARTITION hint in Spark SQL? » |
| Hors sujet | 20 | « Quelle est la capitale de l'Australie ? » |
| Piège : outil de data absent du corpus | 30 | « How do I create an index on a MongoDB collection? » |
| Non couvert : vocabulaire du corpus, réponse absente | 10 | « Combien coûte un abonnement à Azure Data Factory ? » |

Les outils des questions pièges ont été choisis après vérification dans le
texte du corpus : Flink (80 occurrences), Docker (31) ou Kubernetes (14)
ont été écartés, car le corpus en parle.

### Signaux (12 variables)

Calculés à partir des cinq passages retrouvés et du vocabulaire du corpus,
sans aucun appel au LLM :

- **Scores** : meilleur score, score moyen, écart entre le 1er et le 2e
  passage, écart entre le 1er et le 5e.
- **Dispersion** : part des passages issus du même document que le premier,
  nombre de documents distincts.
- **Vocabulaire** : part et nombre de mots de la question absents du corpus ;
  **noms propres ou techniques absents** (Jenkins, MongoDB) ; recouvrement
  lexical avec le 1er passage et avec les cinq.
- **Langue** : la question et le meilleur passage sont-ils dans la même langue ?

La distinction entre noms propres et mots ordinaires a été ajoutée après
l'analyse des erreurs. Les vraies questions refusées à tort étaient surtout
interlingues : « jointure » est absent d'un document anglais sans que la
question sorte du corpus. Cet ajout a fait passer l'exactitude équilibrée de la
régression logistique de 89,8 % à 95,7 %.

### Comparaison

Validation croisée stratifiée à 5 plis, répétée 10 fois : chaque question est
prédite par un modèle qui ne l'a pas vue. Les deux références sont ajustées
dans les mêmes plis.

| Approche | Exactitude équilibrée | Précision hors corpus | Rappel hors corpus | Vraies questions refusées | AUC |
|---|---:|---:|---:|---:|---:|
| Seuil sur le meilleur score | 85,7 % | 79,8 % | 88,8 % | 17,5 % | 0,857 |
| Règle manuelle (nom inconnu ou score faible) | 90,4 % | 81,4 % | 98,3 % | 17,5 % | 0,904 |
| **Régression logistique** | **95,7 %** | **94,4 %** | **95,8 %** | **4,4 %** | **0,984** |
| SVM (noyau RBF) | 91,9 % | 91,4 % | 90,3 % | 6,6 % | 0,972 |
| Forêt aléatoire | 91,2 % | 89,0 % | 91,2 % | 8,8 % | 0,959 |
| Gradient boosting | 92,2 % | 89,7 % | 92,7 % | 8,3 % | 0,958 |

Les variables les plus influentes de la régression logistique (coefficients sur
variables standardisées) sont les noms inconnus du corpus (+2,25 vers « hors
corpus »), puis le score moyen (−1,47) et le meilleur score (−1,31).

### Choix pour la production

- **Modèle** : la régression logistique, la meilleure sur toutes les mesures
  et la plus simple à expliquer, avec un poids lisible par variable.
- **Seuil de décision : 0,6 au lieu de 0,5.** Refuser à tort une vraie question
  coûte plus cher qu'une requête Groq dépensée pour rien. À ce seuil, la
  validation croisée donne 3,9 % de vraies questions refusées, et 95 % des
  questions hors sujet, 97 % des pièges et 80 % des questions non couvertes
  bloquées.
- **Test sur 10 questions nouvelles**, absentes des deux jeux : 10 bonnes
  décisions. Les 5 questions du corpus passent (probabilité 0,00 à 0,17). Les
  5 autres sont bloquées : météo à Paris, gâteau au chocolat (0,63, le cas le
  plus serré), Kubeflow, Delta Live Tables sur Databricks, GraphQL.

Le modèle est entraîné à la construction de l'image Docker
(`python -m de_rag_assistant.scope train`) et enregistré à côté de l'index.
Une question jugée hors corpus reçoit une réponse immédiate, sans requête au
LLM, et l'interface l'indique (« HORS CORPUS · SANS APPEL AU LLM »).

### Limites

- **Petit jeu de données** : 137 questions écrites par nous ; la validation
  croisée limite le surapprentissage, mais pas le biais de nos formulations.
- **Seuil choisi sur les mêmes données** que la validation croisée : les taux
  au seuil 0,6 sont légèrement optimistes.
- **Questions interlingues** : les trois vraies questions encore refusées sont
  posées dans une autre langue que leur document (« Qu'est-ce qu'une jointure
  externe gauche ? »), la même faiblesse que la recherche.
- **Questions non couvertes** (le vocabulaire du corpus, sans la réponse) : la
  catégorie la plus difficile, 80 % bloquées. Celles qui passent atteignent le
  LLM, qui peut encore s'abstenir.

[Résultats détaillés](../data/eval/results/scope.json)

## Reproduire

```powershell
uv run python -m de_rag_assistant.evaluation retrieval            # local, sans LLM
uv run python -m de_rag_assistant.evaluation retrieval --only 3   # une seule configuration
uv run python -m de_rag_assistant.evaluation citations --max-questions 12
uv run python -m de_rag_assistant.scope evaluate                  # détecteur hors corpus, local
uv run python -m de_rag_assistant.scope train                     # entraîne le modèle retenu
```

Machine de mesure : Windows 11, 8 Go de RAM, CPU, sans GPU.
