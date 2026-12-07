# Vérification du déploiement — 7 décembre 2026

Un instantané Git temporaire de la copie de travail a été cloné dans un nouveau
répertoire sur la machine de démonstration Windows. Le clone contenait les
sources et le corpus brut. Docker Desktop (moteur Linux 29.8.0, Compose 5.5.1)
a construit le modèle d'exécution et l'index sans monter le répertoire hôte.

Instantané testé : `792c702fa0b88709a79d6c295b16e3baedcd2ae2`.
Identifiant de l'image locale : `sha256:93806d29190c93f59ac1e22575126e9ae91b733618c8e229c1842a1019922533`.

| Exécution | Résultat observé |
|---|---|
| `docker compose run --build --rm assistant` depuis le clone sans clé | 17 documents, 777 segments, 777 vecteurs de dimension 384. Passage PostgreSQL contenant ROLLBACK retrouvé. Aucun passage météo au seuil de démonstration. Code de sortie 0. |
| `docker compose run --rm assistant python -m unittest discover -s tests` | 19 tests réussis dans l'image. |
| Même image, configuration Gemini fournie à Compose à l'exécution | À « Comment annuler une transaction PostgreSQL avant sa validation ? », Gemini a répondu en français avec ROLLBACK et la citation [S1] vers le tutoriel PostgreSQL 17 sur les transactions. |
| « Quelle météo est prévue demain à Casablanca ? », seuil 0,99 | L'assistant a signalé l'absence de passage pertinent, sans citation. Ce seuil sert à reproduire le cas dégradé. |

Cette vérification porte sur un clone local propre exécuté dans Docker. La CI
produira une preuve indépendante sur un runner GitHub lors du prochain push.
