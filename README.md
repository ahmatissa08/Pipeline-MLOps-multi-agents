# Pipeline MLOps multi-agents

Projet Cloud Computing : automatiser le traitement d’un CSV tabulaire, de la préparation des données à la mise en service d’un modèle approuvé. Le projet prend en charge la classification binaire, la classification multiclasse et la régression.

**Flux :** CSV → Agent Data → Agent Training → Agent QA et contrôle qualité → décision humaine → Agent Release → Kubernetes et vérification de `/predict`.

- **Silo (MinIO)** conserve les données, l’état des exécutions, les décisions et les modèles versionnés.
- **MLflow** suit les entraînements et leurs métriques.
- **Studio** permet de déposer un CSV, de confirmer la colonne cible, de suivre les agents et d’approuver ou de refuser le modèle. Un refus ou un contrôle qualité défavorable empêche la publication.

## Démarrer Studio en local

Prérequis : Git et Docker avec Compose. Les commandes sont à lancer à la racine du dépôt, sur un clone neuf de `main`.

```powershell
docker compose up -d --wait minio mlflow
docker compose exec minio mcli alias set local http://127.0.0.1:9000 minioadmin minioadmin
docker compose exec minio mcli mb --ignore-existing local/raw-data local/clean-data local/model-registry local/pipeline-runs local/mlflow
docker compose --profile tools build agents
docker compose run --rm --no-deps --pull never -p 127.0.0.1:8503:8503 agents python -m ui.dashboard --host 0.0.0.0
```

Si les services du projet sont déjà actifs, ne pas démarrer un deuxième Silo/MLflow sur les mêmes ports. Si l’image `agents` a déjà été construite pour ce dossier, la commande Studio la réutilise : il n’est pas nécessaire de la reconstruire. Les identifiants de démonstration ci-dessus sont prévus pour un usage local uniquement.

| Service | Adresse locale |
| --- | --- |
| MLOps Studio | <http://127.0.0.1:8503/> |
| Historique des exécutions | <http://127.0.0.1:8503/?page=historique> |
| MLflow | <http://127.0.0.1:5000/> |
| Console Silo | <http://127.0.0.1:9001/> |

Dans Studio, déposer un **CSV de 10 Mio maximum**, vérifier l’aperçu et **confirmer la colonne à prédire**. L’identifiant de l’exécution permet de la rouvrir depuis l’historique. Si le contrôle qualité passe, renseigner son nom et choisir **Approuver** ou **Refuser**. L’approbation enregistre la version dans le registre ; **elle ne déploie pas à elle seule**. Studio n’a pas d’authentification intégrée et doit rester accessible seulement en local. Voir le [guide de l’interface](docs/INTERFACE.md).

## Livraison et approbation sur GitHub

- **CI sur `main` :** [`pipeline.yml`](.github/workflows/pipeline.yml) entraîne les agents sur Wine, vérifie l’arrêt à `WAITING_APPROVAL` et lance les tests. Ce workflow ne déploie pas.
- **Démo CD avec validation humaine :** sur `test/integration-equipe`, [`wine-approval.yml`](.github/workflows/wine-approval.yml) conserve le candidat Wine et attend un clic **Review deployments → mlops-integration → Approve and deploy**. Le job vérifie l’identité du candidat, le déploie sur un cluster Kubernetes temporaire et contrôle `/predict`. Aucun JSON d’approbation à envoyer. Ce scénario est réservé au **dataset public Wine**, pas au CSV du professeur.
- **Déploiement local :** [`scripts/deploy_release.py`](scripts/deploy_release.py) vérifie la décision enregistrée, puis remplit le [gabarit Kubernetes](k8s/deployment.yaml) avec le modèle approuvé et son image. L’image doit être accessible au cluster. Voir le [guide de livraison](docs/LIVRAISON.md).
- **Bouton de déploiement Studio :** le raccordement à GitHub nécessite une configuration volontaire de l’équipe et un environnement de livraison dédié. Il n’est pas activé par défaut sur un clone. Voir le [guide de configuration](docs/STUDIO_DEPLOYMENT.md).

L’intégration LLM dans l’Agent Training est optionnelle. Sans fournisseur configuré et implémenté, le pipeline utilise ses règles habituelles. Le LLM ne décide ni de l’approbation ni du déploiement et ne produit pas le manifeste utilisé par ces démos.

## Résultats vérifiés

| Vérification | Résultat |
| --- | --- |
| CI sur `main` après fusion | [135 tests réussis, 2 ignorés](https://github.com/ahmatissa08/Pipeline-MLOps-multi-agents/actions/runs/48880832552). Wine passe le contrôle qualité et attend une décision. |
| CD Wine avec approbation GitHub | [Exécution complète](https://github.com/ahmatissa08/Pipeline-MLOps-multi-agents/actions/runs/48877935429) : F1 macro **0,9710**, puis `/predict` renvoie la **classe 0** avec l’identifiant et l’empreinte du candidat approuvé. [Preuve de prédiction](https://github.com/ahmatissa08/Pipeline-MLOps-multi-agents/actions/runs/48877935429/artifacts/16570113052). |
| Adult sur Minikube | F1 macro **0,8100** contre **0,4320** pour le classifieur trivial sur le run de référence. `/predict` renvoie `<=50K`. Le retour arrière local **v1 → v2 → v1** a été vérifié dans un environnement de test. [Détails de la livraison](docs/LIVRAISON.md). |

Ces résultats ne garantissent ni un succès sur un CSV inédit ni un déploiement sans interruption. Ils distinguent l’exécution de la CI, la décision humaine et la vérification d’un modèle réellement servi.

## Équipe

| Membre | Périmètre |
| --- | --- |
| Ahmat | Orchestration, Agent QA, contrôle qualité, approbation et baseline. |
| Hereta | Agents Data et Training, préparation des données et intégration LLM. |
| Clément | Agent Release, API de prédiction, Kubernetes, CI/CD et interface Studio. |

Voir le [contrat d’interfaces](docs/CONTRACT.md), les [résultats Data et Training](docs/RESULTS_DATA_TRAINING.md) et la [PR d’intégration](https://github.com/ahmatissa08/Pipeline-MLOps-multi-agents/pull/1).
