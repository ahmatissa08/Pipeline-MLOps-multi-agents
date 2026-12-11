# Livraison du modèle approuvé

La reprise du pipeline met le modèle dans Silo. Ce n'est pas encore un déploiement.
Le script `scripts.deploy_release` relit l'état **et** la décision humaine dans
Silo, puis empaquette le modèle approuvé. Il ne réentraîne rien. Assurez-vous
que Silo et MLflow tournent avant d'utiliser ces commandes.

## Vérifier Adult v1 dans le projet actuel

```powershell
docker compose run --rm --no-deps --pull never agents python -m scripts.deploy_release 20261210-163916-e992 --sample k8s/adult-smoke.json
```

Cette commande n'applique rien et ne crée aucune image. Elle vérifie le modèle et
affiche le run, la version d'image, le Service et le SHA-256 du binaire.

## Déployer dans le cluster local

Utiliser un terminal sur l'hôte, avec une venv Python de ce projet contenant les
dépendances des agents/orchestrateur, et `docker` / `kubectl` accessibles. Préparer
une fois un namespace de test puis l'indiquer explicitement :

```powershell
kubectl --context docker-desktop get nodes
kubectl --context docker-desktop create namespace mlops
python -m scripts.deploy_release 20261210-163916-e992 --context docker-desktop --namespace mlops --sample k8s/adult-smoke.json --apply
```

Par défaut, le stockage visé depuis Windows est Silo sur `localhost:9000`
(variables `S3_ENDPOINT_URL`, `S3_ACCESS_KEY`, `S3_SECRET_KEY` si la configuration
locale diffère). N'exportez pas ces valeurs dans le chat. Si le namespace
`mlops` existe déjà et sert à autre chose, choisissez un nom dédié.
Le mode local ne pousse pas l'image et utilise `imagePullPolicy: Never` :
si le nœud ne voit pas l'image locale, ne changez pas de moteur d'images à
l'aveugle. L'identifiant et le condensat retournés par `/predict` doivent
correspondre au modèle approuvé. Si un déploiement préexistant échoue après
mise à jour, le script tente de revenir à sa révision précédente. Au premier
déploiement, une révision précédente n'existe pas et la ressource créée est
retirée sur échec.

## CI et livraison intégrée

- `pipeline.yml` fait tourner les vrais agents sur Wine avec Silo et MLflow
  temporaires, puis vérifie `WAITING_APPROVAL` et l'absence de release. Le JSON
  de preuve et les tests sont distincts du déploiement réel.
- `delivery.yml` est désactivé tant que `MLOPS_DELIVERY_ENABLED` n'est pas
  configuré. Utiliser un runner Linux dédié portant le label `mlops-release`,
  avec Silo/MLflow persistants et accessibles, Docker, kubectl et une session de
  registre préparée par l'équipe. Configurer le contexte et le namespace
  Kubernetes, le dépôt du registre ainsi qu'un exemple de prédiction pour le
  jeu choisi, au moyen des variables du workflow. Limiter l'identité Kubernetes
  au namespace prévu. Les identifiants Silo restent dans les secrets Actions.
- Sur la branche par défaut, lancer la phase `train`, récupérer son run ID, puis
  prendre la décision humaine dans le projet. Lancer `deploy` avec **ce même
  run ID**. Le workflow appelle la reprise puis refuse la livraison si l'approbation
  réelle ne figure pas dans Silo. Protéger aussi l'environnement GitHub
  `mlops-deployment` par des réviseurs autorisés. Le registre distant n'est utilisé
  que si `--push` est demandé et configuré.
- Preuves à conserver : URL et SHA du workflow, run ID, approbation, version et
  SHA-256 du modèle puis prédiction retournée. Ne pas considérer un simple
  `SUCCEEDED` de l'orchestrateur comme une preuve de déploiement.

## Vérifications du 10 décembre 2026

- Run Adult approuvé : `20261210-163916-e992`, release `v1`, modèle `hist_gradient_boosting`.
- SHA-256 du modèle : `2984c4b57df905ea1d0c15c6ef26436cb80aec5c93050327f6495290309da8ab`.
- Image dédiée : `mlops-approved-serving:v1-20261210-163916-e992-2984c4b5`.
- Dans le nouveau conteneur Docker, `GET /health` et `POST /predict` ont répondu
  HTTP 200 ; la prédiction test vaut `<=50K` et la réponse identifie le run et le
  modèle ci-dessus. 107 tests réussis et 1 ignoré avec l'image agents existante.
- Docker Desktop (cluster à trois nœuds) a rejeté l'image locale non présente
  dans le cache des nœuds (`ErrImageNeverPull`). Le premier rollout a été retiré ;
  aucun push ni changement de magasin d'images.
- Pour déployer sans registre, utiliser un nœud Minikube sain, et y importer
  uniquement ce tag : `minikube -p minikube image load mlops-approved-serving:v1-20261210-163916-e992-2984c4b5 --daemon --overwrite=false`.
  Vérifier le nœud et le tag avec `kubectl --context minikube get nodes` et
  `minikube -p minikube image ls`, puis remplacer `--context docker-desktop`
  par `--context minikube` et utiliser le namespace dédié `mlops-adult`.
- La preuve de conteneur ne remplace pas la réponse du Service Kubernetes,
  l'exécution GitHub ou un véritable retour à une version précédente.

## Interface Streamlit (dossier actif)

- Avec Silo et MLflow déjà démarrés et leurs buckets initialisés, lancer depuis `mlops-agents` :
  `python -m streamlit run ui/app.py --server.address 127.0.0.1 --server.maxUploadSize 10`.
  Utiliser un environnement Python qui contient les dépendances des agents, LangGraph et Streamlit.
- Déposer un CSV, vérifier l'aperçu, choisir explicitement la colonne cible, et lancer les agents.
  Le nom de stockage est unique par dépôt. L'interface n'écrase pas Adult ni les CSV précédents.
- Le suivi expose le statut, le contrôle qualité et le journal des agents. Un run en attente
  peut être rouvert avec son identifiant et décidé par un humain. Reprendre réutilise ce run ;
  l'approbation enregistre la release dans Silo sans lancer de déploiement Kubernetes.
- L'IHM est prévue pour une démonstration locale, pas pour être exposée publiquement :
  le champ « Nom » consigne la décision mais ne constitue pas une authentification.

## Preuve Kubernetes Adult v1

- Contexte explicite `minikube`, namespace `mlops-adult`, Deployment et Service `mlops-7fdc3e8038e8`.
- À la vérification de la livraison v1, deux pods étaient prêts. Un appel HTTP réel sur le
  Service a renvoyé `<=50K` avec le run `20261210-163916-e992`, la version `v1` et
  le SHA-256 du modèle donné plus haut. Le run MLflow correspondant est `84748ca894a7437e835a031037bacd83`.
- Le nom du Deployment est stable par jeu de données. Pour démontrer un retour arrière, il faut
  une seconde version approuvée, observer une prédiction de v2, puis une nouvelle prédiction de v1
  via le même Service. Relancer le port-forward après chaque transition. Comparer séparément
  le pointeur de registre Silo : un retour arrière Kubernetes ne le modifie pas.
- Ces preuves locales ne constituent pas une exécution réussie de GitHub Actions.


## Retour arriere reel sur Kubernetes, 10 decembre 2026

La demo a utilise le namespace isole `mlops-adult-demo-c15d`, contexte `minikube`.
Les trois requetes `POST /predict` ont utilise le meme Service `mlops-7fdc3e8038e8`,
le meme exemple de `k8s/adult-smoke.json` et un nouveau port-forward a chaque etape.

| Etape | Version servie | Run | SHA-256 du modele | Prediction |
|---|---|---|---|---|
| Avant bascule | v1 | 20261210-163916-e992 | `2984c4b57df905ea1d0c15c6ef26436cb80aec5c93050327f6495290309da8ab` | `<=50K` |
| Apres passage a v2 | v2 | 20261210-191902-c15d | `f6acffb6eb60a423bcc38689fbcc901586d7ea9e5e555e88f50d3d95a8cc434b` | `<=50K` |
| Apres `kubectl rollout undo` | v1 | 20261210-163916-e992 | `2984c4b57df905ea1d0c15c6ef26436cb80aec5c93050327f6495290309da8ab` | `<=50K` |

- Le candidat v2 a passe le gate (F1 macro 0,8119 contre 0,8248 pour v1 sur le
  jeu de test du run, perte relative d'environ 1,6 %, sous le plafond de 2 %).
  Ahmed a approuve v2 uniquement pour la demonstration locale.
- Le premier essai a expire au demarrage de v2. Le second a utilise une seule
  replique, la strategie `Recreate`, une sonde plus tolerante et un delai
  de rollout de 450 secondes, dans le namespace de test uniquement.
  Cela prouve le retour a la bonne version, pas un deploiement sans interruption.
- Le service principal du namespace `mlops-adult` a servi v1 avant et apres le
  test. Le pointeur Silo est reste sur v1 ; v2 n'a pas ete promu dans le registre.
  Le deploiement de test a ete reduit a zero replique a la fin.
- Seule la nouvelle image locale
  `mlops-local-rollback-adult:v2-20261210-191902-c15d-f6acffb6` a ete construite.
  Aucun push ni changement du contexte par defaut `docker-desktop`.
- Cette preuve ne remplace pas une livraison declenchee par GitHub Actions.

