# Déployer un modèle approuvé depuis MLOps Studio

1. Approuver dans Studio. Le run doit être terminé, enregistré dans Silo et associé à une décision humaine valide.
2. « Déployer sur Kubernetes » lance le workflow `studio-delivery.yml` pour l'identifiant exact du run. Après le clic, Studio affiche le suivi GitHub. Un échec ou une vérification ignorée n'est jamais un succès.
3. Dans GitHub, le job Release relit l'approbation et le modèle. Il prépare un exemple d'entrée temporaire, déploie, puis appelle `/predict`. Aucun exemple de données n'est joint aux journaux par le générateur. Les identifiants du modèle retournés par l'API sont contrôlés par `scripts.deploy_release`.

## Activation volontaire par l'équipe

Sans configuration, le bouton est visible après approbation mais désactivé. Aucun secret dans les fichiers, le navigateur ni le chat.

- Après accord de l'équipe, publier le workflow Studio sur la branche par défaut. Configurer un runner Linux **dédié et isolé** portant le label `mlops-release`, avec Docker, kubectl, accès à Silo et une session au registre d'images. Ne pas raccorder le PC personnel comme runner d'un dépôt public. Limiter les droits Kubernetes au namespace de démo, et protéger l'environnement `mlops-deployment`.
- Dans GitHub, régler `MLOPS_DELIVERY_ENABLED=true`, `S3_ENDPOINT_URL`, `MLOPS_STUDIO_KUBE_CONTEXT`, `MLOPS_STUDIO_NAMESPACE`, `MLOPS_STUDIO_IMAGE_REPOSITORY` comme variables, et `S3_ACCESS_KEY` / `S3_SECRET_KEY` comme secrets. Le runner doit lire **le même Silo** que Studio.
- Dans l'environnement du **serveur Studio uniquement**, fournir `STUDIO_GITHUB_REPOSITORY`, `STUDIO_GITHUB_REF` (branche par défaut) et `STUDIO_GITHUB_TOKEN`. Un jeton limité à ce dépôt avec permission Actions en écriture suffit pour le déclenchement. Si Studio est lancé avec Docker Compose, passer les noms (pas les valeurs en clair) avec `-e STUDIO_GITHUB_REPOSITORY -e STUDIO_GITHUB_REF -e STUDIO_GITHUB_TOKEN` avant `agents`, après avoir chargé les valeurs dans l'environnement du terminal.
- Ne pas exposer Studio hors de `127.0.0.1`. La console n'a pas d'authentification propre. Une demande de déploiement est liée à un seul run et conservée dans Silo. En cas d'envoi non confirmé, vérifier d'abord les exécutions GitHub ; Studio ne renvoie pas la demande automatiquement.

[API GitHub Actions](https://docs.github.com/en/rest/actions/workflows?apiVersion=2026-03-10#create-a-workflow-dispatch-event)

Le workflow Studio concerne la **livraison**. Le déclenchement du pipeline d'entraînement par la CI reste un test séparé de l'énoncé.
