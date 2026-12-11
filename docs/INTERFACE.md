# MLOps Studio — interface locale

Depuis le dossier `mlops-agents` avec Silo (service Compose `minio`) et MLflow déjà actifs :

```powershell
docker compose run --rm --no-deps --pull never -p 127.0.0.1:8503:8503 -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 agents python -m ui.dashboard --host 0.0.0.0
```

Ouvrir **http://127.0.0.1:8503** sur le PC. Pour arrêter la console : Ctrl+C dans le terminal qui l’a démarrée. Cette commande réutilise l’image existante, n’installe rien et ne reconstruit pas l’image. Ne pas publier le port sur le réseau : la console de démonstration n’a pas de système de comptes. L’ancienne interface Streamlit reste disponible séparément.

1. Déposer un CSV (10 Mio maximum), vérifier l’aperçu, choisir la colonne cible et éventuellement les colonnes sensibles.
2. Lancer le pipeline. Le calcul continue si l’onglet est rechargé, tant que le serveur reste lancé. Le suivi est actualisé toutes les deux secondes. L’identifiant d’exécution permet de rouvrir l’état stocké dans Silo.
3. Consulter les raisons du contrôle qualité. Si les seuils sont atteints, une personne doit valider. L’approbation enregistre le modèle dans le registre ; elle ne lance aucun déploiement Kubernetes. Un refus n’enregistre pas le modèle.

Les chronos affichent le temps réellement écoulé et la durée mesurée par étape, sans compte à rebours fictif. Le temps d’attente d’une approbation ne compte pas comme temps de calcul. Les temps détaillés des vingt dernières exécutions sont conservés en mémoire dans la console, pas dans Silo. Après redémarrage, l’état et le journal restent consultables, mais les anciens chronos ne sont pas reconstruits.

