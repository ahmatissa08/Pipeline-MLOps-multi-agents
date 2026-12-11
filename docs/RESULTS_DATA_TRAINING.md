# Résultats des agents Data et Training

Exécutions du 11/12/2026, mode `rules`, graine 42, validation croisée à 5 plis.
Commande : `python -m scripts.run_training_agent <dataset>`.

## Agent Data

| Dataset | Tâche détectée | Lignes (avant → après) | Avertissements |
|---|---|---|---|
| adult | binary | 48 842 → 48 790 (52 doublons retirés) | aucun |
| wine | multiclass | 178 → 178 | peu de lignes ; cible entière à 3 valeurs |
| diabetes | regression | 442 → 442 | aucun |
| california_housing | regression | 20 640 → 20 640 | aucun |

L'empreinte SHA-256 d'Adult (`sha256:b4c41c7e...283d`) est identique entre deux exécutions.

## Agent Training

| Dataset | Métrique | Retenu | Score | Deuxième |
|---|---|---|---|---|
| adult | f1_macro (plus grand = meilleur) | hist_gradient_boosting | 0,8142 ± 0,0031 | random_forest 0,7913 |
| wine | f1_macro | logistic_regression | 0,9796 ± 0,0273 | random_forest 0,9728 |
| diabetes | RMSE (plus petit = meilleur) | ridge | 55,37 ± 2,37 | random_forest 58,92 |
| california_housing | RMSE | hist_gradient_boosting | 0,4736 ± 0,0120 | random_forest 0,5108 |

## Remarques

- Ces scores sont mesurés par validation croisée sur le jeu d'entraînement. Le jeu de test est
  réservé à l'agent QA, qui produit les métriques finales.
- Sur Wine et Diabetes, l'écart entre le modèle retenu et le suivant est du même ordre que
  l'écart-type : le choix n'est pas statistiquement significatif.
- Reproductibilité : deux exécutions successives sur Wine donnent exactement les mêmes moyennes
  et écarts-types.