# Tester un nouveau CSV dans GitHub Actions

Ce workflow de démonstration est activé uniquement sur `test/ci-csv`. Il ne
modifie ni `main`, ni l'ancienne démo Iris, ni le cluster local. Le test utilise
un runner GitHub et un cluster Kubernetes temporaire. Aucun registre externe
n'est utilisé. Le workflow n'accepte que des données dont la publication est
autorisée. Un fichier commité sur un dépôt public est public, même sur une branche
de test ; le transfert GitHub contient également le candidat et ses données.

## Installation unique (PowerShell)

Dans le clone `mlops-integration`, vérifiez d'abord que
`git status --short` ne montre aucune modification. Dans GitHub, vérifiez
que l'environnement existant `mlops-integration` autorise cette branche et
que `ahmatissa08` est bien un approbateur requis, autorisé à valider le run.
Ne lancez pas le test si cette protection n'est pas en place.

```powershell
git fetch origin
git switch -c test/ci-csv origin/main
Expand-Archive -LiteralPath "$HOME\Downloads\Kit_CI_CD_CSV.zip" -DestinationPath .
git status --short
```

Si le ZIP est ailleurs, remplacez son chemin. Puis :

```powershell
git add -- .github/workflows/csv-approval.yml scripts/ci_csv_input.py scripts/ci_csv_demo.py scripts/ci_csv_k8s.py tests/test_ci_csv_input.py datasets/demo/dataset.yml datasets/demo/iris.csv docs/CI_CSV.md
git diff --cached --check
git diff --cached --name-only
git commit -m "ci: ajouter la démonstration CI/CD pour CSV publics"
git push -u origin test/ci-csv
```

Arrêtez-vous si `diff --check` signale une erreur ou si la liste contient
d'autres fichiers. Le premier push déclenche le test avec Iris.

## À chaque nouveau dataset (sans PowerShell)

1. Préparez un CSV autorisé (10 Mio maximum) et `dataset.yml` (modifiez
   l'exemple ci-dessous). Le CSV et le YAML doivent être dans `datasets/demo/`.
2. Sur GitHub, sélectionnez `test/ci-csv`, ouvrez `datasets/demo/`, puis
   **Add file → Upload files**. Déposez le CSV et le YAML **dans le même commit**
   sur la branche de test. Les anciennes données peuvent rester : le YAML
   indique le seul CSV utilisé pour ce run.
3. Ouvrez **Actions → CSV public - CI/CD avec approbation**. Si le contrôle
   qualité échoue, aucun déploiement n'est lancé. Vérifiez le CSV et le type
   de tâche plutôt que de changer le seuil pour obtenir un résultat vert.
4. Si le job se met en pause, examinez le résumé (nom du CSV, cible, métrique,
   identifiant et empreinte). Si vous acceptez le candidat :
   **Review deployments → mlops-integration → Approve and deploy**.
5. Dans **Artifacts**, récupérez `csv-prediction-proof-1` (le suffixe change
   selon la tentative). Ce fichier indique la prédiction et l'empreinte du
   modèle. Si le candidat a expiré ou qu'une relance du seul déploiement ne
   retrouve pas son artefact, relancez **tous** les jobs et approuvez le
   nouveau candidat.

```yaml
csv: iris.csv
target: species
task: multiclass
```

Pour `task`, choisissez `binary`, `multiclass`, `regression` ou `auto`. En cas
d'ambiguïté (par exemple des codes de classes entiers), indiquez le type
explicitement. Le champ `target` doit désigner une colonne existante, pas
nécessairement la dernière. Les noms de CSV acceptent les lettres ASCII, les
chiffres, les tirets, les points et les underscores (pas de chemin).

## Origine du fichier Iris

Fisher, R. (1936), [Iris, UCI](https://doi.org/10.24432/C56C76), licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Le CSV fourni est exporté de [load_iris de scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html),
avec la colonne cible renommée `species`, codée en 0, 1, 2.
