"""Valide et importe un CSV public du dépôt pour la démo GitHub Actions."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml

DATASET = "public-demo"
MAX_BYTES = 10 * 1024 * 1024
ROOT = Path("datasets/demo")


def read_config(root: Path = ROOT) -> tuple[bytes, dict]:
    if root.is_symlink() or root.parent.is_symlink() or not root.is_dir():
        raise ValueError("Le dossier datasets/demo doit être un dossier du dépôt.")
    path = root / "dataset.yml"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8192:
        raise ValueError("Ajoutez un fichier dataset.yml normal de 8 Kio maximum.")
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or set(config) != {"csv", "target", "task"}:
        raise ValueError("dataset.yml doit contenir exactement csv, target et task.")
    csv_name, target, task = (config[k] for k in ("csv", "target", "task"))
    if not isinstance(csv_name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}[.]csv", csv_name):
        raise ValueError("Indiquez un nom de CSV simple, sans dossier (ex. iris.csv).")
    if not isinstance(target, str) or not target.strip() or len(target) > 200:
        raise ValueError("target doit être le nom non vide de la colonne à prédire.")
    if not isinstance(task, str) or task not in {"binary", "multiclass", "regression", "auto"}:
        raise ValueError("task doit être binary, multiclass, regression ou auto.")
    csv_path = root / csv_name
    if csv_path.is_symlink() or not csv_path.is_file() or not 0 < csv_path.stat().st_size <= MAX_BYTES:
        raise ValueError("Le CSV doit être présent, non vide et de 10 Mio maximum.")
    return csv_path.read_bytes(), {"csv": csv_name, "target": target.strip(), "task": task}


def load_input(root: Path = ROOT) -> tuple[bytes, dict]:
    from core.ingest import read_dataset_csv

    raw, cfg = read_config(root)
    frame, _ = read_dataset_csv(raw)
    if cfg["target"] not in frame.columns:
        raise ValueError(f"Colonne cible absente du CSV : {cfg['target']!r}.")
    return raw, cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Vérifie sans écrire dans Silo.")
    args = parser.parse_args()
    raw, cfg = load_input()
    if not args.check:
        from core.contract import BUCKET_RAW, raw_key
        from core.storage import write_bytes, write_text

        write_bytes(BUCKET_RAW, raw_key(DATASET, 1), raw)
        write_text(BUCKET_RAW, raw_key(DATASET, 1, "dataset.yaml"),
                   yaml.safe_dump({"name": DATASET, "target": cfg["target"], "task": cfg["task"]},
                                  allow_unicode=True, sort_keys=False))
    print(f"CSV : {cfg['csv']} | cible : {cfg['target']} | tâche : {cfg['task']}")


if __name__ == "__main__":
    main()
