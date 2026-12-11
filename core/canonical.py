"""Format canonique du jeu nettoyé : ce qui est stocké est exactement ce qui est hashé.

Agent Data, Agent Training et Agent QA lisent tous le jeu nettoyé par ces fonctions,
donc ils voient des données identiques et peuvent vérifier l'empreinte.
"""
from __future__ import annotations

import hashlib
import io

import pandas as pd


def to_canonical_csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV déterministe (fins de ligne « \\n », valeurs manquantes = champ vide)."""
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


def hash_bytes(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def parse_clean_csv(payload: bytes) -> pd.DataFrame:
    """Relit le CSV canonique. Seul le champ vide est une valeur manquante :
    un texte comme « NA » ou « None » reste une vraie catégorie.

    `float_precision="round_trip"` : le lecteur par défaut de pandas n'est pas exact
    (le dernier bit de certains flottants change), ce qui rendait l'empreinte
    dépendante de la façon dont le fichier est relu."""
    return pd.read_csv(
        io.BytesIO(payload),
        keep_default_na=False,
        na_values=[""],
        float_precision="round_trip",  # lecture exacte : voir tests/test_canonical.py
    )