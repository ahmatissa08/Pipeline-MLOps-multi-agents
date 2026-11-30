"""Le jeu nettoyé doit être relu SANS perdre un seul bit : sinon l'empreinte dépend
de la machine qui le lit. Lancer : python -m pytest tests/test_canonical.py -v
"""
import numpy as np
import pandas as pd

from core.canonical import hash_bytes, parse_clean_csv, to_canonical_csv_bytes


def _flottants_difficiles(n: int = 50_000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.integers(1, 10**6, n) / rng.integers(1, 10**3, n),  # 17 chiffres significatifs
            "c": rng.integers(0, 100, n),
        }
    )


def test_relecture_exacte_des_flottants():
    df = _flottants_difficiles()
    back = parse_clean_csv(to_canonical_csv_bytes(df))
    assert np.array_equal(back["a"].to_numpy(), df["a"].to_numpy())
    assert np.array_equal(back["b"].to_numpy(), df["b"].to_numpy())


def test_ecrire_relire_ecrire_donne_les_memes_octets():
    payload = to_canonical_csv_bytes(_flottants_difficiles())
    assert hash_bytes(to_canonical_csv_bytes(parse_clean_csv(payload))) == hash_bytes(payload)