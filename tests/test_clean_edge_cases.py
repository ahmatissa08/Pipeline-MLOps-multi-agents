"""Cas limites de clean_dataframe : seuils et erreurs.

Seuils testés (core/profiling.py) :
  - MAX_DUPLICATE_SHARE = 0.10  : doublons supprimés si leur part est <= 10 %
  - MIN_ROWS_ID_CHECK   = 20    : détection d'identifiant seulement à partir de 20 lignes
  - MAX_MISSING_RATIO   = 0.60  : colonne supprimée si plus de 60 % de valeurs manquantes
"""
import numpy as np
import pandas as pd
import pytest

from core.contract import AgentError
from core.profiling import clean_dataframe


def _base(n: int, seed: int = 0) -> pd.DataFrame:
    """n lignes toutes distinctes (x est un flottant aléatoire), cible y binaire."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"x": rng.normal(size=n), "y": rng.choice(["a", "b"], n)})


def test_cible_entierement_vide_leve_une_erreur():
    df = _base(30)
    df["y"] = np.nan
    with pytest.raises(AgentError):
        clean_dataframe(df, "y")


@pytest.mark.parametrize(
    "n_uniques, n_copies, supprimes",
    [
        (90, 10, 10),  # 10 doublons sur 100 lignes = 10 % : au seuil, donc supprimés
        (89, 11, 0),   # 11 doublons sur 100 lignes = 11 % : au-dessus, donc conservés
    ],
)
def test_seuil_des_doublons(n_uniques, n_copies, supprimes):
    unique = _base(n_uniques)
    df = pd.concat([unique, unique.iloc[:n_copies]], ignore_index=True)
    assert len(df) == 100

    clean, rep = clean_dataframe(df, "y")

    assert rep["duplicates_found"] == n_copies
    assert rep["duplicates_dropped"] == supprimes
    if supprimes:
        assert len(clean) == n_uniques
    else:
        assert len(clean) == 100
        assert rep["warnings"], "un avertissement est attendu quand les doublons sont conservés"


@pytest.mark.parametrize(
    "n, supprimee",
    [
        (19, False),  # sous MIN_ROWS_ID_CHECK : pas de détection d'identifiant
        (20, True),   # au seuil : la colonne entière toute distincte est supprimée
    ],
)
def test_seuil_de_detection_d_identifiant(n, supprimee):
    df = _base(n)
    df["id"] = range(n)

    clean, rep = clean_dataframe(df, "y")

    assert ("id" in rep["columns_dropped"]) is supprimee
    assert ("id" in clean.columns) is (not supprimee)


@pytest.mark.parametrize(
    "n_nan, supprimee",
    [
        (60, False),  # 60 % exactement : la comparaison est stricte (>), donc conservée
        (61, True),   # 61 % : au-dessus du seuil, donc supprimée
    ],
)
def test_seuil_de_valeurs_manquantes(n_nan, supprimee):
    df = _base(100)
    df["m"] = np.random.default_rng(1).normal(size=100)
    df.loc[: n_nan - 1, "m"] = np.nan  # .loc est inclusif : n_nan lignes mises à NaN

    clean, rep = clean_dataframe(df, "y")

    assert ("m" in rep["columns_dropped"]) is supprimee
    assert ("m" in clean.columns) is (not supprimee)