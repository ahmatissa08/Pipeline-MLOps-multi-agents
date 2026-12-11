"""Les doublons ne sont supprimés que s'ils sont rares.

Lancer : python -m pytest tests/test_duplicates.py -v
"""
import numpy as np
import pandas as pd

from core.profiling import clean_dataframe


def test_doublons_rares_supprimes_doublons_massifs_conserves():
    rare = pd.DataFrame({"a": range(100), "y": ["u", "v"] * 50})
    rare = pd.concat([rare, rare.iloc[:3]], ignore_index=True)  # 3 % de doublons
    clean, rep = clean_dataframe(rare, "y")
    assert rep["duplicates_dropped"] == 3 and len(clean) == 100
    rng = np.random.default_rng(0)
    cat = pd.DataFrame({"a": rng.choice(list("abcde"), 700), "b": rng.choice(list("xyz"), 700),
                        "y": rng.choice(["0", "1"], 700)})  # 30 combinaisons seulement
    clean, rep = clean_dataframe(cat, "y")
    assert rep["duplicates_dropped"] == 0 and len(clean) == 700 and rep["warnings"]