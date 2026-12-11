"""Tests de core/ingest.py : lecture tolérante des fichiers déposés par un utilisateur.

Lancer : python -m pytest tests/test_ingest.py -v
"""
import numpy as np
import pandas as pd
import pytest

from core.contract import AgentError
from core.ingest import decode_bytes, fix_decimal_commas, read_dataset_csv, resolve_column, sniff_delimiter


def _df(n=60):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x1": rng.normal(size=n).round(3), "ville": rng.choice(["Fès", "Rabat", "Casa"], n),
                         "classe": rng.choice(["oui", "non"], n)})


# --- encodage -----------------------------------------------------------------------
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "utf-16"])
def test_les_accents_survivent_a_chaque_encodage(encoding):
    df, info = read_dataset_csv(_df().to_csv(index=False).encode(encoding))
    assert "Fès" in set(df["ville"]) and list(df.columns) == ["x1", "ville", "classe"]
    assert info["encoding"] == ("utf-8-sig" if encoding in ("utf-8", "utf-8-sig") else encoding)


@pytest.mark.parametrize("payload, fragment", [
    (b"", "vide"), (b"   \n  ", "vide"),
    (b"PK\x03\x04" + b"\x00" * 50, "Excel"), (b"%PDF-1.4 ...", "PDF"),
    (bytes(np.random.default_rng(0).integers(0, 255, 3000, dtype=np.uint8)), "texte"),
])
def test_fichiers_illisibles_refuses_avec_un_message_clair(payload, fragment):
    with pytest.raises(AgentError, match=fragment):
        decode_bytes(payload)


# --- séparateur ---------------------------------------------------------------------
@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_separateur_detecte(sep):
    text = _df().to_csv(index=False, sep=sep)
    assert sniff_delimiter(text) == sep
    df, _ = read_dataset_csv(text.encode())
    assert df.shape == (60, 3)


def test_separateur_ignore_les_virgules_entre_guillemets_et_les_decimales():
    assert sniff_delimiter('a;b;c\n"x,y";1,5;2\n"z,w";2,5;3\n') == ";"
    assert sniff_delimiter("a,b\n1,2\n3,4\n") == ","
    assert sniff_delimiter("une seule colonne\nvaleur\nautre\n") == ","


# --- virgules décimales -------------------------------------------------------------
def test_virgules_decimales_et_milliers_convertis():
    df = pd.DataFrame({"prix": ["1,5", "2,25", "1 234,5", "3,0"] * 20, "code": ["a1", "b,2", "c", "d"] * 20,
                       "deja": [1.5, 2.5, 3.5, 4.5] * 20})
    converted = fix_decimal_commas(df)
    assert converted == ["prix"] and df["prix"].tolist()[:3] == [1.5, 2.25, 1234.5]
    assert df["code"].dtype != float  # un texte reste un texte


def test_fichier_europeen_complet():
    text = _df().assign(x1=lambda d: d["x1"]).to_csv(index=False, sep=";", decimal=",")
    df, info = read_dataset_csv(text.encode("cp1252"))
    assert pd.api.types.is_numeric_dtype(df["x1"]) and info["decimal_comma_columns"] == ["x1"]
    assert any("Séparateur" in w for w in info["warnings"]) and any("Encodage" in w for w in info["warnings"])


def test_lignes_abimees_ignorees_et_signalees():
    text = "a,b,c\n1,2,3\n4,5,6,7,8\n9,10,11\n"
    df, info = read_dataset_csv(text.encode())
    assert len(df) == 2 and any("mal formée" in w for w in info["warnings"])


def test_noms_de_colonnes_nettoyes():
    df, _ = read_dataset_csv(" a , b \n1,2\n".encode())
    assert list(df.columns) == ["a", "b"]


# --- colonne cible approchante --------------------------------------------------------
def test_resolve_column():
    cols = ["Age", "Revenu ", "classe"]
    assert resolve_column("classe", cols) == ("classe", None)
    assert resolve_column("CLASSE", cols)[0] == "classe"
    assert resolve_column("revenu", cols)[0] == "Revenu "
    found, hint = resolve_column("clase", cols)
    assert found is None and "classe" in hint
    assert resolve_column("zzz", cols) == (None, None)