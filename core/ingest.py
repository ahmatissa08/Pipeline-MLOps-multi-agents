"""Lecture tolérante d'un fichier de données déposé par un utilisateur.

Un fichier venu d'un tableur français, d'un export ancien ou d'un outil quelconque n'est pas toujours
un CSV « propre » : encodage Windows, séparateur « ; » ou tabulation, virgules décimales, lignes
abîmées, fichier Excel renommé. Ce module détecte et corrige ce qui peut l'être, signale ce qui a été
fait, et refuse avec un message clair ce qui ne peut pas être lu.
"""
from __future__ import annotations

import csv
import difflib
import io
import re

import pandas as pd

from core.contract import AgentError

CANDIDATE_DELIMITERS = [",", ";", "\t", "|"]
SNIFF_LINES = 60
_SIGNATURES = {
    b"PK\x03\x04": "un fichier Excel ou ZIP (.xlsx) : exportez-le en CSV depuis Excel",
    b"\xd0\xcf\x11\xe0": "un ancien fichier Excel (.xls) : exportez-le en CSV depuis Excel",
    b"PAR1": "un fichier Parquet : exportez-le en CSV",
    b"%PDF": "un document PDF",
    b"\x89PNG": "une image",
    b"\xff\xd8\xff": "une image",
    b"\x1f\x8b": "une archive compressée (.gz) : décompressez-la d'abord",
}
_NUMBER = re.compile(r"^-?\d+(?:[ \u00a0]\d{3})*(?:,\d+)?$|^-?\d+(?:\.\d+)?$")
_DECIMAL_COMMA = re.compile(r"^-?\d+(?:[ \u00a0]\d{3})*,\d+$")


def decode_bytes(payload: bytes) -> tuple[str, str]:
    """Renvoie (texte, encodage). Refuse les fichiers vides ou qui ne sont pas du texte."""
    if not payload or not payload.strip():
        raise AgentError("Le fichier est vide.")
    for signature, description in _SIGNATURES.items():
        if payload.startswith(signature):
            raise AgentError(f"Ce fichier est {description}. Seuls les fichiers texte (CSV) sont acceptés.")
    if payload.startswith((b"\xff\xfe", b"\xfe\xff")):  # « Texte Unicode » d'Excel
        return payload.decode("utf-16"), "utf-16"
    if b"\x00" in payload[:4096]:
        raise AgentError("Ce fichier n'est pas un fichier texte (octets binaires détectés) : "
                         "fournissez un CSV.")
    text, used = None, ""
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):  # latin-1 accepte tout octet : dernier recours
        try:
            text, used = payload.decode(encoding), encoding
            break
        except UnicodeDecodeError:
            continue
    controls = sum(1 for ch in text[:20000] if ord(ch) < 32 and ch not in "\t\n\r")
    if controls > 0.01 * max(len(text[:20000]), 1):
        raise AgentError("Ce fichier ne ressemble pas à un fichier texte (trop de caractères de "
                         "contrôle) : fournissez un CSV.")
    return text, used


def sniff_delimiter(text: str) -> str:
    """Le séparateur qui donne le même nombre de champs (au moins 2) sur le plus de lignes."""
    sample = "\n".join([ln for ln in text.splitlines() if ln.strip()][:SNIFF_LINES])
    best, best_score = ",", 0.0
    for delimiter in CANDIDATE_DELIMITERS:
        try:
            counts = [len(row) for row in csv.reader(io.StringIO(sample), delimiter=delimiter)]
        except csv.Error:
            continue
        if not counts:
            continue
        mode = max(set(counts), key=counts.count)
        if mode < 2:
            continue
        score = counts.count(mode) / len(counts) + 0.001 * min(mode, 50)
        if score > best_score + 1e-9:
            best, best_score = delimiter, score
    return best


def fix_decimal_commas(df: pd.DataFrame) -> list[str]:
    """Convertit en nombres les colonnes écrites « 1,5 » ou « 1 234,5 ». Renvoie leurs noms."""
    converted: list[str] = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        values = s.dropna().astype(str).str.strip()
        if values.empty:
            continue
        looks_numeric = values.map(lambda v: bool(_NUMBER.match(v)))
        has_comma = values.map(lambda v: bool(_DECIMAL_COMMA.match(v)))
        if looks_numeric.mean() >= 0.9 and has_comma.any():
            cleaned = (s.astype("string").str.strip().str.replace("\u00a0", "", regex=False)
                       .str.replace(" ", "", regex=False).str.replace(",", ".", regex=False))
            numeric = pd.to_numeric(cleaned, errors="coerce")
            if numeric.notna().sum() >= 0.9 * s.notna().sum():
                df[col] = numeric
                converted.append(str(col))
    return converted


def read_dataset_csv(payload: bytes) -> tuple[pd.DataFrame, dict]:
    """Lit un fichier utilisateur. Renvoie (DataFrame, infos) ; infos['warnings'] liste ce qui a été corrigé."""
    text, encoding = decode_bytes(payload)
    delimiter = sniff_delimiter(text)
    warnings: list[str] = []
    try:
        df = pd.read_csv(io.StringIO(text), sep=delimiter, float_precision="round_trip")
    except pd.errors.EmptyDataError as exc:
        raise AgentError("Le fichier ne contient aucune donnée lisible.") from exc
    except pd.errors.ParserError:
        df = pd.read_csv(io.StringIO(text), sep=delimiter, engine="python", on_bad_lines="skip")
        n_lines = sum(1 for ln in text.splitlines() if ln.strip()) - 1
        warnings.append(f"{max(n_lines - len(df), 0)} ligne(s) mal formée(s) ignorée(s) "
                        "(nombre de champs incorrect).")
    df.columns = [str(c).strip() for c in df.columns]
    if encoding not in ("utf-8-sig", "utf-8"):
        warnings.append(f"Encodage détecté : {encoding} (les accents ont été relus correctement).")
    if delimiter != ",":
        warnings.append(f"Séparateur détecté : {'tabulation' if delimiter == chr(9) else repr(delimiter)}.")
    converted = fix_decimal_commas(df)
    if converted:
        warnings.append(f"Virgules décimales converties en nombres dans : {converted[:10]}"
                        + (" ..." if len(converted) > 10 else ""))
    info = {"encoding": encoding, "delimiter": delimiter, "decimal_comma_columns": converted,
            "warnings": warnings, "n_columns": int(df.shape[1])}
    return df, info


def resolve_column(wanted: str, columns: list[str]) -> tuple[str | None, str | None]:
    """Retrouve une colonne malgré la casse ou les espaces. Renvoie (nom trouvé, message)."""
    if wanted in columns:
        return wanted, None
    by_norm = {str(c).strip().casefold(): c for c in columns}
    key = str(wanted).strip().casefold()
    if key in by_norm:
        return by_norm[key], f"colonne {wanted!r} trouvée sous le nom {by_norm[key]!r}"
    close = difflib.get_close_matches(str(wanted), [str(c) for c in columns], n=1, cutoff=0.6)
    return None, (f"Vouliez-vous dire {close[0]!r} ?" if close else None)