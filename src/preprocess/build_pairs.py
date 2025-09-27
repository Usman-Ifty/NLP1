import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd
import regex as re
import fire

from src.config import PATHS


URDU_NORM_MAP = {
    "\u064A": "\u06CC",  # ARABIC LETTER YEH -> FARSI YEH
    "\u0643": "\u06A9",  # KAF -> KEHEH
    "\u06C0": "\u06C1",  # HEH WITH YEH ABOVE -> HEH GOAL
}


def normalize_urdu(text: str) -> str:
    if not isinstance(text, str):
        return ""
    for a, b in URDU_NORM_MAP.items():
        text = text.replace(a, b)
    text = re.sub(r"[\u200c\u200d]", "", text)  # ZWNJ/ZWS
    text = re.sub(r"\s+", " ", text).strip()
    return text


def naive_transliterate_urdu_to_roman(text: str) -> str:
    # Minimal fallback; real rules should be more complete
    mapping = {
        "ا": "a", "آ": "aa", "ب": "b", "پ": "p", "ت": "t", "ٹ": "t",
        "ث": "s", "ج": "j", "چ": "ch", "ح": "h", "خ": "kh", "د": "d",
        "ڈ": "d", "ذ": "z", "ر": "r", "ڑ": "r", "ز": "z", "ژ": "zh",
        "س": "s", "ش": "sh", "ص": "s", "ض": "z", "ط": "t", "ظ": "z",
        "ع": "a", "غ": "gh", "ف": "f", "ق": "q", "ک": "k", "گ": "g",
        "ل": "l", "م": "m", "ن": "n", "ں": "n", "و": "o", "ؤ": "o",
        "ہ": "h", "ھ": "h", "ۃ": "h", "ء": "", "ی": "y", "ے": "e",
        "ئ": "y",
    }
    out = []
    for ch in text:
        out.append(mapping.get(ch, ch))
    roman = "".join(out)
    roman = re.sub(r"\s+", " ", roman).strip()
    return roman


def detect_columns(df: pd.DataFrame) -> Tuple[str, str]:
    cols = [c.lower() for c in df.columns]
    mapping = dict(zip(cols, df.columns))
    urdu_candidates = [
        "urdu", "text_urdu", "ghazal_urdu", "content_urdu", "line_urdu", "sher_urdu"
    ]
    roman_candidates = [
        "roman", "roman_urdu", "transliteration", "english_transliteration"
    ]
    urdu_col = next((mapping[c] for c in urdu_candidates if c in mapping), None)
    roman_col = next((mapping[c] for c in roman_candidates if c in mapping), None)
    if urdu_col is None:
        raise ValueError(f"Could not find Urdu column in: {df.columns.tolist()}")
    return urdu_col, roman_col


def iter_rekhta_csvs(dataset_dir: str) -> Iterable[str]:
    for root, _, files in os.walk(dataset_dir):
        for f in files:
            if f.lower().endswith(".csv"):
                yield os.path.join(root, f)


def build_pairs(dataset_dir: str, out_path: str) -> Tuple[int, int]:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    num_total, num_kept = 0, 0
    with open(out_path, "w", encoding="utf-8") as w:
        for csv_path in iter_rekhta_csvs(dataset_dir):
            try:
                df = pd.read_csv(csv_path)
            except Exception:
                continue
            try:
                urdu_col, roman_col = detect_columns(df)
            except ValueError:
                continue
            for _, row in df.iterrows():
                num_total += 1
                urdu = normalize_urdu(str(row.get(urdu_col, "")))
                if not urdu:
                    continue
                roman = str(row.get(roman_col, "")).strip() if roman_col else ""
                if not roman:
                    roman = naive_transliterate_urdu_to_roman(urdu)
                if not roman:
                    continue
                rec = {"src": urdu, "tgt": roman}
                w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                num_kept += 1
    return num_total, num_kept


def main(dataset_dir: str = None, out: str = None):
    dataset_dir = dataset_dir or os.path.join(PATHS.data_raw, "rekhta")
    out = out or os.path.join(PATHS.data_processed, "pairs.jsonl")
    total, kept = build_pairs(dataset_dir, out)
    print(f"Processed: total={total}, kept={kept}, out={out}")


if __name__ == "__main__":
    fire.Fire(main)


