"""
Etapes 1 et 2 : corpus Python (< 5 Mo) + tokenizer char-level.

Usage :
    python prepare_data.py
    python prepare_data.py --src C:\\Python312\\Lib --max_mb 4.5

Sorties (dossier data/) :
    train.bin, val.bin, test.bin   (uint8, un octet = un token)
    tokenizer.json                 (vocabulaire stoi / itos)
    split_files.json               (liste des fichiers de chaque split)
    stats.json                     (statistiques pour le rapport)
"""
import argparse
import hashlib
import json
import random
import sysconfig
from pathlib import Path

import numpy as np

SEED = 1337
EXCLUDE_DIRS = {"site-packages", "__pycache__", "test", "tests", "idlelib",
                "turtledemo", "lib2to3", "ensurepip", "venv", "dist-packages"}

# ---------------------------------------------------------------- Etape 2
# Vocabulaire FIXE : "\n" + les 95 caracteres ASCII imprimables (32..126).
# Fixe = pas de fuite d'information du val/test vers le train.
VOCAB = ["\n"] + [chr(i) for i in range(32, 127)]
STOI = {c: i for i, c in enumerate(VOCAB)}
ITOS = {i: c for c, i in STOI.items()}


def encode(s: str):
    return [STOI[c] for c in s]


def decode(ids):
    return "".join(ITOS[i] for i in ids)


# ---------------------------------------------------------------- Etape 1
def clean(text: str):
    """Normalise puis retourne None si le fichier contient autre chose que de l'ASCII."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    if any(c != "\n" and not (32 <= ord(c) <= 126) for c in text):
        return None
    return text


def collect_files(src: Path, min_b=500, max_b=100_000):
    files = []
    for p in sorted(src.rglob("*.py")):
        if any(part in EXCLUDE_DIRS for part in p.parts):
            continue
        try:
            if not (min_b <= p.stat().st_size <= max_b):
                continue
        except OSError:
            continue
        files.append(p)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=sysconfig.get_paths()["stdlib"])
    ap.add_argument("--out", default="data")
    ap.add_argument("--max_mb", type=float, default=4.5)  # < 5 Mo exige
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    budget = int(args.max_mb * 1024 * 1024)

    files = collect_files(src)
    random.Random(SEED).shuffle(files)
    print(f"{len(files)} fichiers candidats dans {src}")

    # 1) nettoyage + dedoublonnage + budget de taille
    kept, seen, total = [], set(), 0
    for p in files:
        try:
            raw = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        text = clean(raw)
        if text is None:
            continue
        h = hashlib.md5(text.encode()).hexdigest()
        if h in seen:
            continue
        if total + len(text) > budget:
            continue
        seen.add(h)
        kept.append((str(p), text))
        total += len(text)
    print(f"{len(kept)} fichiers retenus, {total/1e6:.2f} Mo")

    # 2) split PAR FICHIER : 80 / 10 / 10
    n = len(kept)
    n_tr, n_va = int(0.8 * n), int(0.1 * n)
    splits = {
        "train": kept[:n_tr],
        "val": kept[n_tr:n_tr + n_va],
        "test": kept[n_tr + n_va:],
    }

    stats, listing = {"vocab_size": len(VOCAB), "seed": SEED}, {}
    for name, items in splits.items():
        text = "\n\n".join(t.strip("\n") for _, t in items) + "\n"
        ids = np.array(encode(text), dtype=np.uint8)
        ids.tofile(out / f"{name}.bin")
        stats[name] = {"files": len(items), "chars": int(len(ids))}
        listing[name] = [p for p, _ in items]
        print(f"{name:5s}: {len(items):4d} fichiers, {len(ids):>9,} caracteres")

    (out / "tokenizer.json").write_text(
        json.dumps({"vocab": VOCAB, "stoi": STOI}, indent=1), encoding="utf-8")
    (out / "split_files.json").write_text(json.dumps(listing, indent=1))
    (out / "stats.json").write_text(json.dumps(stats, indent=1))

    # 3) verifications
    assert not (set(listing["train"]) & set(listing["test"])), "fuite train/test !"
    assert not (set(listing["train"]) & set(listing["val"])), "fuite train/val !"
    sample = splits["train"][0][1][:200]
    assert decode(encode(sample)) == sample, "encode/decode incoherent"
    print("OK : aucune fuite entre splits, encode/decode coherent.")
    print(f"Vocabulaire : {len(VOCAB)} caracteres")


if __name__ == "__main__":
    main()