"""
baseline_ngram.py - baseline obligatoire : modele n-gram au niveau caractere.

P(c_t | c_{t-n+1..t-1}) = (count(contexte+c) + k) / (count(contexte) + k*V)   (lissage add-k)

Pour chaque ordre n, k est choisi sur la VALIDATION, puis la perplexite est
rapportee sur le TEST (jamais utilise pour choisir quoi que ce soit).

Usage : python src/baseline_ngram.py
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

K_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def load(path):
    return np.fromfile(path, dtype=np.uint8).astype(np.int64)


def ids(x, n, V):
    """Identifiants entiers (contexte, n-gramme) pour chaque position i >= n-1."""
    m = len(x)
    ctx = np.zeros(m - (n - 1), dtype=np.int64)
    for j in range(1, n):                       # j-eme caractere precedent
        ctx = ctx * V + x[n - 1 - j: m - j]
    gram = ctx * V + x[n - 1:]
    return ctx, gram


def fit(train, n, V):
    ctx, gram = ids(train, n, V)
    gu, gc = np.unique(gram, return_counts=True)
    cu, cc = np.unique(ctx, return_counts=True)
    return gu, gc, cu, cc


def lookup(u, c, q):
    pos = np.clip(np.searchsorted(u, q), 0, len(u) - 1)
    return np.where(u[pos] == q, c[pos], 0)


def ppl(model, x, n, V, k):
    gu, gc, cu, cc = model
    ctx, gram = ids(x, n, V)
    cg = lookup(gu, gc, gram).astype(np.float64)
    cx = lookup(cu, cc, ctx).astype(np.float64)
    p = (cg + k) / (cx + k * V)
    return math.exp(-np.log(p).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--max_n", type=int, default=6)
    ap.add_argument("--out", default="results/baseline_ngram.json")
    args = ap.parse_args()

    d = Path(args.data_dir)
    V = len(json.loads((d / "tokenizer.json").read_text())["vocab"])
    train, val, test = (load(d / f"{s}.bin") for s in ("train", "val", "test"))

    print(f"{'n':>2} | {'k*':>6} | {'val PPL':>9} | {'test PPL':>9}")
    rows = []
    for n in range(1, args.max_n + 1):
        model = fit(train, n, V)
        best_k = min(K_GRID, key=lambda k: ppl(model, val, n, V, k))
        pv, pt = ppl(model, val, n, V, best_k), ppl(model, test, n, V, best_k)
        rows.append(dict(n=n, k=best_k, val_ppl=pv, test_ppl=pt))
        print(f"{n:>2} | {best_k:>6} | {pv:>9.3f} | {pt:>9.3f}")

    best = min(rows, key=lambda r: r["val_ppl"])      # choix sur val, pas sur test
    print(f"\nMeilleure baseline (choisie sur val) : {best['n']}-gram, "
          f"k={best['k']}, test PPL = {best['test_ppl']:.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"rows": rows, "best": best}, indent=2))
    print(f"Resultats -> {args.out}")


if __name__ == "__main__":
    main()
