"""
run_ablations.py - ablations sur 2 axes, a partir du run de base.

  Axe 1 : nombre de tetes   n_head in {1, 2, 3}  (+ base = 6) -> n_embd=192 fixe,
          donc EXACTEMENT le meme nombre de parametres : seul le partage en tetes change.
  Axe 2 : profondeur        n_layer in {2, 4}    (+ base = 6) -> le nombre de parametres change.

Chaque run est sauvegarde dans <runs_root>/<nom>/ ; un run deja termine (result.json present)
est saute, donc on peut relancer le script apres une coupure.

Usage (Kaggle) :
    python -u src/run_ablations.py --runs_root /kaggle/working/runs --which heads
    python -u src/run_ablations.py --runs_root /kaggle/working/runs --which layers
    python -u src/run_ablations.py --runs_root /kaggle/working/runs --which summary
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = {
    "heads":  [(f"heads_{h}",  {"n_head": h})  for h in (1, 2, 3)],
    "layers": [(f"layers_{l}", {"n_layer": l}) for l in (2, 4)],
}


def run(name, overrides, args):
    out = Path(args.runs_root) / name
    if (out / "result.json").exists():
        print(f"[skip] {name} deja termine")
        return
    cmd = [sys.executable, "-u", str(HERE / "train.py"), "--config", args.config,
           "--data_dir", args.data_dir, "--out", str(out)]
    for k, v in overrides.items():
        cmd += [f"--{k}", str(v)]
    cmd += args.extra.split()
    print(f"\n=== {name} : {overrides} ===", flush=True)
    subprocess.run(cmd, check=True)


def summarize(args):
    root = Path(args.runs_root)
    names = ["base"] + [n for grp in EXPERIMENTS.values() for n, _ in grp]
    rows = []
    for n in names:
        p = root / n / "result.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        c = r["cfg"]
        rows.append(dict(run=n, n_layer=c["n_layer"], n_head=c["n_head"],
                         head_dim=c["n_embd"] // c["n_head"], params_M=round(r["params"] / 1e6, 3),
                         val_ppl=round(r["val_ppl"], 3), test_ppl=round(r["test_ppl"], 3),
                         best_iter=r["best_iter"], train_time_min=round(r["train_time_s"] / 60, 1)))
    if not rows:
        print("Aucun run termine.")
        return

    res = Path(args.results_dir)
    (res / "ablations").mkdir(parents=True, exist_ok=True)
    (res / "figures").mkdir(parents=True, exist_ok=True)
    with open(res / "ablations.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:                                   # copie des logs legers
        d = res / "ablations" / r["run"]
        d.mkdir(parents=True, exist_ok=True)
        for fn in ("log.csv", "result.json", "config.json"):
            src = root / r["run"] / fn
            if src.exists():
                shutil.copy(src, d / fn)

    print(f"{'run':10s} {'L':>2} {'H':>2} {'d_head':>6} {'params':>7} {'val PPL':>8} {'test PPL':>9} {'min':>5}")
    for r in rows:
        print(f"{r['run']:10s} {r['n_layer']:>2} {r['n_head']:>2} {r['head_dim']:>6} "
              f"{r['params_M']:>6.2f}M {r['val_ppl']:>8.3f} {r['test_ppl']:>9.3f} {r['train_time_min']:>5}")

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = next((r for r in rows if r["run"] == "base"), None)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    heads = sorted([r for r in rows if r["run"].startswith("heads_") or r["run"] == "base"],
                   key=lambda r: r["n_head"])
    layers = sorted([r for r in rows if r["run"].startswith("layers_") or r["run"] == "base"],
                    key=lambda r: r["n_layer"])
    for a, data, key, title in ((ax[0], heads, "n_head", "Nombre de tetes (n_embd=192, params constants)"),
                                (ax[1], layers, "n_layer", "Nombre de couches")):
        a.plot([r[key] for r in data], [r["val_ppl"] for r in data], "o-", label="val PPL")
        a.plot([r[key] for r in data], [r["test_ppl"] for r in data], "s--", label="test PPL")
        a.set_xticks([r[key] for r in data])
        a.set_xlabel(key)
        a.set_ylabel("perplexite")
        a.set_title(title, fontsize=10)
        a.grid(alpha=.3)
        a.legend()
    plt.tight_layout()
    plt.savefig(res / "figures" / "ablation.png", dpi=150)
    print(f"\nTableau -> {res/'ablations.csv'} | figure -> {res/'figures'/'ablation.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["heads", "layers", "all", "summary"], default="all")
    ap.add_argument("--runs_root", default="runs")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--extra", default="", help="options supplementaires passees a train.py")
    args = ap.parse_args()

    if args.which != "summary":
        groups = EXPERIMENTS.keys() if args.which == "all" else [args.which]
        for g in groups:
            for name, ov in EXPERIMENTS[g]:
                run(name, ov, args)
    summarize(args)


if __name__ == "__main__":
    main()
