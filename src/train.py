"""
train.py - entrainement du GPT char-level (local, Colab ou Kaggle).

Exemples :
    python src/train.py --config configs/base.json --out runs/base
    python src/train.py --config configs/base.json --n_head 2 --out runs/heads_2   # ablation
    python src/train.py --out runs/base --resume runs/base/ckpt_last.pt            # reprise

Sorties dans --out :
    ckpt_last.pt    dernier etat (modele + optimizer + iteration) -> pour reprendre
    ckpt_best.pt    meilleur modele selon la val loss
    log.csv         iter, train_loss, val_loss, lr, elapsed_s
    config.json     hyperparametres du run
    result.json     params, val/test loss et perplexite finales
    samples.txt     textes generes (analyse qualitative)
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import GPT, GPTConfig  # noqa: E402

DEFAULTS = dict(
    n_layer=6, n_head=6, n_embd=192, block_size=256, dropout=0.1,
    batch_size=64, max_iters=5000, lr=1e-3, min_lr=1e-4, warmup_iters=100,
    weight_decay=0.1, grad_clip=1.0, eval_interval=250, eval_iters=50, seed=1337,
)


# ------------------------------------------------------------------ donnees
def load_bin(path):
    return torch.from_numpy(np.fromfile(path, dtype=np.uint8).astype(np.int64))


def get_batch(data, block_size, batch_size, device):
    """x = [i : i+T], y = [i+1 : i+T+1] : la cible est le caractere suivant."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, datas, cfg, device, amp):
    model.eval()
    out = {}
    for name, data in datas.items():
        losses = torch.zeros(cfg["eval_iters"])
        for k in range(cfg["eval_iters"]):
            x, y = get_batch(data, cfg["block_size"], cfg["batch_size"], device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


@torch.no_grad()
def full_split_loss(model, data, block_size, device, amp, batch=64):
    """Loss exacte sur TOUT le split (fenetres non chevauchantes de block_size).
    Legerement pessimiste : le debut de chaque fenetre a peu de contexte."""
    model.eval()
    n = (len(data) - 1) // block_size
    xs = data[:n * block_size].view(n, block_size)
    ys = data[1:n * block_size + 1].view(n, block_size)
    total, count = 0.0, 0
    for i in range(0, n, batch):
        x, y = xs[i:i + batch].to(device), ys[i:i + batch].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits, _ = model(x)
        total += F.cross_entropy(logits.float().view(-1, logits.size(-1)),
                                 y.view(-1), reduction="sum").item()
        count += y.numel()
    model.train()
    return total / count


def get_lr(it, cfg):
    """Warmup lineaire puis cosine decay jusqu'a min_lr."""
    if it < cfg["warmup_iters"]:
        return cfg["lr"] * (it + 1) / cfg["warmup_iters"]
    if it >= cfg["max_iters"]:
        return cfg["min_lr"]
    ratio = (it - cfg["warmup_iters"]) / max(1, cfg["max_iters"] - cfg["warmup_iters"])
    return cfg["min_lr"] + 0.5 * (1 + math.cos(math.pi * ratio)) * (cfg["lr"] - cfg["min_lr"])


def save_ckpt(path, model, opt, it, best_val, cfg):
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "iter": it, "best_val": best_val, "cfg": cfg}, path)


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="fichier JSON d'hyperparametres")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="runs/base")
    ap.add_argument("--resume", default=None, help="chemin vers ckpt_last.pt")
    ap.add_argument("--device", default=None)
    for k, v in DEFAULTS.items():                      # overrides en ligne de commande
        ap.add_argument(f"--{k}", type=type(v), default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda"                        # fp16 sur GPU (T4)

    # --- hyperparametres : defaults < config.json < CLI (ou checkpoint si reprise)
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        cfg = dict(ckpt["cfg"])
        if args.max_iters is not None:                 # permet de rallonger le run
            cfg["max_iters"] = args.max_iters
    else:
        cfg = dict(DEFAULTS)
        if args.config:
            cfg.update(json.loads(Path(args.config).read_text()))
        for k in DEFAULTS:
            if getattr(args, k) is not None:
                cfg[k] = getattr(args, k)

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    data_dir = Path(args.data_dir)
    tok = json.loads((data_dir / "tokenizer.json").read_text())
    train_d = load_bin(data_dir / "train.bin")
    val_d = load_bin(data_dir / "val.bin")
    test_d = load_bin(data_dir / "test.bin")

    gcfg = GPTConfig(vocab_size=len(tok["vocab"]), block_size=cfg["block_size"],
                     n_layer=cfg["n_layer"], n_head=cfg["n_head"],
                     n_embd=cfg["n_embd"], dropout=cfg["dropout"])
    model = GPT(gcfg).to(device)

    # weight decay seulement sur les matrices (pas biais / LayerNorm)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg["weight_decay"]},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg["lr"], betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    it, best_val = 0, float("inf")
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        it, best_val = ckpt["iter"], ckpt["best_val"]
        print(f"Reprise a l'iteration {it} (best_val={best_val:.4f})")

    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"device={device} | params={model.num_params()/1e6:.2f}M | "
          f"train={len(train_d):,} val={len(val_d):,} test={len(test_d):,}")

    log_path = out / "log.csv"
    new_log = not (ckpt is not None and log_path.exists())
    log_f = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["iter", "train_loss", "val_loss", "lr", "elapsed_s"])

    t0 = time.time()
    first = True
    model.train()
    while True:
        lr = get_lr(it, cfg)
        for g in opt.param_groups:
            g["lr"] = lr

        if (it % cfg["eval_interval"] == 0 or it == cfg["max_iters"]) and not (first and ckpt):
            l = estimate_loss(model, {"train": train_d, "val": val_d}, cfg, device, amp)
            log.writerow([it, f"{l['train']:.4f}", f"{l['val']:.4f}", f"{lr:.6f}",
                          f"{time.time()-t0:.1f}"])
            log_f.flush()
            print(f"iter {it:5d} | train {l['train']:.4f} | val {l['val']:.4f} | "
                  f"ppl_val {math.exp(l['val']):.3f} | lr {lr:.2e} | {time.time()-t0:.0f}s")
            if l["val"] < best_val:
                best_val = l["val"]
                save_ckpt(out / "ckpt_best.pt", model, opt, it, best_val, cfg)
            save_ckpt(out / "ckpt_last.pt", model, opt, it, best_val, cfg)
        first = False

        if it >= cfg["max_iters"]:
            break

        x, y = get_batch(train_d, cfg["block_size"], cfg["batch_size"], device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        scaler.step(opt)
        scaler.update()
        it += 1
    log_f.close()

    # ---------------- evaluation finale avec le MEILLEUR checkpoint
    best = torch.load(out / "ckpt_best.pt", map_location=device)
    model.load_state_dict(best["model"])
    val_loss = full_split_loss(model, val_d, cfg["block_size"], device, amp)
    test_loss = full_split_loss(model, test_d, cfg["block_size"], device, amp)
    result = dict(params=model.num_params(), best_iter=best["iter"],
                  val_loss=val_loss, val_ppl=math.exp(val_loss),
                  test_loss=test_loss, test_ppl=math.exp(test_loss),
                  train_time_s=round(time.time() - t0, 1), cfg=cfg)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(f"\nFINAL | params {result['params']/1e6:.2f}M | "
          f"val PPL {result['val_ppl']:.3f} | test PPL {result['test_ppl']:.3f}")

    # ---------------- generation (analyse qualitative)
    stoi, itos = tok["stoi"], {i: c for c, i in tok["stoi"].items()}
    samples = []
    for prompt in ["def ", "import os\n\n", "class "]:
        idx = torch.tensor([[stoi[c] for c in prompt]], device=device)
        gen = model.generate(idx, 400, temperature=0.8, top_k=20)[0].tolist()
        samples.append("=" * 60 + f"\nPROMPT: {prompt!r}\n" + "=" * 60 + "\n"
                       + "".join(itos[i] for i in gen))
    (out / "samples.txt").write_text("\n\n".join(samples), encoding="utf-8")
    print(f"Echantillons -> {out/'samples.txt'}")


if __name__ == "__main__":
    main()
