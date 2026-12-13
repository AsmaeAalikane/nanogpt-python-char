"""
interpret.py - qu'a appris le modele ? (cartes d'attention, role des tetes, embeddings)

A. Cartes d'attention de TOUTES les couches x tetes sur un extrait de code.
B. Statistiques par tete sur de nombreuses fenetres de validation :
     prev      = masse d'attention sur le caractere precedent       (tete "previous-token")
     first     = masse d'attention sur le 1er caractere de la fenetre (attention sink)
     dist      = distance moyenne attendue |t - s|                  (tete locale vs lointaine)
     entropy   = entropie normalisee (0 = tres focalisee, 1 = uniforme)
     same_char = masse sur des caracteres identiques au courant
C. ABLATION par tete (zero-ablation) : on met a 0 la sortie d'UNE tete (couche l, tete h)
   sans reentrainer, et on mesure la hausse de perplexite sur la validation.
   + ablation d'une COUCHE entiere (toutes ses tetes).
D. Embeddings : similarite cosinus entre caracteres, groupes (lettres, chiffres, ponctuation,
   parentheses...), plus proches voisins, PCA 2D.

Les analyses utilisent la VALIDATION (le test reste reserve a la perplexite finale).
Attention : les poids du token embedding sont partages avec la LM head (weight tying),
donc l'embedding reflete a la fois le role "entree" et le role "sortie" du caractere.

Usage :
    python src/interpret.py --ckpt checkpoints/base_best_weights.pt
    python src/interpret.py --ckpt /kaggle/working/runs/base/ckpt_best.pt --n_windows 300
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import PowerNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import GPT, GPTConfig  # noqa: E402

DEFAULT_TEXT = (
    "def to_bytes(data, encoding='utf-8'):\n"
    "    if isinstance(data, bytes):\n"
    "        return data\n"
    "    return str(data).encode(encoding)\n"
)


# ---------------------------------------------------------------- utilitaires
def load_model(path, vocab_size, device):
    ck = torch.load(path, map_location=device)
    c = ck["cfg"]
    model = GPT(GPTConfig(vocab_size=vocab_size, block_size=c["block_size"],
                          n_layer=c["n_layer"], n_head=c["n_head"],
                          n_embd=c["n_embd"], dropout=0.0)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def get_windows(data, T, n):
    """n fenetres de T caracteres reparties regulierement sur tout le split."""
    total = (len(data) - 1) // T
    idx = np.unique(np.linspace(0, total - 1, min(n, total)).astype(int))
    xs = np.stack([data[i * T:(i + 1) * T] for i in idx]).astype(np.int64)
    ys = np.stack([data[i * T + 1:(i + 1) * T + 1] for i in idx]).astype(np.int64)
    return torch.from_numpy(xs), torch.from_numpy(ys)


@torch.no_grad()
def eval_loss(model, xs, ys, device, bs=32):
    tot, cnt = 0.0, 0
    for i in range(0, len(xs), bs):
        x, y = xs[i:i + bs].to(device), ys[i:i + bs].to(device)
        logits, _ = model(x)
        tot += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                               reduction="sum").item()
        cnt += y.numel()
    return tot / cnt


def set_att_storage(model, flag):
    for b in model.blocks:
        b.attn.store_att = flag
        if not flag:
            b.attn.last_att = None


def show(c):
    return {" ": "·", "\n": "↵"}.get(c, c)


def save_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------ A. cartes d'attention
@torch.no_grad()
def snippet_attention(model, ids, device):
    x = torch.tensor([ids], device=device)
    set_att_storage(model, True)
    model(x)
    att = torch.stack([b.attn.last_att[0] for b in model.blocks]).float().cpu().numpy()
    set_att_storage(model, False)
    return att  # (L, H, T, T)


def plot_attention_grid(att, path):
    L, H = att.shape[:2]
    fig, axes = plt.subplots(L, H, figsize=(1.9 * H, 1.9 * L), squeeze=False)
    for l in range(L):
        for h in range(H):
            ax = axes[l][h]
            ax.imshow(att[l, h], cmap="viridis", norm=PowerNorm(0.5, vmin=0, vmax=1))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"L{l} H{h}", fontsize=7, pad=2)
    fig.suptitle("Cartes d'attention (couche x tete) - lignes = requetes, colonnes = cles", fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def plot_attention_detail(att_lh, chars, title, path):
    T = len(chars)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(att_lh[:T, :T], cmap="viridis", norm=PowerNorm(0.5, vmin=0, vmax=1))
    ax.set_xticks(range(T)); ax.set_yticks(range(T))
    ax.set_xticklabels([show(c) for c in chars], fontsize=5)
    ax.set_yticklabels([show(c) for c in chars], fontsize=5)
    ax.set_xlabel("cle (caractere regarde)"); ax.set_ylabel("requete (caractere courant)")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.04)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ------------------------------------------------------------ B. statistiques par tete
@torch.no_grad()
def head_stats(model, xs, device, bs=16):
    L, H, T = len(model.blocks), model.config.n_head, xs.size(1)
    keys = ("prev", "first", "dist", "entropy", "same_char")
    acc = {k: torch.zeros(L, H) for k in keys}
    t = torch.arange(T, device=device).float()
    dist_mat = (t[:, None] - t[None, :]).clamp(min=0)
    lower = torch.tril(torch.ones(T, T, device=device), diagonal=-1)
    norm = torch.log(t[1:] + 1)                      # entropie maximale a la position t
    set_att_storage(model, True)
    n = 0
    for i in range(0, len(xs), bs):
        x = xs[i:i + bs].to(device)
        model(x)
        same = (x[:, :, None] == x[:, None, :]).float() * lower      # (B,T,T)
        for l, blk in enumerate(model.blocks):
            a = blk.attn.last_att.float()                            # (B,H,T,T)
            prev = torch.diagonal(a, offset=-1, dim1=-2, dim2=-1)    # (B,H,T-1)
            acc["prev"][l] += prev.mean(-1).sum(0).cpu()
            acc["first"][l] += a[:, :, 1:, 0].mean(-1).sum(0).cpu()
            acc["dist"][l] += (a * dist_mat).sum(-1)[:, :, 1:].mean(-1).sum(0).cpu()
            ent = -(a * torch.log(a.clamp_min(1e-12))).sum(-1)[:, :, 1:] / norm
            acc["entropy"][l] += ent.mean(-1).sum(0).cpu()
            acc["same_char"][l] += (a * same[:, None]).sum(-1)[:, :, 1:].mean(-1).sum(0).cpu()
        n += x.size(0)
    set_att_storage(model, False)
    return {k: (v / n).numpy() for k, v in acc.items()}


def annotated_heatmap(ax, M, title, cmap, fmt="{:.2f}"):
    im = ax.imshow(M, cmap=cmap, aspect="auto")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("tete"); ax.set_ylabel("couche")
    ax.set_xticks(range(M.shape[1])); ax.set_yticks(range(M.shape[0]))
    mid = (M.max() + M.min()) / 2
    for l in range(M.shape[0]):
        for h in range(M.shape[1]):
            ax.text(h, l, fmt.format(M[l, h]), ha="center", va="center", fontsize=7,
                    color="white" if M[l, h] > mid else "black")
    plt.colorbar(im, ax=ax, fraction=0.046)


def plot_head_stats(stats, path):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.3))
    annotated_heatmap(axes[0], stats["prev"], "prev-token : attention sur t-1", "Blues")
    annotated_heatmap(axes[1], stats["first"], "attention sink : attention sur le 1er caractere", "Oranges")
    annotated_heatmap(axes[2], stats["dist"], "distance moyenne regardee", "Greens", "{:.1f}")
    annotated_heatmap(axes[3], stats["entropy"], "entropie normalisee (1 = diffuse)", "Purples")
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


# ------------------------------------------------------------ C. ablations
@torch.no_grad()
def ablate_heads(model, xs, ys, device, base_loss):
    L, H = len(model.blocks), model.config.n_head
    rows, M = [], np.zeros((L, H))
    for l in range(L):
        for h in range(H):
            hm = model.blocks[l].attn.head_mask
            hm[h] = 0.0
            loss = eval_loss(model, xs, ys, device)
            hm[h] = 1.0
            M[l, h] = np.exp(loss) - np.exp(base_loss)
            rows.append(dict(layer=l, head=h, ppl=round(float(np.exp(loss)), 4),
                             delta_ppl=round(float(M[l, h]), 4),
                             delta_loss=round(loss - base_loss, 5)))
    return rows, M


@torch.no_grad()
def ablate_layers(model, xs, ys, device, base_loss):
    rows = []
    for l in range(len(model.blocks)):
        hm = model.blocks[l].attn.head_mask
        hm.zero_()
        loss = eval_loss(model, xs, ys, device)
        hm.fill_(1.0)
        rows.append(dict(layer=l, ppl=round(float(np.exp(loss)), 4),
                         delta_ppl=round(float(np.exp(loss) - np.exp(base_loss)), 4)))
    return rows


def plot_ablation(M, layer_rows, base_ppl, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1.3, 1]})
    annotated_heatmap(axes[0], M, f"Ablation d'une tete : hausse de PPL (base = {base_ppl:.3f})",
                      "Reds", "{:.2f}")
    ax = axes[1]
    ax.bar([r["layer"] for r in layer_rows], [r["delta_ppl"] for r in layer_rows], color="#c0392b")
    ax.set_xlabel("couche"); ax.set_ylabel("hausse de PPL")
    ax.set_title("Ablation de TOUTES les tetes d'une couche", fontsize=9)
    ax.set_xticks([r["layer"] for r in layer_rows])
    ax.grid(alpha=.3, axis="y")
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


# ------------------------------------------------------------ D. embeddings
def char_group(c):
    if c.islower(): return "minuscule"
    if c.isupper(): return "MAJUSCULE"
    if c.isdigit(): return "chiffre"
    if c in " \n": return "espace/newline"
    if c in "([{": return "ouvrant ([{"
    if c in ")]}": return "fermant )]}"
    return "ponctuation/operateur"


def embedding_analysis(model, vocab, fig_dir, out_dir):
    W = model.tok_emb.weight.detach().cpu().numpy()
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    S = Wn @ Wn.T
    groups = [char_group(c) for c in vocab]
    order = sorted(range(len(vocab)), key=lambda i: (groups[i], vocab[i]))
    names = sorted(set(groups))

    # heatmap ordonnee par groupe
    fig, ax = plt.subplots(figsize=(9.5, 9))
    im = ax.imshow(S[np.ix_(order, order)], cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(order))); ax.set_yticks(range(len(order)))
    labs = [show(vocab[i]) for i in order]
    ax.set_xticklabels(labs, fontsize=5); ax.set_yticklabels(labs, fontsize=5)
    g_sorted = [groups[i] for i in order]
    for k in range(1, len(order)):
        if g_sorted[k] != g_sorted[k - 1]:
            ax.axhline(k - .5, color="k", lw=.6); ax.axvline(k - .5, color="k", lw=.6)
    ax.set_title("Similarite cosinus entre embeddings de caracteres (groupes separes par des traits)")
    plt.colorbar(im, ax=ax, fraction=0.04)
    plt.tight_layout(); plt.savefig(fig_dir / "embeddings_similarity.png", dpi=150); plt.close()

    # similarite intra / inter groupes
    gi = np.array([names.index(g) for g in groups])
    same_g = gi[:, None] == gi[None, :]
    off = ~np.eye(len(vocab), dtype=bool)
    stats = {"mean_cos_same_group": float(S[same_g & off].mean()),
             "mean_cos_different_group": float(S[~same_g].mean()), "per_group": {}}
    for n in names:
        m = (gi == names.index(n))
        if m.sum() > 1:
            sub = S[np.ix_(m, m)]
            stats["per_group"][n] = float(sub[~np.eye(m.sum(), dtype=bool)].mean())

    # voisins
    sel = ["(", ")", "[", "'", '"', "a", "e", "A", "0", "1", " ", "\n", ":", "=", "_", ","]
    neigh = {}
    for c in sel:
        if c in vocab:
            i = vocab.index(c)
            top = np.argsort(-S[i])
            neigh[c] = [(vocab[j], round(float(S[i, j]), 3)) for j in top if j != i][:4]
    pairs = {}
    for a, b in [("(", ")"), ("[", "]"), ("{", "}"), ("a", "A"), ("0", "1"), ("'", '"'), ("a", "e")]:
        if a in vocab and b in vocab:
            i, j = vocab.index(a), vocab.index(b)
            rank = int((S[i] > S[i, j]).sum())     # nb de caracteres plus proches que b (0 = plus proche)
            pairs[f"{a}{b}"] = {"cos": round(float(S[i, j]), 3), "rang_voisin": rank}
    stats["neighbors"], stats["pairs"] = neigh, pairs

    # PCA 2D
    Wc = W - W.mean(0)
    U, s, _ = np.linalg.svd(Wc, full_matrices=False)
    P = U[:, :2] * s[:2]
    var = (s ** 2 / (s ** 2).sum())[:2]
    colors = dict(zip(names, plt.cm.tab10(np.arange(len(names)))))
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, c in enumerate(vocab):
        ax.scatter(P[i, 0], P[i, 1], color=colors[groups[i]], s=12)
        ax.annotate(show(c), (P[i, 0], P[i, 1]), fontsize=8, xytext=(2, 2), textcoords="offset points")
    for n in names:
        ax.scatter([], [], color=colors[n], label=n)
    ax.legend(fontsize=7)
    ax.set_xlabel(f"PC1 ({var[0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({var[1]*100:.1f}%)")
    ax.set_title("PCA des embeddings de caracteres")
    ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(fig_dir / "embeddings_pca.png", dpi=150); plt.close()
    stats["pca_variance_pc1_pc2"] = [float(v) for v in var]
    return stats


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/base_best_weights.pt")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--n_windows", type=int, default=300)
    ap.add_argument("--text", default=None, help="extrait de code a visualiser")
    ap.add_argument("--out", default="results/interpret")
    ap.add_argument("--fig_dir", default="results/figures")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out, fig_dir = Path(args.out), Path(args.fig_dir)
    out.mkdir(parents=True, exist_ok=True); fig_dir.mkdir(parents=True, exist_ok=True)

    tok = json.loads((Path(args.data_dir) / "tokenizer.json").read_text())
    vocab, stoi = tok["vocab"], tok["stoi"]
    model = load_model(args.ckpt, len(vocab), device)
    L, H, T = len(model.blocks), model.config.n_head, model.config.block_size
    print(f"Modele : {model.num_params()/1e6:.2f}M params, {L} couches x {H} tetes, block_size={T}")

    data = np.fromfile(Path(args.data_dir) / f"{args.split}.bin", dtype=np.uint8)
    xs, ys = get_windows(data, T, args.n_windows)
    print(f"{len(xs)} fenetres de {T} caracteres ({args.split})")
    base_loss = eval_loss(model, xs, ys, device)
    base_ppl = float(np.exp(base_loss))
    print(f"PPL de reference sur ces fenetres : {base_ppl:.4f}")

    # ---- A. cartes d'attention
    text = (args.text or DEFAULT_TEXT)
    text = "".join(c for c in text if c in stoi)[:min(100, T)]
    ids = [stoi[c] for c in text]
    att = snippet_attention(model, ids, device)
    plot_attention_grid(att, fig_dir / "attention_grid.png")

    # ---- B. statistiques par tete
    stats = head_stats(model, xs, device)
    plot_head_stats(stats, fig_dir / "head_stats.png")
    rows = [dict(layer=l, head=h, **{k: round(float(v[l, h]), 4) for k, v in stats.items()})
            for l in range(L) for h in range(H)]
    save_csv(out / "head_stats.csv", rows)

    # ---- C. ablations
    print("Ablation par tete ...")
    head_rows, M = ablate_heads(model, xs, ys, device, base_loss)
    layer_rows = ablate_layers(model, xs, ys, device, base_loss)
    save_csv(out / "ablation_heads.csv", head_rows)
    save_csv(out / "ablation_layers.csv", layer_rows)
    plot_ablation(M, layer_rows, base_ppl, fig_dir / "ablation_heads.png")

    # cartes detaillees : tete prev-token, tete sink, tete la plus critique
    def argmax2(A):
        l, h = np.unravel_index(np.argmax(A), A.shape)
        return int(l), int(h)
    picks = {"prev_token": argmax2(stats["prev"]), "sink": argmax2(stats["first"]),
             "critique": argmax2(M)}
    done = set()
    for name, (l, h) in picks.items():
        if (l, h) in done:
            continue
        done.add((l, h))
        plot_attention_detail(att[l, h], text, f"Couche {l}, tete {h}  ({name})",
                              fig_dir / f"attn_detail_L{l}_H{h}.png")

    # ---- D. embeddings
    emb = embedding_analysis(model, vocab, fig_dir, out)

    # ---- resume
    order = np.dstack(np.unravel_index(np.argsort(-M.ravel()), M.shape))[0]
    summary = dict(
        params=model.num_params(), split=args.split, n_windows=int(len(xs)), base_ppl=base_ppl,
        top5_critical_heads=[dict(layer=int(l), head=int(h), delta_ppl=round(float(M[l, h]), 3))
                             for l, h in order[:5]],
        least_critical_heads=[dict(layer=int(l), head=int(h), delta_ppl=round(float(M[l, h]), 4))
                              for l, h in order[::-1][:5]],
        best_prev_token_head=dict(zip(("layer", "head"), picks["prev_token"]),
                                  score=round(float(stats["prev"][picks["prev_token"]]), 3)),
        best_sink_head=dict(zip(("layer", "head"), picks["sink"]),
                            score=round(float(stats["first"][picks["sink"]]), 3)),
        layer_ablation=layer_rows, embeddings=emb)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print("\n=== Heads les plus critiques (ablation, hausse de PPL) ===")
    for r in summary["top5_critical_heads"]:
        print(f"  L{r['layer']} H{r['head']} : +{r['delta_ppl']}")
    print("=== Heads les moins critiques ===")
    for r in summary["least_critical_heads"]:
        print(f"  L{r['layer']} H{r['head']} : {r['delta_ppl']:+}")
    print("=== Ablation d'une couche entiere ===")
    for r in layer_rows:
        print(f"  couche {r['layer']} : PPL {r['ppl']} (+{r['delta_ppl']})")
    print(f"\nMeilleure tete previous-token : {summary['best_prev_token_head']}")
    print(f"Meilleure tete attention-sink : {summary['best_sink_head']}")
    print(f"Embeddings : cos moyen meme groupe = {emb['mean_cos_same_group']:.3f} | "
          f"groupes differents = {emb['mean_cos_different_group']:.3f}")
    print(f"Paires : {emb['pairs']}")
    print(f"\nFichiers -> {out}/ et {fig_dir}/")


if __name__ == "__main__":
    main()
