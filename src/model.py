"""
model.py - GPT char-level (style nanoGPT de Karpathy).

Les 8 composants :
  1. Token Embedding            GPT.tok_emb
  2. Positional Embedding       GPT.pos_emb
  3. Self-Attention             CausalSelfAttention (Q, K, V + masque causal)
  4. Multi-Head Attention       CausalSelfAttention (n_head tetes en parallele)
  5. Feed Forward (MLP)         MLP
  6. Layer Normalization        nn.LayerNorm (Pre-LN dans Block + ln_f final)
  7. Residual Connections       x = x + sublayer(x) dans Block
  8. Language Model Head        GPT.lm_head (Linear C -> vocab)

Pour l'interpretabilite (etape 8) :
  - attn.store_att = True      -> attn.last_att contient (B, n_head, T, T)
  - attn.head_mask[h] = 0      -> ablation de la tete h (sa sortie est mise a zero)
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 96
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 192
    dropout: float = 0.1

    def to_dict(self):
        return asdict(self)


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention avec masque causal (composants 3 et 4)."""

    def __init__(self, c: GPTConfig):
        super().__init__()
        assert c.n_embd % c.n_head == 0, "n_embd doit etre divisible par n_head"
        self.n_head = c.n_head
        self.n_embd = c.n_embd
        self.qkv = nn.Linear(c.n_embd, 3 * c.n_embd)   # Q, K, V d'un coup
        self.proj = nn.Linear(c.n_embd, c.n_embd)      # recombine les tetes
        self.attn_drop = nn.Dropout(c.dropout)
        self.resid_drop = nn.Dropout(c.dropout)
        mask = torch.tril(torch.ones(c.block_size, c.block_size))
        self.register_buffer("mask", mask.view(1, 1, c.block_size, c.block_size),
                             persistent=False)
        # 1 = tete active, 0 = tete ablatee (utile pour l'interpretabilite)
        self.register_buffer("head_mask", torch.ones(c.n_head), persistent=False)
        self.store_att = False
        self.last_att = None

    def forward(self, x):
        B, T, C = x.size()
        hs = C // self.n_head
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)   # (B, nh, T, hs)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(hs)     # (B, nh, T, T)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        if self.store_att:
            self.last_att = att.detach()
        y = self.attn_drop(att) @ v                         # (B, nh, T, hs)
        y = y * self.head_mask.view(1, -1, 1, 1).to(y.dtype)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    """Feed Forward Network (composant 5) : C -> 4C -> C."""

    def __init__(self, c: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(c.n_embd, 4 * c.n_embd)
        self.proj = nn.Linear(4 * c.n_embd, c.n_embd)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Bloc Transformer Pre-LN avec connexions residuelles (composants 6 et 7)."""

    def __init__(self, c: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.n_embd)
        self.attn = CausalSelfAttention(c)
        self.ln2 = nn.LayerNorm(c.n_embd)
        self.mlp = MLP(c)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # residuel autour de l'attention
        x = x + self.mlp(self.ln2(x))    # residuel autour du MLP
        return x


class GPT(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.config = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.n_embd)   # composant 1
        self.pos_emb = nn.Embedding(c.block_size, c.n_embd)   # composant 2
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.n_embd)                    # LayerNorm final
        self.lm_head = nn.Linear(c.n_embd, c.vocab_size, bias=False)  # composant 8
        self.lm_head.weight = self.tok_emb.weight             # weight tying (nanoGPT)

        self.apply(self._init_weights)
        # init residuelle "scaled" (GPT-2) pour stabiliser les couches profondes
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.config.block_size, "sequence plus longue que block_size"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))                    # (B, T, vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        self.train(was_training)
        return idx
