#!/usr/bin/env python3
"""Трейс токена по слоям Т-3 из чекпоинта.
Захват: ||h|| после каждого слоя; в зоне лупа 8..30 — состояние после каждого прохода
(сходимость итераций: cos(h_i, h_{i+1}), Δ||h||). Финал: ближайшие к состоянию токена эмбеддинги.
Запуск: python probe_token.py ["текст с целевым словом"] [позиция]
ВАЖНО: веса сейчас НЕ адаптированы под луп (адаптация на 96% WSD) — это базовая линия."""
import sys, glob
import numpy as np
import mlx.core as mx
import mlx.nn as nn

T3P = "/Users/roman/проекты/t3"
CKPT = sorted(glob.glob(f"{T3P}/checkpoints/t3_prod/resume_*.npz"),
              key=lambda p: __import__("os").path.getmtime(p))[-1]
if len(sys.argv) > 1 and sys.argv[1] != "-":
    TEXT = sys.argv[1]
else:
    with open(f"{T3P}/data/corpus/zzz2_ru_classics.txt", encoding="utf-8") as _f:
        TEXT = " ".join(_f.read(1200).split())[:400]
POS_HINT = sys.argv[2] if len(sys.argv) > 2 else None
V, DIM, LAYERS, HEADS, KVH, DFF = 120000, 2560, 38, 20, 4, 7168

class T3Linear(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.latent = mx.zeros((d_in, d_out))
    def __call__(self, x):
        al = mx.mean(mx.abs(self.latent), axis=0, keepdims=True)
        w = (al * mx.clip(mx.round(self.latent / al), -1, 1)).astype(mx.float16)
        return x @ w

class RoPE(nn.Module):
    def __init__(self, dim, base=10000.0):
        super().__init__()
        self.dim, self.base = dim, base
    def __call__(self, x):
        B, T, H, D = x.shape
        half = D // 2
        inv = (1.0 / self.base) ** (mx.arange(half) / half)
        ang = mx.arange(T)[:, None] * inv[None, :]
        cos = mx.cos(ang)[None, :, None, :]
        sin = mx.sin(ang)[None, :, None, :]
        x1, x2 = x[..., :half], x[..., half:]
        return mx.concatenate([x1 * cos - x2 * sin,
                               x1 * sin + x2 * cos], axis=-1)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.RMSNorm(DIM); self.ln2 = nn.RMSNorm(DIM)
        hd = DIM // HEADS
        self.qkv = T3Linear(DIM, (HEADS + 2 * KVH) * hd)
        self.proj = T3Linear(DIM, DIM)
        self.gate = T3Linear(DIM, DFF); self.up = T3Linear(DIM, DFF)
        self.down = T3Linear(DFF, DIM)
        self.rope = RoPE(hd); self.hd = hd
    def __call__(self, x):
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(*x.shape[:2], -1, self.hd)
        q = qkv[:, :, :HEADS]; k = qkv[:, :, HEADS:HEADS + KVH]; v = qkv[:, :, HEADS + KVH:]
        q, k = self.rope(q), self.rope(k)
        k = mx.repeat(k, HEADS // KVH, axis=2); v = mx.repeat(v, HEADS // KVH, axis=2)
        att = mx.fast.scaled_dot_product_attention(q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3),
                                                   v.transpose(0, 2, 1, 3), scale=self.hd ** -0.5)
        att = att.transpose(0, 2, 1, 3).reshape(*x.shape[:2], -1)
        x = x + self.proj(att)
        h2 = self.ln2(x)
        return x + self.down(nn.silu(self.gate(h2)) * self.up(h2))

class T3(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, DIM)
        self.blocks = [Block() for _ in range(LAYERS)]
        self.lnf = nn.RMSNorm(DIM)

print(f"чекпоинт: {CKPT}", flush=True)
import zipfile, re
from tokenizers import Tokenizer
tokz = Tokenizer.from_file(f"{T3P}/tokenizers/bpe_117k/tokenizer.json")
enc = tokz.encode(TEXT)
ids = mx.array([enc.ids])
print(f"токены: {enc.tokens}")
pos = enc.tokens.index(POS_HINT) if POS_HINT else len(enc.tokens) // 2
print(f"трассируем позицию {pos}: токен '{enc.tokens[pos]}'")

model = T3()
z2 = zipfile.ZipFile(CKPT)
for n in z2.namelist():
    if not n.startswith("w|"): continue
    parts = n[2:-4].split(".")
    arr = mx.array(np.load(z2.open(n)).astype(np.float32))
    if parts[0] == "embed":
        model.embed.weight = arr; continue
    if parts[0] == "lnf":
        model.lnf.weight = arr; continue
    if parts[0] != "blocks": continue
    b = model.blocks[int(parts[1])]
    sub = ".".join(parts[2:])
    if sub.startswith("ln1") or sub.startswith("ln2"):
        setattr(b, "ln1" if sub.startswith("ln1") else "ln2",
                nn.RMSNorm(DIM)); getattr(b, "ln1" if sub.startswith("ln1") else "ln2").weight = arr; continue
    tgt = sub[2:] if sub.startswith("b.") else sub   # CK-обёртка: "b.up.latent" -> "up.latent"
    mod = getattr(b, tgt[:-7])          # "qkv.latent" -> модуль qkv
    mod.latent = arr
mx.eval(model.parameters())
print("веса загружены", flush=True)

# прогон с захватом
h = model.embed(ids)
traces = []
LOOP_Z0, LOOP_Z1, LOOP_P = 8, 30, 3
for i, b in enumerate(model.blocks):
    passes = LOOP_P if (LOOP_P > 1 and LOOP_Z0 <= i < LOOP_Z1) else 1
    iters = []
    for p in range(passes):
        h = b(h)
        hp = np.asarray(h[0, pos], dtype=np.float32)
        iters.append(hp)
    traces.append(iters)
mx.eval(h)
final = np.asarray(model.lnf(h)[0, pos], dtype=np.float32)

def nm(x): return float(np.linalg.norm(x))
print("\n=== ТРЕЙС ТОКЕНА ПО СЛОЯМ ===")
print(f"{'слой':>4} {'||h||':>8} {'Δnorm%':>8}" + ("  || проход 2->3: cos | Δnorm%" if True else ""))
prev = None
for i, iters in enumerate(traces):
    n = nm(iters[-1])
    d = (n - prev) / prev * 100 if prev else 0
    extra = ""
    if len(iters) > 1:
        cos23 = float(np.dot(iters[1], iters[2]) / (nm(iters[1]) * nm(iters[2]) + 1e-9))
        dn = (nm(iters[2]) - nm(iters[1])) / nm(iters[1]) * 100
        extra = f"  | loop: cos(2,3)={cos23:.4f} Δ{dn:+.2f}%"
    print(f"{i:4d} {n:8.2f} {d:+8.2f}%{extra}")
    prev = n

emb = np.asarray(model.embed.weight, dtype=np.float32)
sims = emb @ final / (np.linalg.norm(emb, axis=1) * np.linalg.norm(final) + 1e-9)
top = np.argsort(-sims)[:8]
print("\n=== БЛИЖАЙШИЕ ЭМБЕДДИНГИ К ФИНАЛЬНОМУ СОСТОЯНИЮ ТОКЕНА ===")
for t in top:
    print(f"  {sims[t]:.3f}  {tokz.id_to_token(int(t))!r}")
