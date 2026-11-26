#!/usr/bin/env python3
"""Проверка на контекстный коллапс Т-3.
CE на трёх режимах одного шарда: (а) натуральный порядок, (б) токены перемешаны
(контекст уничтожен, распределение то же), (в) равномерный шум по всему словарю.
Если CE(б) ≈ CE(а) << CE(в) — модель игнорирует контекст (коллапс).
Если CE(б) >> CE(а) — модель читает контекст, лосс честный.
"""
import sys, glob, zipfile
import numpy as np
import mlx.core as mx
import mlx.nn as nn

T3P = "/Users/roman/проекты/t3"
CKPT = sorted(glob.glob(f"{T3P}/checkpoints/t3_prod/resume_*.npz"),
              key=lambda p: __import__("os").path.getmtime(p))[-1]
SHARD = sys.argv[1] if len(sys.argv) > 1 else f"{T3P}/data/shards/shard_00010.u32"  # en_lang-полоса
CTX, NWIN = 4096, 24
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
        cos = mx.cos(ang)[None, :, None, :]; sin = mx.sin(ang)[None, :, None, :]
        x1, x2 = x[..., :half], x[..., half:]
        return mx.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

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
    def __call__(self, ids):
        h = self.embed(ids)
        for b in self.blocks: h = b(h)
        return self.lnf(h)

model = T3()
z2 = zipfile.ZipFile(CKPT)
for n in z2.namelist():
    if not n.startswith("w|"): continue
    parts = n[2:-4].split(".")
    arr = mx.array(np.load(z2.open(n)).astype(np.float32))
    if parts[0] == "embed": model.embed.weight = arr; continue
    if parts[0] == "lnf": model.lnf.weight = arr; continue
    if parts[0] != "blocks": continue
    b = model.blocks[int(parts[1])]
    sub = ".".join(parts[2:])
    if sub.startswith("b."): sub = sub[2:]
    if sub.startswith("ln1") or sub.startswith("ln2"):
        getattr(b, "ln1" if sub.startswith("ln1") else "ln2").weight = arr; continue
    getattr(b, sub[:-7]).latent = arr
mx.eval(model.parameters())
print(f"модель из {CKPT.split('/')[-1]}, шард {SHARD.split('/')[-1]}", flush=True)

raw = np.memmap(SHARD, dtype=np.uint32, mode="r")
rng = np.random.RandomState(0)
def ce_of(windows):
    tot, cnt = 0.0, 0
    for w in windows:
        ids = mx.array(w[None, :])
        h = model(ids)
        lg = (h[:, :-1, :] @ mx.transpose(model.embed.weight)).astype(mx.float32)
        ce = mx.logsumexp(lg, -1) - mx.take_along_axis(lg, ids[:, 1:][:, :, None], 2).squeeze(2)
        tot += float(ce.sum()); cnt += ce.size
    return tot / cnt

starts = rng.choice(len(raw) - CTX - 1, NWIN, replace=False)
nat, shuf, noiz = [], [], []
for s in starts:
    w = np.array(raw[s:s + CTX], dtype=np.int64)
    nat.append(w)
    ws = w.copy(); rng.shuffle(ws); shuf.append(ws)
    noiz.append(rng.randint(1000, V, CTX))   # без служебных (<1000)
print(f"CE натуральный порядок: {ce_of(nat):.4f}")
print(f"CE перемешанный:        {ce_of(shuf):.4f}")
print(f"CE равномерный шум:     {ce_of(noiz):.4f}")
