#!/usr/bin/env python3
"""Реплика пайплайна тренера: те же окна (docs+sep=1), тот же loss_fn_seg (NSEG=4),
тот же ckpt, но в eval-окружении пробы. Если CE ~0.4 — лог тренера врёт; если ~0.001 — врёт проба."""
import glob, json, zipfile
import numpy as np
import mlx.core as mx
import mlx.nn as nn

T3P = "/Users/roman/проекты/t3"
CKPT = sorted(glob.glob(f"{T3P}/checkpoints/t3_prod/resume_*.npz"),
              key=lambda p: __import__("os").path.getmtime(p))[-1]
CTX, MICROBS, NSEG = 4096, 2, 4
V, DIM, LAYERS, HEADS, KVH, DFF = 120000, 2560, 38, 20, 4, 7168

class T3Linear(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.latent = mx.zeros((d_in, d_out))
    def __call__(self, x):
        # точная копия пути тренера: fp16 сначала, alpha из fp16
        w = self.latent.astype(mx.float16)
        alpha = mx.mean(mx.abs(w), axis=0, keepdims=True)
        w_q = alpha * mx.clip(mx.round(w / alpha), -1, 1)
        w_used = w + mx.stop_gradient(w_q - w)
        return x @ w_used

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
print("модель загружена", flush=True)

# реплика ShardsData.batch (без fetch-полосы: share 0.02 даёт ~2% вклад)
import random
rng = random.Random(20261116)
shards = sorted(glob.glob(f"{T3P}/data/shards/shard_*.u32"))
def batch(n, ctx):
    out = []
    while len(out) < n:
        sh = rng.choice(shards)
        meta = json.load(open(sh[:-4] + ".json"))["docs"]
        arr = np.memmap(sh, dtype=np.uint32, mode="r")
        ids = []
        while len(ids) < ctx and meta:
            d = meta[rng.randrange(len(meta))]
            ids.append(arr[d["start"]: d["start"] + d["len"]])
            ids.append(np.array([1], dtype=np.uint32))
        ids = np.concatenate(ids)[:ctx]
        out.append(np.pad(ids, (0, ctx - len(ids))))
    return mx.array(np.stack(out).astype("int32"))

def loss_fn_seg(m, ids):
    h = m(ids)
    tgt = ids[:, 1:]
    T = h.shape[1] - 1
    step = (T + NSEG - 1) // NSEG
    nll, cnt = 0.0, 0
    for st in range(0, T, step):
        e = min(st + step, T)
        lg = (h[:, st:e + 1, :] @ mx.transpose(m.embed.weight)).astype(mx.float32)
        lp = mx.logsumexp(lg[:, :-1, :], axis=-1) - mx.take_along_axis(
            lg[:, :-1, :], tgt[:, st:e][:, :, None], axis=2).squeeze(2)
        nll = nll + lp.sum(); cnt += lp.size
    return nll / cnt

for mb in range(4):
    ids = batch(MICROBS, CTX)
    print(f"микробатч {mb}: loss {float(loss_fn_seg(model, ids)):.4f}", flush=True)
