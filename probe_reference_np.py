#!/usr/bin/env python3
# probe_reference_np.py — честный f64-референс однопроходного Т-3 по ternary_export.npz.
# Зеркалит семантику delta_lab.KVSession (prefill-путь): rotate-half RoPE, blocked GQA,
# softmax f32, silu(g)*u, RMSNorm eps=1e-5. Только numpy, никакого MLX/ggml.
import json, os, sys
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
CKPT = f"{BASE}/checkpoints/t3_v2"
NL = int(os.environ.get("T3_NL", "38"))
IDS = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1, 26623, 58228, 69870, 476, 275, 272, 278]

z = dict(np.load(f"{CKPT}/ternary_export.npz").items())
def W(k):
    cand = [k]
    if k.startswith("blocks."):
        p = k.split(".")
        cand.append(".".join([p[0], p[1], "b"] + p[2:]))
    for c in cand:
        if "w|" + c in z:
            return z["w|" + c].astype(np.float64)
    raise KeyError(k)

D, H, KVH, HD, FF = 2560, 20, 4, 128, 7168
EPS = 1e-5

def rms(x, w):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + EPS) * w

def rope(x):                     # x [T, Hh, HD] -> rotate-half, pos 0..T-1
    T = x.shape[0]
    half = HD // 2
    inv = (1.0 / 10000.0) ** (np.arange(half) / half)
    ang = np.arange(T)[:, None] * inv[None, :]
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

emb = W("embed.weight")          # [V, D]
h = emb[IDS]                     # [T, D] f64
T = len(IDS)
rep = H // KVH
mask = np.where(np.tril(np.ones((T, T))), 0.0, -np.inf)[None]

for b in range(NL):
    pre = f"blocks.{b}"
    x = rms(h, W(f"{pre}.ln1.weight"))
    qkv = x @ W(f"{pre}.qkv.latent")                        # [T, 3584]
    q = rope(qkv[:, : D].reshape(T, H, HD))
    k = rope(qkv[:, D: D + KVH * HD].reshape(T, KVH, HD))
    v = qkv[:, D + KVH * HD:].reshape(T, KVH, HD)
    k = np.repeat(k, rep, axis=1)                           # blocked [T, H, HD]
    v = np.repeat(v, rep, axis=1)
    # sdpa per голову, softmax f32 (здесь всё f64 — суррогат точности)
    att = np.empty_like(q)
    for hd in range(H):
        sc = (q[:, hd] @ k[:, hd].T) * HD ** -0.5 + mask[0][:, :]
        sc = sc - sc.max(axis=-1, keepdims=True)
        e = np.exp(sc); w = e / e.sum(axis=-1, keepdims=True)
        att[:, hd] = w @ v[:, hd]
    h = h + att.reshape(T, D) @ W(f"{pre}.proj.latent")
    x2 = rms(h, W(f"{pre}.ln2.weight"))
    g = x2 @ W(f"{pre}.gate.latent")
    u = x2 @ W(f"{pre}.up.latent")
    h = h + (g / (1 + np.exp(-g))) * u @ W(f"{pre}.down.latent")

h = rms(h, W("lnf.weight"))
lg = h[-1] @ emb.T               # tied head
np.save("/tmp/t3_logits_ref.npy", lg.astype(np.float32))
top = np.argpartition(-lg, 5)[:5]; top = top[np.argsort(-lg[top])]
print(f"ref f64: NL={NL} T={T} vocab {lg.size}")
for i in top:
    print(f"  {i}  {lg[i]:.4f}")
