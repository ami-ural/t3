#!/usr/bin/env python3
"""Б5.1: gist_qa.py — прокси-эксперимент гист-памяти (вердикт для Т-250, 27.11).
Задача: LM с памятью. ctx(192) + mem(320) -> target(96).
  A (raw): CE(target | ctx, сырой mem) — база.
  B (gist): mem один раз прогоняется через тело; скрытые состояния сегментно
            усредняются в G=16 гист-векторов (+обучаемая проекция), далее
            CE(target | ctx, гисты) — AutoCompressor-стиль, всё дифференцируемо.
Вердикт 'рабочая тема': eval_CE_B - eval_CE_A мало (<= ~0.3 нат) при сжатии x20.
Запуск: python gist_qa.py --arm raw|gist --steps 250; сводка: gist_verdict.py
(или вручную: сравнить events двух прогонов)."""
import argparse, json, math, os, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as opt
import mlx.utils as mxu

T3 = os.path.expanduser("~/проекты/t3")
DIM, LAYERS, HEADS, KVH, DFF, V = 1024, 12, 8, 2, 2816, 120000
CTX_N, Q_N, MEM_N, TGT_N, G = 160, 32, 320, 96, 16
CTX_N = 160
p = argparse.ArgumentParser()
p.add_argument("--arm", choices=["raw", "gist"], required=True)
p.add_argument("--steps", type=int, default=400)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--outdir", default=None)
a = p.parse_args()
OUT = a.outdir or f"{T3}/checkpoints/gist_{a.arm}"
os.makedirs(OUT, exist_ok=True)
EV = open(f"{OUT}/events.jsonl", "a", buffering=1)
def log(e):
    e = dict(e); e["wall"] = time.strftime("%F %T")
    EV.write(json.dumps(e, ensure_ascii=False) + "\n")

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.RMSNorm(DIM); self.ln2 = nn.RMSNorm(DIM)
        hd = DIM // HEADS
        self.qkv = nn.Linear(DIM, (HEADS + 2 * KVH) * hd, bias=False)
        self.proj = nn.Linear(DIM, DIM, bias=False)
        self.gate = nn.Linear(DIM, DFF, bias=False)
        self.up = nn.Linear(DIM, DFF, bias=False)
        self.down = nn.Linear(DFF, DIM, bias=False)
        self.hd = hd
    def __call__(self, x):
        B, T, _ = x.shape
        inv = (1.0 / 10000.0) ** (mx.arange(self.hd // 2) / (self.hd // 2))
        ang = mx.arange(T)[:, None] * inv[None, :]
        cos, sin = mx.cos(ang)[None, :, None, :], mx.sin(ang)[None, :, None, :]
        def rope(t):
            h = self.hd // 2
            t1, t2 = t[..., :h], t[..., h:]
            return mx.concatenate([t1 * cos - t2 * sin, t1 * sin + t2 * cos], axis=-1)
        qkv = self.qkv(self.ln1(x)).reshape(B, T, HEADS + 2 * KVH, self.hd)
        q, k, v = qkv[:, :, :HEADS], qkv[:, :, HEADS:HEADS + KVH], qkv[:, :, HEADS + KVH:]
        q, k = rope(q), rope(k)
        k = mx.repeat(k, HEADS // KVH, axis=2); v = mx.repeat(v, HEADS // KVH, axis=2)
        m = mx.where(mx.tril(mx.ones((T, T))), 0.0, -mx.inf)[None, None]
        att = mx.fast.scaled_dot_product_attention(q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3),
                                                   v.transpose(0, 2, 1, 3), scale=self.hd ** -0.5, mask=m)
        x = x + self.proj(att.transpose(0, 2, 1, 3).reshape(B, T, -1))
        h2 = self.ln2(x)
        return x + self.down(nn.silu(self.gate(h2)) * self.up(h2))

class Proxy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, DIM)
        self.blocks = [Block() for _ in range(LAYERS)]
        self.lnf = nn.RMSNorm(DIM)
        self.gproj = nn.Linear(DIM, DIM, bias=False)      # адаптация гист-векторов
        self.gate_g = mx.zeros((1,))                       # баланс сырой/гист (обучаемый)
    def trunk(self, h):                                    # общее тело (по эмбеддингам или векторам)
        for b in self.blocks: h = b(h)
        return self.lnf(h)
    def __call__(self, ids):
        return self.trunk(self.embed(ids))

def make_gists(model, mem_emb):
    """mem_emb (B, MEM_N, DIM) -> (B, G, DIM): тело + сегментное усреднение + проекция."""
    H = model.trunk(mem_emb)                               # (B, MEM_N, DIM)
    seg = MEM_N // G
    g = H.reshape(a.bs, G, seg, DIM).mean(axis=2)          # (B, G, DIM)
    return model.gproj(g)

def loss_arm(model, ctx_ids, q_ids, mem_ids, tgt_ids):
    ctx_e = model.embed(ctx_ids)                           # (B, CTX, DIM)
    tgt_e = model.embed(tgt_ids)
    q_e = model.embed(q_ids)                               # "вопрос" между ctx и памятью
    if a.arm == "raw":
        mem_e = model.embed(mem_ids)
        inp = mx.concatenate([ctx_e, q_e, mem_e, tgt_e], axis=1)
        cut = CTX_N + Q_N + MEM_N
    else:
        g = make_gists(model, model.embed(mem_ids))
        inp = mx.concatenate([ctx_e, q_e, g, tgt_e], axis=1)
        cut = CTX_N + Q_N + G
    h = model.trunk(inp)
    lg = (h[:, cut - 1:-1, :] @ mx.transpose(model.embed.weight)).astype(mx.float32)
    ce = mx.logsumexp(lg, -1) - mx.take_along_axis(lg, tgt_ids[:, :, None], 2).squeeze(2)
    return ce.mean()

# данные: окна из книжных шардов
import glob as _g
shards = sorted(_g.glob(f"{T3}/data/shards/shard_*.u32"))
rng = np.random.RandomState(42)
def batch(n):
    ctx, q, mem, tgt = [], [], [], []
    for _ in range(n):
        sh = shards[rng.randint(0, len(shards))]
        arr = np.memmap(sh, dtype=np.uint32, mode="r")
        s = rng.randint(0, max(1, arr.size - 700))
        w = np.array(arr[s:s + 610], dtype=np.int32)
        ctx.append(w[:CTX_N]); q.append(w[CTX_N:CTX_N + Q_N])
        mem.append(w[CTX_N + Q_N:CTX_N + Q_N + MEM_N]); tgt.append(w[CTX_N + Q_N + MEM_N:CTX_N + Q_N + MEM_N + TGT_N])
    return (mx.array(np.stack(ctx)), mx.array(np.stack(q)), mx.array(np.stack(mem)), mx.array(np.stack(tgt)))
    return (mx.array(np.stack(ctx)), mx.array(np.stack(mem)), mx.array(np.stack(tgt)))

model = Proxy()
mx.random.seed(7)
optimizer = opt.AdamW(learning_rate=a.lr)
state = [model, optimizer.state, optimizer.init(model.parameters())]
mx.eval([p for _, p in mxu.tree_flatten(model.parameters())])
log({"event": "start", "arm": a.arm, "steps": a.steps, "bs": a.bs, "lr": a.lr})

def step(params, ctx, q, mem, tgt, _m=model):
    _m.update(params)
    l = loss_arm(_m, ctx, q, mem, tgt)
    return l

lag = mx.value_and_grad(step)
t0 = time.time()
for i in range(1, a.steps + 1):
    ctx, q, mem, tgt = batch(a.bs)
    loss, grads = lag(model.parameters(), ctx, q, mem, tgt)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state)
    if i % 25 == 0:
        log({"event": "train", "step": i, "loss": round(float(loss), 4),
             "sec": round(time.time() - t0, 1)})
        print(f"[{a.arm}] {i}/{a.steps} loss {float(loss):.4f}", flush=True)
# eval на свежих окнах
ev = []
for _ in range(25):
    ctx, q, mem, tgt = batch(a.bs)
    ev.append(float(loss_arm(model, ctx, q, mem, tgt)))
log({"event": "eval", "ce": round(float(np.mean(ev)), 4), "n": len(ev) * a.bs})
print(f"EVAL {a.arm}: CE {np.mean(ev):.4f} (n={len(ev)*a.bs})", flush=True)
