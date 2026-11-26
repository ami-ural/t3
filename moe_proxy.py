#!/usr/bin/env python3
"""MoE-прокси A/B: dense 12x1024 vs E=8 top-2 (d_ff_e=352). Критерий — рассуждение.
Оговорка: dense-compute MoE (все эксперты на GPU, top-2-взвешивание) — прокси валидирует
КАЧЕСТВО и СТАБИЛЬНОСТЬ роутинга, не wall-clock. Запуск: --arm dense|moe --steps 300."""
import argparse, json, math, os, random, signal, sys, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils as mxu

p = argparse.ArgumentParser()
p.add_argument("--arm", choices=["dense", "moe"], required=True)
p.add_argument("--steps", type=int, default=300)
p.add_argument("--outdir", required=True)
p.add_argument("--microbs", type=int, default=2)
p.add_argument("--nacc", type=int, default=8)
p.add_argument("--muon-lr", type=float, default=0.02)
p.add_argument("--aux", type=float, default=0.01)
p.add_argument("--ctx", type=int, default=4096)
a = p.parse_args()

DIM, LAYERS, HEADS, KVH, DFF, V = 1024, 12, 8, 2, 2816, 120000
CTX = a.ctx
E, TOPK, DFE = 8, 2, 352
os.makedirs(a.outdir, exist_ok=True)
COLLECT = {"on": False}
EV = open(f"{a.outdir}/events.jsonl", "a", buffering=1)
def log(e):
    e = dict(e); e["wall"] = time.strftime("%F %T")
    EV.write(json.dumps(e, ensure_ascii=False) + "\n")

class Lin(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        s = math.sqrt(2.0 / d_in)
        self.latent = mx.random.normal((d_in, d_out)) * s
    def __call__(self, x):
        w = self.latent.astype(mx.float16)
        al = mx.mean(mx.abs(w), axis=0, keepdims=True)
        wq = al * mx.clip(mx.round(w / al), -1, 1)
        return x @ (w + mx.stop_gradient(wq - w))

class MoEFFN(nn.Module):
    """E экспертов одним батчем: wg/wu/wd (E, in, out) 3D-латенты, тернар-проекция
    per-expert, роутер top-2. Эксперты на AdamW (Muon только на 2D в прокси)."""
    def __init__(self):
        super().__init__()
        s = math.sqrt(2.0 / DIM)
        self.wg = mx.random.normal((E, DIM, DFE)) * s
        self.wu = mx.random.normal((E, DIM, DFE)) * s
        self.wd = mx.random.normal((E, DFE, DIM)) * s
        self.router = nn.Linear(DIM, E, bias=False)
    @staticmethod
    def _tq(w):
        wt = w.astype(mx.float16)
        al = mx.mean(mx.abs(wt), axis=1, keepdims=True)          # (E,1,out)
        wq = al * mx.clip(mx.round(wt / al), -1, 1)
        return wt + mx.stop_gradient(wq - wt)
    def __call__(self, x):
        g = mx.softmax(self.router(x).astype(mx.float32), axis=-1)          # (B,T,E)
        gi = mx.argsort(g, axis=-1)[..., E - TOPK:]                         # (B,T,2)
        ar = mx.arange(E)
        mask = (gi[..., 0:1] == ar) | (gi[..., 1:2] == ar)                  # (B,T,E)
        w = mx.where(mask, g, 0.0)
        w = w / (w.sum(axis=-1, keepdims=True) + 1e-9)
        wg, wu, wd = self._tq(self.wg), self._tq(self.wu), self._tq(self.wd)
        B, T, C = x.shape
        xb = mx.broadcast_to(mx.transpose(x.reshape(B * T, C))[None], (E, C, B * T))  # (E,C,BT)
        yg = mx.matmul(mx.swapaxes(wg, 1, 2), xb)                             # (E,DFE,BT)
        yu = mx.matmul(mx.swapaxes(wu, 1, 2), xb)
        act = nn.silu(yg) * yu
        oe = mx.matmul(mx.swapaxes(wd, 1, 2), act)                            # (E,C,BT)
        wm = mx.transpose(w.reshape(B * T, E))[:, None, :]                # (E,1,BT)
        out = (oe * wm).sum(axis=0)                                           # (C,BT)
        out = mx.transpose(out).reshape(B, T, C)
        f = mx.stop_gradient(mask).astype(mx.float32).mean(axis=(0, 1))
        P = mx.stop_gradient(g).mean(axis=(0, 1))
        object.__setattr__(self, "aux", (float(E) * (f * P).sum()).astype(mx.float32))  # мимо регистрации параметров
        if COLLECT["on"]:
            self.stats = {"dead": float((f == 0).sum()), "fmax": float(f.max()),
                          "fmin": float(f.min())}
        else:
            self.stats = None
        return out

class Block(nn.Module):
    def __init__(self, moe=False):
        super().__init__()
        self.ln1 = nn.RMSNorm(DIM)
        self.qkv = Lin(DIM, (HEADS + 2 * KVH) * (DIM // HEADS))
        self.proj = Lin(DIM, DIM)
        self.ln2 = nn.RMSNorm(DIM)
        self.moe = moe
        if moe:
            self.moe_ffn = MoEFFN()
        else:
            self.gate = Lin(DIM, DFF); self.up = Lin(DIM, DFF); self.down = Lin(DFF, DIM)
        self.hd = DIM // HEADS
    def __call__(self, x):
        B, T, _ = x.shape
        q = self.ln1(x)
        q = self.qkv(q).reshape(B, T, HEADS + 2 * KVH, self.hd)
        qh, kh, vh = q[:, :, :HEADS], q[:, :, HEADS:HEADS + KVH], q[:, :, HEADS + KVH:]
        inv = (1.0 / 10000.0) ** (mx.arange(self.hd // 2) / (self.hd // 2))
        ang = mx.arange(T)[:, None] * inv[None, :]
        cos, sin = mx.cos(ang)[None, :, None, :], mx.sin(ang)[None, :, None, :]
        def rope(t):
            h = self.hd // 2; t1, t2 = t[..., :h], t[..., h:]
            return mx.concatenate([t1 * cos - t2 * sin, t1 * sin + t2 * cos], axis=-1)
        qh, kh = rope(qh), rope(kh)
        kh = mx.repeat(kh, HEADS // KVH, axis=2); vh = mx.repeat(vh, HEADS // KVH, axis=2)
        _mask = mx.where(mx.tril(mx.ones((T, T))), 0.0, -mx.inf)[None, None]
        att = mx.fast.scaled_dot_product_attention(qh.transpose(0, 2, 1, 3), kh.transpose(0, 2, 1, 3),
                vh.transpose(0, 2, 1, 3), scale=self.hd ** -0.5, mask=_mask)
        att = att.transpose(0, 2, 1, 3).reshape(B, T, -1)
        x = x + self.proj(att)
        h2 = self.ln2(x)
        if self.moe:
            return x + self.moe_ffn(h2)
        return x + self.down(nn.silu(self.gate(h2)) * self.up(h2))

class Proxy(nn.Module):
    def __init__(self, moe=False):
        super().__init__()
        self.embed = nn.Embedding(V, DIM)
        self.blocks = [Block(moe) for _ in range(LAYERS)]
        self.lnf = nn.RMSNorm(DIM)
        self.head_w = self.embed.weight
    def __call__(self, ids):
        h = self.embed(ids)
        for b in self.blocks: h = b(h)
        return self.lnf(h)

model = Proxy(moe=(a.arm == "moe")); mx.eval(model.parameters())
n_par = sum(int(x.size) for _, x in mxu.tree_flatten(model.parameters()))
print(f"прокси arm={a.arm}: {n_par/1e6:.0f}M params", flush=True)
log({"event": "start", "arm": a.arm, "params": n_par, "steps": a.steps})

class Data:
    def __init__(self, seed=20261116):
        self.rng = random.Random(seed)
        self.shards = sorted(f"data/shards/{f}" for f in os.listdir("data/shards") if f.endswith(".u32"))
        self.cur, self.pos = None, 0
    def batch(self, n, ctx):
        out = np.empty((n, ctx), dtype=np.int32)
        for i in range(n):
            need = ctx
            while need > 0:
                if self.cur is None:
                    sh = self.rng.choice(self.shards)
                    self.cur = np.memmap(sh, dtype=np.uint32, mode="r")
                    self.pos = self.rng.randrange(0, max(1, self.cur.size - ctx))
                take = min(need, self.cur.size - self.pos)
                out[i, ctx - need:ctx - need + take] = self.cur[self.pos:self.pos + take].astype(np.int32)
                self.pos += take; need -= take
                if self.pos >= self.cur.size: self.cur = None
        return mx.array(out)

def loss_fn(m, ids, aux_coef):
    h = m(ids)
    if os.environ.get("SUMLOSS"): return h.sum().astype(mx.float32)
    lg = (h[:, :-1, :] @ mx.transpose(m.head_w)).astype(mx.float32)
    tgt = ids[:, 1:]
    ce = (mx.logsumexp(lg, -1) - mx.take_along_axis(lg, tgt[:, :, None], 2).squeeze(2)).mean()
    aux = 0.0
    if aux_coef > 0:
        for b in m.blocks:
            if b.moe: aux = aux + b.moe_ffn.aux
        aux = aux_coef * aux / LAYERS
    return ce + aux

class Muon:
    def __init__(self, lr): self.lr, self.buf = lr, {}
    @staticmethod
    def _ns5(G, s=5):
        A_, b_, c_ = 3.4445, -4.7750, 2.0315
        X = G.astype(mx.bfloat16); tr = False
        if X.shape[0] > X.shape[1]: X = mx.transpose(X); tr = True
        X = X / (mx.sqrt(mx.sum(X * X)) + 1e-7)
        for _ in range(s):
            A = X @ mx.transpose(X)
            X = A_ * X + (b_ * A + c_ * (A @ A)) @ X
        return mx.transpose(X) if tr else X
    def step(self, key, p_, g):
        m = self.buf.get(key)
        m = g.astype(mx.float32) if m is None else 0.95 * m + g
        self.buf[key] = m
        o = self._ns5(m)
        sc = max(1.0, p_.shape[0] / p_.shape[1]) ** 0.5
        return p_ * (1 - self.lr * 0.1) - (self.lr * sc * o).astype(p_.dtype)

opt = optim.AdamW(learning_rate=3e-4, betas=(0.9, 0.95), weight_decay=0.0)
MU = Muon(a.muon_lr)
AUXC = a.aux if a.arm == "moe" else 0.0
lag = mx.value_and_grad(lambda m, ids: loss_fn(m, ids, AUXC))
data = Data()
STOP = {"asked": False}
signal.signal(signal.SIGTERM, lambda s, f: STOP.update(asked=True))
state = {"step": 0}
WU = max(1, a.steps // 100)
t0 = time.time()
while state["step"] < a.steps:
    lr = 3e-4 * min(1.0, (state["step"] + 1) / WU) * 0.5 * (1 + math.cos(math.pi * state["step"] / a.steps))
    opt.learning_rate = lr
    acc = None; ls = []
    ts = time.time()
    for _ in range(a.nacc):
        ids = data.batch(a.microbs, CTX)
        loss, grads = lag(model, ids)
        ls.append(float(loss))
        acc = grads if acc is None else mxu.tree_map(lambda x, y: x + y, acc, grads)
        mx.eval(acc); del ids, grads; mx.clear_cache()
    acc = mxu.tree_map(lambda g: g / a.nacc, acc)
    pf, gf = mxu.tree_flatten(model.parameters()), mxu.tree_flatten(acc)
    adam_parts, jobs = [], []
    for (pp, pv), (_, gv) in zip(pf, gf):
        ps = pp if isinstance(pp, str) else ".".join(map(str, pp))
        leaf = ps.split(".")[-1]
        if leaf in ("latent", "p", "b") and ".blocks." in f".{ps}":
            jobs.append((ps, pv, gv))
        else:
            adam_parts.append((pp, gv))
    opt.update(model, mxu.tree_unflatten(adam_parts))
    for ps, pv, gv in jobs:
        parts = ps.split(".")
        mod = model
        for q_ in parts[:-1]:
            mod = mod[int(q_)] if q_.isdigit() else getattr(mod, q_)
        setattr(mod, parts[-1], MU.step(ps, pv, gv))
    mx.eval(model.parameters(), opt.state)
    del acc; mx.clear_cache()
    state["step"] += 1
    rec = {"event": "step", "step": state["step"], "loss": round(sum(ls) / len(ls), 3),
           "sec": round(time.time() - ts, 1)}
    if a.arm == "moe" and state["step"] % 20 == 0:
        COLLECT["on"] = True
        mx.eval(model(data.batch(1, 1024)))
        st = model.blocks[5].moe_ffn.stats
        COLLECT["on"] = False
        rec["router"] = st
    log(rec)
    if state["step"] % 20 == 0:
        print(f"  step {state['step']}: loss {sum(ls)/len(ls):.3f}, {(time.time()-t0)/60:.0f} мин", flush=True)
    if STOP["asked"]:
        log({"event": "stopped"}); sys.exit(0)
log({"event": "done", "hours": round((time.time() - t0) / 3600, 2)})
