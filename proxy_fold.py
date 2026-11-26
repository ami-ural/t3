#!/usr/bin/env python3
"""Subspace-proxy: joint low-rank fold (P·B) на gate/up, прокси 12x1024.
arm=direct: обычный прогон. arm=fold: первые --fold-frac шагов gate/up низкоранговые
(без тернаризации), затем анфолд W=P@B + тернарная проекция, докрутка.
Вердикт: loss при равных GPU-часах (wall). Muon на 2D-матрицах обоих режимов."""
import argparse, json, math, os, random, signal, sys, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils as mxu

p = argparse.ArgumentParser()
p.add_argument("--arm", choices=["direct", "fold"], required=True)
p.add_argument("--steps", type=int, default=300)
p.add_argument("--fold-r", type=int, default=256)
p.add_argument("--fold-frac", type=float, default=0.5)
p.add_argument("--outdir", required=True)
p.add_argument("--save-to", default=None)
p.add_argument("--mode", default="train", choices=["train","score"])
p.add_argument("--init", default=None)
p.add_argument("--score-out", default=None)
p.add_argument("--score-tokens", type=float, default=3.5e9)
p.add_argument("--microbs", type=int, default=2)
p.add_argument("--nacc", type=int, default=8)          # 2*8*4096 = 65536 ток/шаг
p.add_argument("--muon-lr", type=float, default=0.02)
p.add_argument("--half", choices=["none","even","odd"], default="none", help="сплит шард: even=обучение, odd=скоринг")
p.add_argument("--adam-lr", type=float, default=3e-4)
a = p.parse_args()

BASE = os.path.expanduser("~/проекты/t3")
DIM, LAYERS, HEADS, KVH, DFF, V = 1024, 12, 8, 2, 2816, 120000
CTX = 4096
os.makedirs(a.outdir, exist_ok=True)
EV = open(f"{a.outdir}/events.jsonl", "a", buffering=1)
def log(e):
    e = dict(e); e["wall"] = time.strftime("%F %T")
    EV.write(json.dumps(e, ensure_ascii=False) + "\n")

FOLD = a.arm == "fold"
FOLD_UNTIL = int(a.steps * a.fold_frac) if FOLD else -1

class Lin(nn.Module):
    """линейный слой: dense-латент (тернарный STE) или fold-режим P@B (плотный, без STE)."""
    def __init__(self, d_in, d_out, fold):
        super().__init__()
        s = math.sqrt(2.0 / d_in)
        if fold:
            r = a.fold_r
            self.p = mx.random.normal((d_in, r)) * s
            self.b = mx.random.normal((r, d_out)) * s
            self.fold = True
        else:
            self.latent = mx.random.normal((d_in, d_out)) * s
            self.fold = False
    def unfold(self):
        w = (self.p @ self.b).astype(mx.float16)
        object.__setattr__(self, "latent", w)
        object.__delattr__(self, "p"); object.__delattr__(self, "b")
        self.fold = False
    def __call__(self, x):
        if self.fold:
            return (x @ self.p.astype(mx.float16)) @ self.b.astype(mx.float16)
        w = self.latent.astype(mx.float16)
        alpha = mx.mean(mx.abs(w), axis=0, keepdims=True)
        w_q = alpha * mx.clip(mx.round(w / alpha), -1, 1)
        return x @ (w + mx.stop_gradient(w_q - w))

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.RMSNorm(DIM)
        self.qkv = Lin(DIM, (HEADS + 2 * KVH) * (DIM // HEADS), False)
        self.proj = Lin(DIM, DIM, False)
        self.ln2 = nn.RMSNorm(DIM)
        self.gate = Lin(DIM, DFF, FOLD)
        self.up = Lin(DIM, DFF, FOLD)
        self.down = Lin(DFF, DIM, False)
        self.hd = DIM // HEADS
    def __call__(self, x):
        B, T, _ = x.shape
        qkv = self.ln1(x)
        qkv = self.qkv(qkv).reshape(B, T, HEADS + 2 * KVH, self.hd)
        q, k, v = qkv[:, :, :HEADS], qkv[:, :, HEADS:HEADS + KVH], qkv[:, :, HEADS + KVH:]
        inv = (1.0 / 10000.0) ** (mx.arange(self.hd // 2) / (self.hd // 2))
        ang = mx.arange(T)[:, None] * inv[None, :]
        cos, sin = mx.cos(ang)[None, :, None, :], mx.sin(ang)[None, :, None, :]
        def rope(t):
            h = self.hd // 2
            t1, t2 = t[..., :h], t[..., h:]
            return mx.concatenate([t1 * cos - t2 * sin, t1 * sin + t2 * cos], axis=-1)
        q, k = rope(q), rope(k)
        k = mx.repeat(k, HEADS // KVH, axis=2); v = mx.repeat(v, HEADS // KVH, axis=2)
        _mask = mx.where(mx.tril(mx.ones((T, T))), 0.0, -mx.inf)[None, None]
        att = mx.fast.scaled_dot_product_attention(q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3),
                                                   v.transpose(0, 2, 1, 3), scale=self.hd ** -0.5, mask=_mask)
        att = att.transpose(0, 2, 1, 3).reshape(B, T, -1)
        x = x + self.proj(att)
        h2 = self.ln2(x)
        return x + self.down(nn.silu(self.gate(h2)) * self.up(h2))

class Proxy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, DIM)
        self.blocks = [Block() for _ in range(LAYERS)]
        self.lnf = nn.RMSNorm(DIM)
        self.head_w = self.embed.weight
    def __call__(self, ids):
        h = self.embed(ids)
        for b in self.blocks:
            h = b(h)
        return self.lnf(h)

model = Proxy(); mx.eval(model.parameters())
if a.init:
    model.load_weights([(k[2:].replace("|","."), v) for k, v in mx.load(a.init).items()])
    mx.eval(model.parameters())
    print("скорер загружен из", a.init, flush=True)
if a.mode == "score":
    import numpy as np
    data = Data()
    lg = model.head_w
    done = 0; out = open(a.score_out, "wb")
    while done < a.score_tokens:
        ids = data.batch(2, CTX)
        h = model(ids)
        logits = (h[:, :-1, :] @ mx.transpose(lg)).astype(mx.float32)
        ce = (mx.logsumexp(logits, -1) - mx.take_along_axis(logits, ids[:, 1:][:, :, None], 2).squeeze(2)).astype(mx.bfloat16)
        out.write(np.asarray(ce).tobytes()); done += ce.size
        if done % (5e7) < 8192: print(f"  scored {done/1e9:.2f} млрд", flush=True)
    out.close(); log({"event": "score_done", "tokens": done}); sys.exit(0)
print(f"прокси: {sum(int(x.size) for _, x in mxu.tree_flatten(model.parameters())) / 1e6:.0f}M | arm={a.arm} fold_r={a.fold_r if FOLD else '-'} unfold@{FOLD_UNTIL}", flush=True)

class Data:
    def __init__(self, seed=20261116):
        self.rng = random.Random(seed)
        all_sh = sorted(f"{BASE}/data/shards/{f}" for f in os.listdir(f"{BASE}/data/shards") if f.endswith(".u32"))
        if HALF == "even":
            self.shards = [s for i, s in enumerate(all_sh) if i % 2 == 0]
        elif HALF == "odd":
            self.shards = [s for i, s in enumerate(all_sh) if i % 2 == 1]
        else:
            self.shards = all_sh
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

def loss_fn(m, ids):
    h = m(ids)
    lg = (h[:, :-1, :] @ mx.transpose(m.head_w)).astype(mx.float32)
    tgt = ids[:, 1:]
    return (mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, tgt[:, :, None], axis=2).squeeze(2)).mean()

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

opt = optim.AdamW(learning_rate=a.adam_lr, betas=(0.9, 0.95), weight_decay=0.0)
MU = Muon(a.muon_lr)
HALF = a.half
lag = mx.value_and_grad(loss_fn)
data = Data()
STOP = {"asked": False}
signal.signal(signal.SIGTERM, lambda s, f: STOP.update(asked=True))
state = {"step": 0}
WU = max(1, a.steps // 100)
t0 = time.time()
while state["step"] < a.steps:
    lr = a.adam_lr * min(1.0, (state["step"] + 1) / WU) * 0.5 * (1 + math.cos(math.pi * state["step"] / a.steps))
    opt.learning_rate = lr
    if FOLD and state["step"] == FOLD_UNTIL:
        n = 0
        for blk in model.blocks:
            for m in (blk.gate, blk.up): m.unfold(); n += 1
        mx.eval(model.parameters())
        log({"event": "unfold", "step": state["step"], "layers": n})
        print(f"анфолд на шаге {state['step']}: gate/up развернуты в плотные + тернар", flush=True)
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
    adam_parts, muon_jobs = [], []
    for (pp, pv), (_, gv) in zip(pf, gf):
        ps = pp if isinstance(pp, str) else ".".join(map(str, pp))
        leaf = ps.split(".")[-1]
        if leaf in ("latent", "p", "b") and ".blocks." in f".{ps}":
            muon_jobs.append((ps, pv, gv))
        else:
            adam_parts.append((pp, gv))
    opt.update(model, mxu.tree_unflatten(adam_parts))
    for ps, pv, gv in muon_jobs:
        parts = ps.split(".")
        mod = model
        for q_ in parts[:-1]: mod = mod[int(q_)] if q_.isdigit() else getattr(mod, q_)
        setattr(mod, parts[-1], MU.step(ps, pv, gv))
    mx.eval(model.parameters(), opt.state)
    del acc; mx.clear_cache()
    state["step"] += 1
    dt = time.time() - ts
    log({"event": "step", "step": state["step"], "loss": round(sum(ls) / len(ls), 3), "sec": round(dt, 1)})
    if state["step"] % 20 == 0:
        print(f"  step {state['step']}: loss {sum(ls)/len(ls):.3f}, {dt:.1f}с, {(time.time()-t0)/60:.0f} мин всего", flush=True)
    if STOP["asked"]:
        log({"event": "stopped"}); sys.exit(0)
if a.save_to:
    mx.savez(a.save_to, **{("w|"+k.replace(".","|")): v for k, v in dict(mxu.tree_flatten(model.parameters())).items()})
    print("веса сохранены:", a.save_to, flush=True)
log({"event": "done", "hours": round((time.time() - t0) / 3600, 2)})
