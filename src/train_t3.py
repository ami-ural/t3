#!/usr/bin/env python3
"""Т-3: каркас тренировки (ПОДГОТОВКА; запуск — только после активации трека).
Остов доказан на Т-мини (накопление, сегментированная потеря, вращающиеся
чекпоинты + sha256, SIGTERM-save, резюме, события JSONL). Родословная Т-3:
- веса с нуля (без донора), эмбеддинг свой FP16;
- нативная тернарность с первого шага: латент FP16, проекция {−α,0,+α} в
  forward (α per-output-channel), STE в backward;
- LR-коридор претрейна с нуля (cfg, ориентир 3e-4, warmup+cosine/WSD);
- данные: uint32-шарды pretokenize.py (без токенизации на лету);
- интерфейс «два оптимизатора»: cfg.optimizer ∈ {adamw, muon} — Muon готовится
  отдельно (v2.3), здесь только точка подключения;
- сегментированная кросс-энтропия обязательна (реестр п.1).
Конфиг — manifest/t3_run_config.json (пинится sha до прогонов)."""
import argparse, hashlib, json, math, os, random, signal, sys, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils as mxu

BASE = os.path.expanduser("~/проекты/t3")

p = argparse.ArgumentParser()
p.add_argument("--config", default=f"{BASE}/manifest/t3_run_config.json")
p.add_argument("--steps", type=int, default=None)
p.add_argument("--resume", action="store_true")
p.add_argument("--ckpt-every", type=int, default=50)
a = p.parse_args()
cfg = json.load(open(a.config))
V, CTX, DIM, NLAYERS, NHEADS = (cfg[k] for k in
    ("vocab", "ctx", "dim", "layers", "heads"))
MICROBS, NACC, NSEG = cfg.get("microbs", 4), cfg.get("nacc", 8), 4
LR = cfg.get("lr", 3e-4)
OUT = cfg.get("outdir", f"{BASE}/checkpoints/t3")
os.makedirs(OUT, exist_ok=True)
os.makedirs(f"{OUT}/snapshots", exist_ok=True)
EVENTS = open(f"{OUT}/events.jsonl", "a", buffering=1)

def log(ev):
    ev = dict(ev); ev["wall"] = time.strftime("%F %T")
    EVENTS.write(json.dumps(ev, ensure_ascii=False) + "\n")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

# ---- нативно-тернарный слой (латент FP16, STE) ----
class T3Linear(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        s = math.sqrt(2.0 / d_in)
        self.latent = mx.random.normal((d_in, d_out)) * s
    def __call__(self, x):
        w = self.latent.astype(mx.float16)
        alpha = mx.mean(mx.abs(w), axis=0, keepdims=True)      # per-output-channel
        w_q = alpha * mx.clip(mx.round(w / alpha), -1, 1)
        w_used = w + mx.stop_gradient(w_q - w)                  # STE
        return x @ w_used

class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.ln1 = nn.RMSNorm(dim)
        self.qkv = T3Linear(dim, 3 * dim)
        self.proj = T3Linear(dim, dim)
        self.ln2 = nn.RMSNorm(dim)
        self.up = T3Linear(dim, 4 * dim)
        self.down = T3Linear(4 * dim, dim)
        self.heads = heads
    def __call__(self, x):
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(*x.shape[:2], 3, self.heads, -1)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        att = mx.fast.scaled_dot_product_attention(q.transpose(0, 2, 1, 3),
                                                   k.transpose(0, 2, 1, 3),
                                                   v.transpose(0, 2, 1, 3),
                                                   scale=q.shape[-1] ** -0.5)
        att = att.transpose(0, 2, 1, 3).reshape(*x.shape[:2], -1)
        x = x + self.proj(att)
        return x + self.down(self.up(self.ln2(x)))

class T3(nn.Module):
    def __init__(self, vocab, dim, layers, heads):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = [Block(dim, heads) for _ in range(layers)]
        self.lnf = nn.RMSNorm(dim)
        self.head_w = self.embed.weight            # tied
    def __call__(self, ids):
        h = self.embed(ids)
        for b in self.blocks:
            h = b(h)
        return self.lnf(h)

model = T3(V, DIM, NLAYERS, NHEADS)
mx.eval(model.parameters())
print(f"параметров: {sum(int(a.size) for _, a in mxu.tree_flatten(model.parameters()))/1e9:.2f}B",
      flush=True)

def loss_fn_seg(m, ids):
    h = m(ids)
    tgt = ids[:, 1:]
    T = h.shape[1] - 1
    step = (T + NSEG - 1) // NSEG
    nll, cnt = 0.0, 0
    for st in range(0, T, step):
        e = min(st + step, T)
        lg = (h[:, st:e + 1] @ mx.transpose(m.head_w)).astype(mx.float32)
        lp = mx.logsumexp(lg[:, :-1, :], axis=-1) - mx.take_along_axis(
            lg[:, :-1, :], tgt[:, st:e][:, :, None], axis=2).squeeze(2)
        nll = nll + lp.sum(); cnt += lp.size
    return nll / cnt

lag = mx.value_and_grad(loss_fn_seg)
opt = optim.AdamW(learning_rate=LR, betas=(0.9, 0.95),
                  weight_decay=0.1) if cfg.get("optimizer", "adamw") == "adamw" \
      else (_ for _ in ()).throw(RuntimeError("Muon: точка подключения v2.3"))
# NOTE: нормы/α-скейлы/эмбеддинг — без weight decay (исключения, реестр п.20)

# ---- данные: uint32-шарды -> пакинг последовательностей ----
class ShardsData:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.shards = sorted(f"{BASE}/data/shards/{f}"
                             for f in os.listdir(f"{BASE}/data/shards")
                             if f.endswith(".u32"))
    def batch(self, n, ctx):
        out = []
        while len(out) < n:
            sh = self.rng.choice(self.shards)
            meta = json.load(open(sh[:-4] + ".json"))
            docs = meta["docs"]
            arr = np.memmap(sh, dtype=np.uint32, mode="r")
            ids = []
            while len(ids) < ctx and docs:
                d = docs.pop(self.rng.randrange(len(docs)))
                ids += arr[d["start"]:d["start"] + d["len"]].tolist()
                ids.append(1)   # <|eos|> между документами
            out.append((ids + [0] * ctx)[:ctx])
        return mx.array(np.array(out, dtype="int32"))

data = ShardsData(cfg.get("data_seed", 20261116))
state = {"step": 0, "tok": 0}
TOTAL = a.steps or cfg.get("steps")

def save_ckpt(tag):
    arrays = {}
    def collect(path, arr):
        arrays["w|" + (path if isinstance(path, str) else "|".join(map(str, path)))] = arr
        return arr
    mxu.tree_map_with_path(collect, model.parameters())
    mxu.tree_map_with_path(collect, opt.state)
    tmp = f"{OUT}/.tmp_{tag}"
    mx.savez(tmp + ".npz", **arrays)
    meta = {"step": state["step"], "tok": state["tok"],
            "wall": time.strftime("%F %T")}
    json.dump(meta, open(tmp + ".meta.json", "w"))
    h = sha256_file(tmp + ".npz")
    json.dump({"sha256": h}, open(tmp + ".sha.json", "w"))
    for ext in (".npz", ".meta.json", ".sha.json"):
        os.replace(tmp + ext, f"{OUT}/{tag}{ext}")
    log({"event": "ckpt", "tag": tag, "sha256": h[:16]})

if a.resume:
    for tag in ("resume_a", "resume_b"):
        mp = f"{OUT}/{tag}.meta.json"
        if os.path.exists(mp):
            m = json.load(open(mp))
            if json.load(open(f"{OUT}/{tag}.sha.json"))["sha256"] == \
               sha256_file(f"{OUT}/{tag}.npz"):
                arrays = dict(mx.load(f"{OUT}/{tag}.npz").items())
                model.load_weights([(k[2:].replace("|", "."), v)
                                    for k, v in arrays.items() if k.startswith("w|")])
                state.update({k: m[k] for k in ("step", "tok")})
                mx.eval(model.parameters())
                log({"event": "resume", "tag": tag, "from_step": m["step"]})
                print(f"резюме {tag}: step {m['step']}", flush=True)
                break

STOP = {"asked": False}
signal.signal(signal.SIGTERM, lambda s, f: STOP.update(asked=True))
signal.signal(signal.SIGINT, lambda s, f: STOP.update(asked=True))

WU = max(1, int(0.01 * (TOTAL or 10000)))
t_run = time.time()
while TOTAL is None or state["step"] < TOTAL:
    sched = cfg.get("schedule", "cosine")
    if sched == "wsd":
        decay_frac = cfg.get("wsd_decay_frac", 0.2)
        d_start = int((TOTAL or 10000) * (1 - decay_frac))
        if state["step"] < WU:
            f = (state["step"] + 1) / WU
        elif state["step"] < d_start:
            f = 1.0
        else:
            x = (state["step"] - d_start) / max(1, (TOTAL or 10000) - d_start)
            f = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * x))   # к 0.1 LR
        lr_now = LR * f
    else:
        lr_now = LR * min(1.0, (state["step"] + 1) / WU) * \
            (0.5 * (1 + math.cos(math.pi * max(0, state["step"] - WU) /
                                  max(1, (TOTAL or 10000) - WU))))
    opt.learning_rate = lr_now
    t0 = time.time()
    acc, ls = None, []
    for _ in range(NACC):
        ids = data.batch(MICROBS, CTX)
        loss, grads = lag(model, ids)
        ls.append(float(loss))
        acc = grads if acc is None else mxu.tree_map(lambda x, y: x + y, acc, grads)
        mx.eval(acc)
        del ids, grads
        mx.clear_cache()
    acc = mxu.tree_map(lambda g: g / NACC, acc)
    opt.update(model, acc)
    mx.eval(model.parameters(), opt.state)
    del acc
    mx.clear_cache()
    state["step"] += 1
    state["tok"] += CTX * MICROBS * NACC
    dt = time.time() - t0
    log({"event": "step", "step": state["step"], "loss": round(sum(ls)/len(ls), 3),
         "lr": lr_now, "sec": round(dt, 1)})
    if state["step"] % 20 == 0:
        print(f"  step {state['step']}: loss {sum(ls)/len(ls):.3f}, "
              f"{dt:.1f}с", flush=True)
    if state["step"] % a.ckpt_every == 0:
        save_ckpt("resume_a" if state["step"] // a.ckpt_every % 2 else "resume_b")
    if STOP["asked"]:
        save_ckpt("resume_a")
        log({"event": "stopped_by_signal"})
        sys.exit(0)

save_ckpt("resume_a")
log({"event": "done", "steps": state["step"]})
print("T3-LOOP-DONE")
