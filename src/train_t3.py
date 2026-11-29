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
p.add_argument("--compile", action="store_true", help="mx.compile loss (update-паттерн, как Т-мини)")
p.add_argument("--latent-bf16", action="store_true", help="латенты bf16 вместо fp32 (проба: -6 ГБ RAM)")
p.add_argument("--muon-compile", action="store_true", help="Muon: шаг целиком скомпилированным графом (проба темпа)")
p.add_argument("--lisa-freeze", type=float, default=0.0,
               help="LISA: доля слоёв с пропуском dW на шаге (ротация; 0=выкл; compile игнорируется)")
p.add_argument("--muon", action="store_true", help="Muon на 2D-латентах блоков (embed/head/norms — AdamW)")
p.add_argument("--muon-lr", type=float, default=0.02, help="LR Muon (спектральный шаг)")
p.add_argument("--cautious", action="store_true", help="Cautious Muon: маска O*1[O*G>0] (согласие со знаком текущего градиента)")
p.add_argument("--spectral-alpha", type=float, default=0.0, help="дробная степень спектра Muon (0=чистый Muon; 0.25=спектрально-демпфированный)")
p.add_argument("--softq", action="store_true", help="CAT-Q-проекция: обучаемый per-channel порог + мягкая тернаризация (без STE)")
p.add_argument("--softq-beta", type=float, default=4.0, help="крутизна мягкой тернаризации (tanh)")
LD = {"bf16": False}
a = p.parse_args()
LD["bf16"] = bool(a.latent_bf16)
cfg = json.load(open(a.config))
SOFTQ_BETA = a.softq_beta
TANH_BETA = math.tanh(a.softq_beta)
V, CTX, DIM, NLAYERS, NHEADS = (cfg[k] for k in
    ("vocab", "ctx", "dim", "layers", "heads"))
KVH, DFF = cfg.get("kv_heads", NHEADS), cfg.get("d_ff", 4 * DIM)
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

# ---- нативно-тернарный слой (латент FP16, STE; опция annealing λ: 0→1) ----
QANNEAL = {"frac": None, "total": 0, "step": 0}
LOOP = {"passes": 1, "z0": 8, "z1": 30}   # инференс-циклинг: прогон адаптирует веса под него

def _qlambda():
    if not QANNEAL["frac"]:
        return 1.0
    k = int(QANNEAL["frac"] * QANNEAL["total"])
    return min(1.0, (QANNEAL["step"] + 1) / max(1, k))

class T3Linear(nn.Module):
    def __init__(self, d_in, d_out, softq=False):
        super().__init__()
        s = math.sqrt(2.0 / d_in)
        lat = mx.random.normal((d_in, d_out)) * s
        if LD.get("bf16"):                    # проба: латенты bf16 (память -6 ГБ; риск — шум границ)
            lat = lat.astype(mx.bfloat16)
        self.latent = lat
        self.softq = softq
        if softq:
            # обучаемый per-output-channel масштаб, инициализирован как mean|w|
            self.qscale = mx.mean(mx.abs(self.latent), axis=0, keepdims=True)
    def __call__(self, x):
        w = self.latent.astype(mx.float16)
        if self.softq:
            a = self.qscale.astype(mx.float16)                 # learnable (CAT-Q)
            w_q = a * (mx.tanh(SOFTQ_BETA * w / a) / TANH_BETA)
            w_used = w_q                                       # гладкий градиент, без STE
        else:
            alpha = mx.mean(mx.abs(w), axis=0, keepdims=True)  # per-output-channel
            w_q = alpha * mx.clip(mx.round(w / alpha), -1, 1)
            lam = _qlambda()
            if lam < 1.0:
                w_q = (1.0 - lam) * w + lam * w_q              # annealing
            w_used = (w + mx.stop_gradient(w_q - w)).astype(mx.float16)  # каст ДО матмула: латент(fp32) иначе промоутит в fp32-GEMM
        return x @ w_used

class StuckMeter:
    """Доля латентов вне зоны переключения: |w|/alpha не в (0.05..0.95).
    0.5 = порог тернаризации; ~0.95+ или ~0.05- = 'залипшие' (Moonlight-предупреждение).
    Снимается раз в 50 шагов, событие stuck в events.jsonl."""
    def __init__(self, model):
        self.mods = []
        for b in model.blocks:
            inner = getattr(b, "b", b)      # CK-обёртка (cksel>1) или сам Block
            self.mods += [inner.qkv, inner.proj, inner.gate,
                          inner.up, inner.down]
    def read(self):
        import numpy as np
        tot = stuck = 0
        for m in self.mods:
            w = np.abs(np.asarray(m.latent))
            a = w.mean(axis=0, keepdims=True) + 1e-12
            r = w / a
            tot += r.size
            stuck += int(((r > 0.95) | (r < 0.05)).sum())
        return round(stuck / max(1, tot), 4)

class RoPE:
    """Вращения на головах: q/k [B,T,H,D]. В первой версии каркаса
    позиционного кодирования НЕ БЫЛО — исправлено с принятием геометрии 22.11."""
    def __init__(self, dim, base=10000.0):
        self.dim, self.base = dim, base
    def __call__(self, x):
        B, T, H, D = x.shape
        half = D // 2
        inv = (1.0 / self.base) ** (mx.arange(half) / half)
        ang = mx.arange(T)[:, None] * inv[None, :]          # [T, half]
        cos = mx.cos(ang)[None, :, None, :]
        sin = mx.sin(ang)[None, :, None, :]
        x1, x2 = x[..., :half], x[..., half:]
        return mx.concatenate([x1 * cos - x2 * sin,
                               x1 * sin + x2 * cos], axis=-1)

_CMASK = {}
def _causal(T):
    """Казуальная маска кэшируется по длине окна — НЕ строим (T,T) в каждом слое
    (регрессия 26.11: конструкция в Block.__call__ стоила ~2.5x шага)."""
    m = _CMASK.get(T)
    if m is None:
        m = mx.where(mx.tril(mx.ones((T, T))), 0.0, -mx.inf)[None, None]
        _CMASK[T] = m
    return m

class Block(nn.Module):
    """Геометрия утверждена 22.11 (средняя): GQA (heads/kv_heads), SwiGLU, RoPE."""
    def __init__(self, dim, heads, kv_heads, d_ff, rope, softq=False):
        super().__init__()
        self.heads, self.kv_heads = heads, kv_heads
        self.head_dim = dim // heads
        self.rope = rope
        self.ln1 = nn.RMSNorm(dim)
        self.qkv = T3Linear(dim, (heads + 2 * kv_heads) * self.head_dim, softq)
        self.proj = T3Linear(dim, dim, softq)
        self.ln2 = nn.RMSNorm(dim)
        self.gate = T3Linear(dim, d_ff, softq)
        self.up = T3Linear(dim, d_ff, softq)
        self.down = T3Linear(d_ff, dim, softq)
    def __call__(self, x):
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(*x.shape[:2], -1, self.head_dim)
        q = qkv[:, :, : self.heads]
        k = qkv[:, :, self.heads: self.heads + self.kv_heads]
        v = qkv[:, :, self.heads + self.kv_heads:]
        q, k = self.rope(q), self.rope(k)
        k = mx.repeat(k, self.heads // self.kv_heads, axis=2)
        v = mx.repeat(v, self.heads // self.kv_heads, axis=2)
        att = mx.fast.scaled_dot_product_attention(q.transpose(0, 2, 1, 3),
                                                   k.transpose(0, 2, 1, 3),
                                                   v.transpose(0, 2, 1, 3),
                                                   scale=self.head_dim ** -0.5, mask="causal")
        att = att.transpose(0, 2, 1, 3).reshape(*x.shape[:2], -1)
        x = x + self.proj(att)
        h2 = self.ln2(x)
        return x + self.down(nn.silu(self.gate(h2)) * self.up(h2))

class T3(nn.Module):
    def __init__(self, vocab, dim, layers, heads, kv_heads, d_ff, softq=False):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        rope = RoPE(dim // heads)
        self.blocks = [Block(dim, heads, kv_heads, d_ff, rope, softq)
                       for _ in range(layers)]
        self.lnf = nn.RMSNorm(dim)
        self.head_w = self.embed.weight            # tied
    def __call__(self, ids):
        h = self.embed(ids).astype(mx.float16)   # поток активаций fp16: без каста embed(fp32) тянул ВЕСЬ ствол в fp32-GEMM
        ps, z0, z1 = LOOP["passes"], LOOP["z0"], LOOP["z1"]
        for i, b in enumerate(self.blocks):
            h = b(h)
            if ps > 1 and z0 <= i < z1:
                for _ in range(ps - 1):
                    h = b(h)
        return self.lnf(h)

model = T3(V, DIM, NLAYERS, NHEADS, KVH, DFF, softq=a.softq)
mx.eval(model.parameters())
_ck = int(cfg.get("ckpt_every_layer", 1))
if _ck == 1:
    from mlx_lm.tuner.trainer import grad_checkpoint
    grad_checkpoint(model.blocks[0])   # класс-патч: все слои
elif _ck > 1:
    class CK(nn.Module):
        def __init__(self, b): super().__init__(); self.b = b
        def __call__(self, x): return mx.checkpoint(self.b)(x)
    model.blocks = [b if (i % _ck) else CK(b)
                    for i, b in enumerate(model.blocks)]
    print(f"чекпоинтинг каждого {_ck}-го слоя", flush=True)
_seen, _psum = set(), 0
for _, _pa in mxu.tree_flatten(model.parameters()):
    if id(_pa) not in _seen:                # tied head не считать дважды
        _seen.add(id(_pa)); _psum += int(_pa.size)
print(f"параметров: {_psum/1e9:.2f}B", flush=True)

STUCK = StuckMeter(model)

def mem_mask(ids):
    """Веса целевых позиций: 0 внутри <|memory|>..<|/memory|> (градиент на запрос и синтез,
    не на зубрёжку чанка — Политика обучения, полоса 2). None = маскирование выключено."""
    if not cfg.get("loss_mask_memory", True):
        return None
    a = np.asarray(ids)
    open_ = np.cumsum(a == 5, axis=1)
    close = np.cumsum(a == 6, axis=1)
    # блок включая оба маркера: внутри скобок + сам <|/memory|> (6) — каркас их подставляет, модель их не эмитит
    inside = (open_ > close) | (a == 6)
    return mx.array((~inside[:, 1:]).astype(np.float32))

def loss_fn_seg(m, ids, w=None):
    h = m(ids)
    tgt = ids[:, 1:]
    T = h.shape[1] - 1
    step = (T + NSEG - 1) // NSEG
    nll, cnt = 0.0, 0.0
    for st in range(0, T, step):
        e = min(st + step, T)
        lg = (h[:, st:e + 1] @ mx.transpose(m.head_w).astype(mx.float16)).astype(mx.float32)
        lp = mx.logsumexp(lg[:, :-1, :], axis=-1) - mx.take_along_axis(
            lg[:, :-1, :], tgt[:, st:e][:, :, None], axis=2).squeeze(2)
        if w is not None:
            ws = w[:, st:e]
            nll = nll + (lp * ws).sum(); cnt += ws.sum()
        else:
            nll = nll + lp.sum(); cnt += lp.size
    return nll / cnt

if a.compile:
    def _loss_c(params, ids, w, _m=model):
        _m.update(params)
        return loss_fn_seg(_m, ids, w)
    lag = mx.value_and_grad(mx.compile(_loss_c))
else:
    lag = mx.value_and_grad(loss_fn_seg)

class Muon:
    """Muon (Keller Jordan): momentum + Ньютон-Шульц (5, bf16), спектральный шаг.
    Только 2D-матрицы тела; embed/tied-head/norms остаются на AdamW.
    compile=True: шаг (momentum+NS5+update) — один скомпилированный граф на форму."""
    def __init__(self, lr=0.02, momentum=0.95, wd=0.1, compile=False):
        self.lr, self.mom, self.wd = lr, momentum, wd
        self.buf = {}
        self.compile = compile
        self._c = None
    def _fused(self, m, g, p, lr):
        m2 = self.mom * m + g
        o = self._ns5(m2)
        sc = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
        return m2, p * (1 - lr * self.wd) - lr * (sc * o).astype(p.dtype)
    @staticmethod
    def _ns5(G, steps=5):
        a, b, c = 3.4445, -4.7750, 2.0315
        X = G.astype(mx.bfloat16)
        tr = False
        if X.shape[0] > X.shape[1]:
            X = mx.transpose(X); tr = True
        n = mx.sqrt(mx.sum(X * X)) + 1e-7
        X = X / n
        for _ in range(steps):
            A = X @ mx.transpose(X)
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        return mx.transpose(X) if tr else X
    def step(self, key, p, g):
        m = self.buf.get(key)
        if self.compile:
            if self._c is None:
                try:
                    self._c = mx.compile(self._fused)   # кэш по формам; предохранитель ниже
                except Exception:
                    self.compile = False
            if self._c is not None:
                m0 = mx.zeros_like(g) if m is None else m   # первый шаг: m2 = g (как в некомпил: без смешивания)
                m2, p2 = self._c(m0, g, p, mx.array(self.lr))
                self.buf[key] = m2
                return p2
        m = g.astype(mx.float32) if m is None else self.mom * m + g
        self.buf[key] = m
        o = self._ns5(m)
        if CAUTIOUS:
            mask = (o.astype(mx.float32) * g) > 0
            frac = mask.sum() / mask.size
            o = o * mask / (float(frac) + 1e-8)      # renorm по доле выживших
        scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
        upd = (scale * o).astype(p.dtype)
        return p * (1 - self.lr * self.wd) - self.lr * upd

opt = optim.AdamW(learning_rate=LR, betas=(0.9, 0.95),
                  weight_decay=0.1) if cfg.get("optimizer", "adamw") == "adamw" \
      else (_ for _ in ()).throw(RuntimeError("Muon: точка подключения v2.3"))
CAUTIOUS = a.cautious
MUON = Muon(lr=a.muon_lr, compile=getattr(a, "muon_compile", False)) if a.muon else None
# NOTE: нормы/α-скейлы/эмбеддинг — без weight decay (исключения, реестр п.20)

# ---- данные: uint32-шарды -> пакинг последовательностей ----
def _set_param(root, dotted, value):
    parts = dotted.split(".")
    mod = root
    for p_ in parts[:-1]:
        mod = mod[int(p_)] if p_.isdigit() else getattr(mod, p_)
    last = parts[-1]
    if last.isdigit():
        mod[int(last)] = value
    else:
        setattr(mod, last, value)

class ShardsData:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.shards = sorted(f"{BASE}/data/shards/{f}"
                             for f in os.listdir(f"{BASE}/data/shards")
                             if f.endswith(".u32"))
        self._meta = {}
        self.tr_off = None
        self.fetch_share = float(cfg.get("fetch_share", 0.0))
        td = cfg.get("traces_dir")
        if td:
            sizes = np.memmap(f"{td}/traces.sizes", dtype=np.int32, mode="r")
            self.tr_off = np.zeros(len(sizes) + 1, dtype=np.int64)
            np.cumsum(sizes, out=self.tr_off[1:])
            self.tr_ids = np.memmap(f"{td}/traces.ids", dtype=np.uint32, mode="r")
            self.n_tr = len(sizes)
            print(f"fetch-полоса: {self.n_tr} трасс, share={self.fetch_share}", flush=True)
            # полосы данных (Политика обучения Т-3): pattern -> band (1=логика, 2=трассы, 3=лит-ра, 4=диалоги)
            self.band_idx = [[] for _ in range(4)]
            P2B = {1: 0, 2: 1, 3: 1, 4: 1, 5: 2, 6: 3}
            for pos, line in enumerate(open(f"{td}/traces.meta.jsonl", encoding="utf-8")):
                self.band_idx[P2B.get(json.loads(line).get("pattern"), 2)].append(pos)
            self.band_idx = [np.asarray(x, dtype=np.int64) for x in self.band_idx]
            self.band_w = ((0.35, 0.20, 0.35, 0.10), (0.35, 0.25, 0.20, 0.20))  # каркас -> полировка
            self.band_frac = float(cfg.get("band_shift_frac", 0.7))
            print("полосы (трасс):", [len(x) for x in self.band_idx], flush=True)
    def _shard(self, sh):
        if sh not in self._meta:
            self._meta = {sh: json.load(open(sh[:-4] + ".json"))}  # кэш 1 шарда
        return self._meta[sh]
    def _pick_trace(self):
        # равномерный сэмплинг или взвешенный по полосам с интерполяцией на последней трети (state/TOTAL — глобальные)
        if getattr(self, "band_idx", None):
            w1, w2 = self.band_w
            f = min(1.0, state["step"] / max(1, int(TOTAL * self.band_frac)))
            w = [w1[k] + (w2[k] - w1[k]) * f for k in range(4)]
            b = self.rng.choices(range(4), weights=w, k=1)[0]
            if len(self.band_idx[b]):
                return int(self.band_idx[b][self.rng.randrange(len(self.band_idx[b]))])
        return self.rng.randrange(self.n_tr)
    def _trace_row(self, ctx):
        # упаковка НЕСКОЛЬКИХ трасс в окно (без паддинга НУЛЯМИ — иначе 92% окна = <|bos|>)
        # BOS (0) в начало окна и EOS (1) между трассами — зеркало серверной токенизации;
        # без этого EOS выпадает из обучения при fetch_share=1.0 (модель не учится завершать)
        parts = [np.array([0], dtype=np.uint32)]
        total = 1
        while total < ctx:
            i = self._pick_trace()
            seg = np.asarray(self.tr_ids[self.tr_off[i]: self.tr_off[i + 1]])
            parts.append(seg)
            parts.append(np.array([1], dtype=np.uint32))
            total += len(seg) + 1
        return np.concatenate(parts)[:ctx]

    def batch(self, n, ctx):
        if self.tr_off is not None and self.rng.random() < self.fetch_share:
            return mx.array(np.stack([self._trace_row(ctx) for _ in range(n)]).astype("int32"))
        out = []
        while len(out) < n:
            sh = self.rng.choice(self.shards)
            meta = self._shard(sh)["docs"]
            arr = np.memmap(sh, dtype=np.uint32, mode="r")
            ids = []
            while len(ids) < ctx and meta:
                d = meta[self.rng.randrange(len(meta))]
                ids.append(arr[d["start"]: d["start"] + d["len"]])
                ids.append(np.array([1], dtype=np.uint32))
            ids = np.concatenate(ids)[:ctx]
            out.append(np.pad(ids, (0, ctx - len(ids))))
        return mx.array(np.stack(out).astype("int32"))

DATA_SEED = cfg.get("data_seed", 20261116)
data = ShardsData(DATA_SEED)
state = {"step": 0, "tok": 0}
TOTAL = a.steps or cfg.get("steps")

def save_ckpt(tag):
    arrays = {}
    def collect(path, arr):
        arrays["w|" + (path if isinstance(path, str) else "|".join(map(str, path)))] = arr
        return arr
    mxu.tree_map_with_path(collect, model.parameters())
    def collect_o(path, arr):
        arrays["o|" + (path if isinstance(path, str) else "|".join(map(str, path)))] = arr
        return arr
    mxu.tree_map_with_path(collect_o, opt.state)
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
    # В2: выбираем НОВЕЙШИЙ валидный чекпоинт (по meta.step), а не первый по списку тегов
    cands = []
    for tag in ("resume_a", "resume_b"):
        mp = f"{OUT}/{tag}.meta.json"
        if os.path.exists(mp):
            try:
                m = json.load(open(mp))
                if json.load(open(f"{OUT}/{tag}.sha.json"))["sha256"] == \
                   sha256_file(f"{OUT}/{tag}.npz"):
                    cands.append((m.get("step", -1), tag, m))
            except Exception:
                continue
    cands.sort(key=lambda x: -x[0])
    for _step, tag, m in cands:
        arrays = dict(mx.load(f"{OUT}/{tag}.npz").items())
        ppaths = {p if isinstance(p, str) else ".".join(map(str, p))
                  for p, _ in mxu.tree_flatten(model.parameters())}
        wlist = [(k[2:].replace("|", "."), v) for k, v in arrays.items()
                 if k.startswith("w|") and k[2:].replace("|", ".") in ppaths]
        model.load_weights(wlist)
        o = {k[2:].replace("|", "."): v for k, v in arrays.items() if k.startswith("o|")}
        if o:
            def _grab(path, arr):
                return o[(path if isinstance(path, str) else ".".join(map(str, path)))]
            opt.state = mxu.tree_map_with_path(_grab, opt.state)
            mx.eval(opt.state)
        state.update({k: m[k] for k in ("step", "tok")})
        mx.eval(model.parameters())
        log({"event": "resume", "tag": tag, "from_step": m["step"],
             "opt": "loaded" if o else "fresh (старый формат чекпоинта)"})
        print(f"резюме {tag}: step {m['step']} (opt: {'loaded' if o else 'fresh'})", flush=True)
        break

STOP = {"asked": False}
signal.signal(signal.SIGTERM, lambda s, f: STOP.update(asked=True))
signal.signal(signal.SIGINT, lambda s, f: STOP.update(asked=True))
PROF = bool(os.environ.get("T3_PROF"))   # микроскоп шага: события prof в events.jsonl

WU = max(1, int(0.01 * (TOTAL or 10000)))
QANNEAL["frac"] = cfg.get("quant_anneal_frac")
QANNEAL["total"] = TOTAL or 10000
CTX_SCHED = cfg.get("ctx_schedule")   # куррикулум длин: [[frac, ctx], ...] по возрастанию
LOOP_PASS_CFG = int(cfg.get("loop_passes", 1))       # число проходов средних слоёв на адаптации
LOOP_ZONE = cfg.get("loop_zone", [8, 30])            # зона циклинга (слои)
LOOP_FRAC = cfg.get("loop_frac", 0.96)               # старт адаптации (доля шагов; WSD-decay окно)
LISA = a.lisa_freeze
if LISA > 0:
    opt.init(model.parameters())      # полное состояние: ротация не рождает новые ключи
    FR_ZONE = [i for i in range(4, NLAYERS - 4)]
    print(f"LISA: dW-пропуск ~{LISA:.0%} слоёв зоны {FR_ZONE[0]}..{FR_ZONE[-1]}, ротация по шагам",
          flush=True)
ctx_prev = [CTX]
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
    QANNEAL["step"] = state["step"]
    data.rng.seed(DATA_SEED + state["step"])   # поток данных детерминирован по шагу: ресюмы без повторов
    if state["step"] == int(LOOP_FRAC * (QANNEAL["total"] or 10**9)) and LOOP["passes"] == 1 \
            and LOOP_PASS_CFG > 1:
        LOOP["passes"], LOOP["z0"], LOOP["z1"] = LOOP_PASS_CFG, LOOP_ZONE[0], LOOP_ZONE[1]
        log({"event": "loop_switch", "step": state["step"], "passes": LOOP["passes"],
             "zone": LOOP_ZONE})
        print(f"loop-адаптация: средние слои x{LOOP['passes']} с шага {state['step']}", flush=True)
    ctx_now = CTX
    if CTX_SCHED:
        fr = state["step"] / max(1, QANNEAL["total"])
        for f, c in CTX_SCHED:
            if fr < f: ctx_now = c; break
        if ctx_now != ctx_prev[0]:
            ctx_prev[0] = ctx_now
            log({"event": "ctx_switch", "step": state["step"], "ctx": ctx_now})
    t0 = time.time()
    acc, ls = None, []
    t_data = t_lag = 0.0
    if LISA > 0:
        fr_set = {i for i in FR_ZONE
                  if ((i * 2654435761 + state["step"] * 40503) % 1000) < LISA * 1000}
        def _filt(tree, prefix=""):
            if isinstance(tree, dict):
                out = {}
                for k, v in tree.items():
                    p = f"{prefix}.{k}" if prefix else k
                    if p.endswith("latent") and p.startswith("blocks."):
                        if int(p.split(".")[1]) in fr_set:
                            continue                     # заморожен: ключ не несём
                    out[k] = _filt(v, p) if isinstance(v, dict) else v
                return out
            if isinstance(tree, (list, tuple)):
                return [_filt(v, f"{prefix}.{i}" if prefix else str(i))
                        for i, v in enumerate(tree)]
            return tree
        active = _filt(model.parameters())
        def _loss_ap(ap, ids, w, _m=model):
            _m.update(ap)
            return loss_fn_seg(_m, ids, w)
        lag_s = mx.value_and_grad(_loss_ap)
    else:
        lag_s, active = lag, None
    for _ in range(NACC):
        td = time.time(); ids = data.batch(MICROBS, ctx_now); t_data += time.time() - td
        tl = time.time()
        wmask = mem_mask(ids)
        if LISA > 0:
            loss, grads = lag_s(active, ids, wmask)
        else:
            loss, grads = lag(model.parameters() if a.compile else model, ids, wmask)
        ls.append(float(loss))
        acc = grads if acc is None else mxu.tree_map(lambda x, y: x + y, acc, grads)
        mx.eval(acc)
        t_lag += time.time() - tl
        del ids, grads
        mx.clear_cache()
    acc = mxu.tree_map(lambda g: g / NACC, acc)
    to = time.time()
    if MUON is not None:
        pflat = mxu.tree_flatten(model.parameters())
        gflat = mxu.tree_flatten(acc)
        adam_parts, muon_jobs = [], []
        for (pp, p), (_, g) in zip(pflat, gflat):
            ps = pp if isinstance(pp, str) else ".".join(map(str, pp))
            if ps.startswith("blocks.") and ps.endswith("latent"):
                muon_jobs.append((ps, p, g))
            else:
                adam_parts.append((pp, g))
        opt.update(model, mxu.tree_unflatten(adam_parts))
        for ps, p, g in muon_jobs:
            _set_param(model, ps, MUON.step(ps, p, g))
        mx.eval(model.parameters())
    elif LISA > 0:
        model.update(opt.apply_gradients(acc, active))   # обновляются только активные пути
    else:
        opt.update(model, acc)
    mx.eval(model.parameters(), opt.state)
    t_opt = time.time() - to
    del acc
    mx.clear_cache()
    state["step"] += 1
    state["tok"] += ctx_now * MICROBS * NACC
    dt = time.time() - t0
    log({"event": "step", "step": state["step"], "loss": round(sum(ls)/len(ls), 3),
         "lr": lr_now, "sec": round(dt, 1)})
    if PROF:
        log({"event": "prof", "step": state["step"], "data": round(t_data, 1),
             "lag": round(t_lag, 1), "opt": round(t_opt, 1)})
    if state["step"] % 50 == 0:
        log({"event": "stuck", "step": state["step"], "frac": STUCK.read()})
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
