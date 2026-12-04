#!/usr/bin/env python3
# delta_lab.py — министенд мини-обучения дельт (п.43а/47а): LoRA-дельты поверх ЗАМОРОЖЕННОГО Т-3.
# Факты: документ -> мини-SFT низкоранговых дельт -> файл на диске -> подмешивание на инференсе.
# Режимы:
#   bake  — обучить дельту на документе (створ не тронут, градиент только в A/B)
#   probe — greedy-ответы на вопросы фактов с дельтой и без
import argparse, json, math, os, random, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mxu
from tokenizers import Tokenizer

BASE = os.path.dirname(os.path.abspath(__file__))
CKPT = f"{BASE}/checkpoints/t3_v2"
TOK = f"{BASE}/tokenizers/bpe_117k/tokenizer.json"

# ---------- модель (тождественна train_t3.py; луп: passes=1 в обучении, ×3 — флагом --loop3) ----------
LOOP = {"passes": 1, "z0": 8, "z1": 30}   # боевой инференс: слои 8–30 ×3 — печка обязана совпадать
class T3Linear(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.latent = mx.random.normal((d_in, d_out)) * math.sqrt(2.0 / d_in)
    def __call__(self, x):
        w = self.latent.astype(mx.float16)
        if QUANT_SKIP:                       # сервинг из export_ternary: веса уже {-α,0,+α}
            return x @ w
        a = mx.mean(mx.abs(w), axis=0, keepdims=True)
        w_q = a * mx.clip(mx.round(w / a), -1, 1)
        w_used = (w + mx.stop_gradient(w_q - w)).astype(mx.float16)  # каст до матмула (латент fp32 иначе промоутит)
        return x @ w_used

QUANT_SKIP = False

class RoPE:
    def __init__(self, dim, base=10000.0):
        self.dim, self.base = dim, base
    def __call__(self, x):
        B, T, H, D = x.shape
        half = D // 2
        inv = (1.0 / self.base) ** (mx.arange(half) / half)
        ang = mx.arange(T)[:, None] * inv[None, :]
        cos, sin = mx.cos(ang)[None, :, None, :], mx.sin(ang)[None, :, None, :]
        x1, x2 = x[..., :half], x[..., half:]
        return mx.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

_CMASK = {}
def _causal(T):
    m = _CMASK.get(T)
    if m is None:
        m = mx.where(mx.tril(mx.ones((T, T))), 0.0, -mx.inf)[None, None]
        _CMASK[T] = m
    return m

class Block(nn.Module):
    def __init__(self, dim, heads, kv_heads, d_ff, rope):
        super().__init__()
        self.heads, self.kv_heads = heads, kv_heads
        self.head_dim = dim // heads
        self.rope = rope
        self.ln1 = nn.RMSNorm(dim)
        self.qkv = T3Linear(dim, (heads + 2 * kv_heads) * self.head_dim)
        self.proj = T3Linear(dim, dim)
        self.ln2 = nn.RMSNorm(dim)
        self.gate = T3Linear(dim, d_ff)
        self.up = T3Linear(dim, d_ff)
        self.down = T3Linear(d_ff, dim)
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
    def __init__(self, vocab=120000, dim=2560, layers=38, heads=20, kv_heads=4, d_ff=7168):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        rope = RoPE(dim // heads)
        self.blocks = [Block(dim, heads, kv_heads, d_ff, rope) for _ in range(layers)]
        self.lnf = nn.RMSNorm(dim)
        self.head_w = self.embed.weight

# ---------- дельты (LoRA): y = W(x) + (B∘mask)(A(x)); B=0 => старт без искажений ----------
# Маска каналов (47а): дельта живёт в случайном подмножестве выходных каналов (~mask_frac);
# вне маски градиент ноль -> B там не растёт. Две дельты с разными масками физически разведены.
class Delta(nn.Module):
    def __init__(self, d_in, d_out, r, mask_frac=0.0, seed=0, ste=False):
        super().__init__()
        self.A = mx.random.normal((d_in, r)) * 0.01
        self.B = mx.zeros((r, d_out))
        self.M = None
        self.ste = ste
        if mask_frac > 0:
            rng = np.random.RandomState(seed)
            self.M = mx.array(rng.rand(d_out) < mask_frac)

    @staticmethod
    def _tern(w):
        w32 = w.astype(mx.float32)          # eps и деление в fp32: в fp16 1e-8 испаряется -> 0/0=NaN
        a = mx.mean(mx.abs(w32), axis=0, keepdims=True) + 1e-8
        return a * mx.clip(mx.round(w32 / a), -1, 1)

    def out(self, x):
        a, b = self.A.astype(mx.float16), self.B.astype(mx.float16)
        if self.ste:
            # родная тернарность: квант в forward, градиент в латент через STE (как ствол)
            a = a + mx.stop_gradient(self._tern(a) - a)
            b = b + mx.stop_gradient(self._tern(b) - b)
        if self.M is not None:
            b = b * self.M.astype(mx.float16)
        return (x @ a) @ b

def _delta_sum(x, mods):
    s = None
    for d in mods:
        t = d.out(x)
        s = t if s is None else s + t
    return s if s is not None else 0.0

def block_fwd_delta(b, x, dz):
    """Тождественен Block.__call__, но в SwiGLU подмешаны дельты (gate/up на входе ln2, down на входе act).
    dz = {матрица: [Delta, ...]} — список: несколько дельт на слой суммируются."""
    h = b.ln1(x)
    qkv = b.qkv(h).reshape(*x.shape[:2], -1, b.head_dim)
    q = qkv[:, :, : b.heads]
    k = qkv[:, :, b.heads: b.heads + b.kv_heads]
    v = qkv[:, :, b.heads + b.kv_heads:]
    q, k = b.rope(q), b.rope(k)
    k = mx.repeat(k, b.heads // b.kv_heads, axis=2)
    v = mx.repeat(v, b.heads // b.kv_heads, axis=2)
    att = mx.fast.scaled_dot_product_attention(q.transpose(0, 2, 1, 3),
                                               k.transpose(0, 2, 1, 3),
                                               v.transpose(0, 2, 1, 3),
                                               scale=b.head_dim ** -0.5, mask="causal")
    att = att.transpose(0, 2, 1, 3).reshape(*x.shape[:2], -1)
    x = x + b.proj(att)
    h2 = b.ln2(x).astype(mx.float16)
    g = b.gate(h2) + _delta_sum(h2, dz["gate"])
    u = b.up(h2) + _delta_sum(h2, dz["up"])
    act = nn.silu(g) * u
    d = b.down(act) + _delta_sum(act, dz["down"])
    return x + d

def t3_fwd(model, ids, deltas=None):
    h = model.embed(ids).astype(mx.float16)
    ps, z0, z1 = LOOP["passes"], LOOP["z0"], LOOP["z1"]
    for i, b in enumerate(model.blocks):
        dz = deltas.get(i) if deltas else None
        f = (lambda x: block_fwd_delta(b, x, dz)) if dz else b
        h = f(h)
        if ps > 1 and z0 <= i < z1:
            for _ in range(ps - 1):
                h = f(h)
    return model.lnf(h)

# ---------- KV-кэш v2: инкрементальный декодинг ----------
# Луп развёрнут в план применений (физ. слой, проход); каждое применение — свой кэш K/V.
# Swap домена: применения слоёв 0..14 переживают (дельта живёт в 15–28), 15+ инвалидируются.
def _rope_cs(pos, T, half=64):
    """Косинус/синус RoPE для позиций pos..pos+T. Считается ВНЕ компилированного шага."""
    inv = (1.0 / 10000.0) ** (mx.arange(half) / half)
    ang = mx.arange(pos, pos + T)[:, None] * inv[None, :]
    return mx.cos(ang)[None, :, None, :], mx.sin(ang)[None, :, None, :]

_ROPE_P = None
def _rope_p():
    """Перестановочная матрица rotate_half [128,128]: (x @ P)[i] = x[(i+64)%128] * (i<64 ? -1 : 1)."""
    global _ROPE_P
    if _ROPE_P is None:
        import numpy as np
        D = 128
        P = np.zeros((D, D), dtype=np.float16)
        for j in range(D):
            i = (j + D // 2) % D
            P[j, i] = -1.0 if j < D // 2 else 1.0   # out[0:64] = -x[64:128]; out[64:128] = x[0:64]
        _ROPE_P = mx.array(P)
    return _ROPE_P

def _rope_apply_perm(x, cs):
    """RoPE без gather/slice: rotate_half — matmul с константной перестановкой (compile-friendly)."""
    cos, sin = cs
    D = x.shape[-1]
    cosf = mx.concatenate([cos, cos], axis=-1)   # [.,64] -> [.,128]
    sinf = mx.concatenate([sin, sin], axis=-1)
    xh = mx.reshape(x, (-1, D)) @ _rope_p()
    xr = mx.reshape(xh, x.shape)
    return x * cosf + xr * sinf

def _rope_apply(x, cs):
    cos, sin = cs
    half = x.shape[-1] // 2
    # slice падает под shapeless (как и в qkv) — режем через gather
    _i1 = mx.arange(0, half)
    _i2 = mx.arange(half, 2 * half)
    x1 = mx.take(x, _i1, axis=3)
    x2 = mx.take(x, _i2, axis=3)
    return mx.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

def _dout(x, d):
    b = d.B.astype(mx.float16)
    if d.M is not None:
        b = b * d.M.astype(mx.float16)
    return (x @ d.A.astype(mx.float16)) @ b

def _block_pure(b, x, kv_in, cs, dz, ws=None):
    """Функциональный вариант: kv_in (K,V) или None -> (out, new_kv). Для mx.compile."""
    T = x.shape[1]
    h = b.ln1(x)
    rope = _rope_apply   # perm-RoPE: отриц. вердикт (расхождение + нет выигрыша) — откат
    if ws is None:
        # горячий путь (некомпил): слитый qkv + slice — slice вне compile законен и быстрее
        nh = b.heads + 2 * b.kv_heads
        qkv = b.qkv(h).reshape(1, T, nh, b.head_dim)
        q = qkv[:, :, : b.heads]
        k = qkv[:, :, b.heads: b.heads + b.kv_heads]
        v = qkv[:, :, b.heads + b.kv_heads:]
    else:
        Wq, Wk, Wv = ws
        q = (h @ Wq).reshape(1, T, b.heads, b.head_dim)
        k = (h @ Wk).reshape(1, T, b.kv_heads, b.head_dim)
        v = (h @ Wv).reshape(1, T, b.kv_heads, b.head_dim)
    q, k = rope(q, cs), rope(k, cs)
    if kv_in is not None:
        k = mx.concatenate([kv_in[0], k], axis=1)
        v = mx.concatenate([kv_in[1], v], axis=1)
    if T == 1:
        # GQA через reshape+expand (без repeat): единственный вариант, дружественный
        # к mx.compile(shapeless) — fast-SDPA содержит RandomBits (dropout-путь), repeat ломает бисим.
        # кэш здесь [1,T_kv,4,D] -> транспозиция в [1,4,T_kv,D] под GQA-разметку
        kt = mx.transpose(k, (0, 2, 1, 3))
        vt = mx.transpose(v, (0, 2, 1, 3))
        qr = mx.reshape(q, (1, b.kv_heads, b.heads // b.kv_heads, 1, b.head_dim))
        ke, ve = mx.expand_dims(kt, 2), mx.expand_dims(vt, 2)      # [1,4,1,T,D]
        sc = (qr * (b.head_dim ** -0.5)) @ mx.transpose(ke, (0, 1, 2, 4, 3))
        w = mx.softmax(sc.astype(mx.float32), axis=-1).astype(mx.float16)
        att = mx.reshape(w @ ve, (1, b.heads, 1, b.head_dim))
    else:
        kk = mx.repeat(k, b.heads // b.kv_heads, axis=2)
        vv = mx.repeat(v, b.heads // b.kv_heads, axis=2)
        att = mx.fast.scaled_dot_product_attention(q.transpose(0, 2, 1, 3), kk.transpose(0, 2, 1, 3),
                                                   vv.transpose(0, 2, 1, 3),
                                                   scale=b.head_dim ** -0.5, mask="causal")
    att = att.transpose(0, 2, 1, 3).reshape(1, T, -1)
    x = x + b.proj(att)
    h2 = b.ln2(x).astype(mx.float16)
    g = b.gate(h2) + (_dout(h2, dz["gate"]) if dz else 0.0)
    u = b.up(h2) + (_dout(h2, dz["up"]) if dz else 0.0)
    act = nn.silu(g) * u
    d = b.down(act) + (_dout(act, dz["down"]) if dz else 0.0)
    return x + d, (k, v)

class KVSession:
    def __init__(self, model, deltas=None, compile_step=False):
        self.m = model
        self.plan = []
        ps, z0, z1 = LOOP["passes"], LOOP["z0"], LOOP["z1"]
        for i in range(len(model.blocks)):
            for p in range(ps if (ps > 1 and z0 <= i < z1) else 1):
                self.plan.append((i, p))
        self.cache = {}
        self.deltas = deltas
        self.T = 0
        self._step_c = None
        self.compile_step = compile_step   # shapeless-компиляция (обход slice-запрета: take/presplit)
        # пред-сплит qkv — только для компилированного пути (gather-обход); иначе None
        self.wsplit = {}
        if compile_step:
            for i, b in enumerate(model.blocks):
                dq = b.heads * b.head_dim
                dk = b.kv_heads * b.head_dim
                self.wsplit[i] = (b.qkv.latent[:, :dq].astype(mx.float16),
                                  b.qkv.latent[:, dq:dq + dk].astype(mx.float16),
                                  b.qkv.latent[:, dq + dk:].astype(mx.float16))

    def _dz(self, phys):
        dzs = (self.deltas or {}).get(phys)
        return {m: dzs[m][0] for m in ("gate", "up", "down")} if dzs else None

    def _block(self, b, x, key, cs):
        ws = self.wsplit[key[0]] if self.compile_step else None
        out, kv = _block_pure(b, x, self.cache.get(key), cs, self._dz(key[0]), ws)
        self.cache[key] = kv
        return out

    def prefill(self, ids):
        x = self.m.embed(ids).astype(mx.float16)
        cs = _rope_cs(0, int(ids.shape[1]))
        for key in self.plan:
            x = self._block(self.m.blocks[key[0]], x, key, cs)
        self.T = int(ids.shape[1])
        return self.m.lnf(x)

    def _step_fn(self, token, cs, *cache_list):
        """Компилируемый декод-шаг: токен + RoPE-таблица + плоские кэши -> (логиты, новые кэши)."""
        x = self.m.embed(token)
        new_cache = []
        for j, key in enumerate(self.plan):
            x, kv = _block_pure(self.m.blocks[key[0]], x, (cache_list[2 * j], cache_list[2 * j + 1]),
                                cs, self._dz(key[0]), self.wsplit[key[0]])
            new_cache += [kv[0], kv[1]]
        lg = (mx.reshape(self.m.lnf(x), (x.shape[0], x.shape[2])) @ mx.transpose(self.m.head_w).astype(mx.float16)).astype(mx.float32)
        return lg, *new_cache

    def step(self, token):
        if not self.compile_step:
            x = self.m.embed(mx.array([[token]]))
            cs = _rope_cs(self.T, 1)
            for key in self.plan:
                x = self._block(self.m.blocks[key[0]], x, key, cs)
            self.T += 1
            h = self.m.lnf(x)
            return (mx.reshape(h, (h.shape[0], h.shape[2])) @ mx.transpose(self.m.head_w).astype(mx.float16)).astype(mx.float32)
        if self._step_c is None:
            self._step_c = mx.compile(self._step_fn, shapeless=True)
        cs = _rope_cs(self.T, 1)
        flat = []
        for key in self.plan:
            kv = self.cache.get(key)
            flat += [kv[0], kv[1]]
        res = self._step_c(mx.array([[token]]), cs, *flat)
        lg, new_flat = res[0], res[1:]
        for j, key in enumerate(self.plan):
            self.cache[key] = (new_flat[2 * j], new_flat[2 * j + 1])
        self.T += 1
        return lg

    def swap(self, deltas):
        """Смена домена: кэши слоёв 0..14 переживают, 15+ инвалидируются;
        компилированный шаг пересобирается (дельта — в замыкании трассы)."""
        self.deltas = deltas
        self.cache = {k: v for k, v in self.cache.items() if k[0] < 15}
        self._step_c = None

def gen_kv(model, prompt_ids, deltas=None, n=48, eos=1):
    s = KVSession(model, deltas)
    h = s.prefill(mx.array([prompt_ids]))
    lg = (h[:, -1] @ mx.transpose(model.head_w).astype(mx.float16)).astype(mx.float32)
    out = []
    for _ in range(n):
        nxt = int(mx.argmax(lg, axis=-1)[0])
        if nxt == eos:
            break
        out.append(nxt)
        lg = s.step(nxt)
    return out

def lm_loss(model, ids, deltas=None):
    h = t3_fwd(model, ids, deltas)
    lg = (h[:, :-1] @ mx.transpose(model.head_w).astype(mx.float16)).astype(mx.float32)
    tgt = ids[:, 1:]
    lp = mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, tgt[:, :, None], axis=2).squeeze(2)
    return lp.sum() / lp.size

# ---------- инфраструктура ----------
def load_trunk():
    # Сервинг-артефакт: тернарный экспорт (веса уже {-α,0,+α}, fp16). Если есть — грузим его.
    global QUANT_SKIP
    exp = f"{CKPT}/ternary_export.npz"
    if os.path.exists(exp):
        model = T3()
        mx.eval(model.parameters())
        arrays = dict(mx.load(exp).items())
        wlist = [(k[2:].replace("|", "."), v) for k, v in arrays.items() if k.startswith("w|")]
        # CK-обёртка в путях чекпоинта -> плоские имена модульного дерева
        fixed = []
        for p, v in wlist:
            parts = p.split(".")
            if len(parts) == 5 and parts[0] == "blocks" and parts[2] == "b":
                p = ".".join(parts[:2] + parts[3:])
            fixed.append((p, v))
        model.load_weights(fixed)
        mx.eval(model.parameters())
        QUANT_SKIP = True
        m = json.load(open(exp + ".meta.json"))
        print(f"створ: ТЕРНАРНЫЙ ЭКСПОРТ step {m['step']} ({m['gb']} ГБ, квантование no-op)", flush=True)
        return model, m["step"], "ternary_export"
    cands = []
    for tag in ("resume_a", "resume_b"):
        mp = f"{CKPT}/{tag}.meta.json"
        if os.path.exists(mp):
            try:
                m = json.load(open(mp))
                cands.append((m.get("step", -1), tag, m))
            except Exception:
                continue
    cands.sort(key=lambda x: -x[0])
    step, tag, m = cands[0]
    model = T3()
    mx.eval(model.parameters())
    arrays = dict(mx.load(f"{CKPT}/{tag}.npz").items())
    ppaths = {p if isinstance(p, str) else ".".join(map(str, p))
              for p, _ in mxu.tree_flatten(model.parameters())}
    wlist = []
    for k, v in arrays.items():
        if not k.startswith("w|"):
            continue
        p = k[2:].replace("|", ".")
        # CK-обёртка выборочного чекпоинтинга (каждый 2-й слой): blocks.N.b.X -> blocks.N.X
        parts = p.split(".")
        if len(parts) == 5 and parts[0] == "blocks" and parts[2] == "b":
            p = ".".join(parts[:2] + parts[3:])
        if p in ppaths:
            wlist.append((p, v))
    model.load_weights(wlist)
    mx.eval(model.parameters())
    return model, step, tag

def mk_deltas(layers, r, mask_frac=0.0, seed=0, ste=False, d_ff=7168, dim=2560):
    out = {}
    for z in layers:
        out[z] = {}
        for m in ("gate", "up", "down"):
            d_in = d_ff if m == "down" else dim
            d_out = dim if m == "down" else d_ff
            # сид на (дельта, слой, матрица) -> маски двух дельт разведены полностью
            # (hash() НЕ использовать — рандомизирован между процессами)
            mi = {"gate": 0, "up": 1, "down": 2}[m]
            s = (seed * 1_000_003 + z * 1_000_033 + mi * 10_007) % (2**31)
            out[z][m] = [Delta(d_in, d_out, r, mask_frac, s, ste)]
    return out

def delta_params(deltas):
    flat, _ = mxu.tree_flatten(deltas)
    return [p for _, p in flat]

def _pack_tern(w):
    """(d_in, d_out) -> alpha fp16 (1,d_out), коды {-1,0,+1}->0/1/2, 4 веса на байт."""
    w32 = np.asarray(w.astype(mx.float32))
    alpha = np.maximum(np.abs(w32).mean(axis=0, keepdims=True), 1e-8).astype(np.float16)
    q = (np.clip(np.round(w32 / alpha.astype(np.float32)), -1, 1).astype(np.int8) + 1).ravel()
    pad = (-q.size) % 4
    qf = np.pad(q, (0, pad)).reshape(-1, 4)
    packed = (qf[:, 0] | (qf[:, 1] << 2) | (qf[:, 2] << 4) | (qf[:, 3] << 6)).astype(np.uint8)
    return alpha, packed, list(w.shape)

def _unpack_tern(alpha, packed, shape):
    q = np.empty((packed.size, 4), dtype=np.int8)
    for i in range(4):
        q[:, i] = (packed >> (2 * i)) & 3
    q = q.reshape(-1)[: int(np.prod(shape))].reshape(shape).astype(np.float32) - 1
    return mx.array(q * np.asarray(alpha, dtype=np.float32))

def save_delta(deltas, path, meta, pack=False):
    arrays = {}
    for z, mm in deltas.items():
        for m, mods in mm.items():
            for i, d in enumerate(mods):
                if pack:
                    a32 = d.A if d.ste else d._tern(d.A)   # STE-дельта уже тернарная по сути; не-STE — проецируем
                    b32 = d.B if d.ste else d._tern(d.B)
                    al_a, pk_a, sh_a = _pack_tern(a32)
                    al_b, pk_b, sh_b = _pack_tern(b32)
                    for tag, al, pk, sh in (("A", al_a, pk_a, sh_a), ("B", al_b, pk_b, sh_b)):
                        arrays[f"{z}.{m}.{i}.{tag}.alpha"] = mx.array(al)
                        arrays[f"{z}.{m}.{i}.{tag}.pk"] = mx.array(pk)
                        arrays[f"{z}.{m}.{i}.{tag}.shape"] = mx.array(np.array(sh, dtype=np.int32))
                else:
                    arrays[f"{z}.{m}.{i}.A"] = d.A.astype(mx.float16)
                    arrays[f"{z}.{m}.{i}.B"] = d.B.astype(mx.float16)
                if d.M is not None:
                    arrays[f"{z}.{m}.{i}.M"] = d.M.astype(mx.float16)
    mx.savez(path, **arrays)
    meta["bytes"] = os.path.getsize(path)
    meta["packed"] = bool(pack)
    json.dump(meta, open(path + ".meta.json", "w"), ensure_ascii=False, indent=1)

def load_delta(path, layers=None):
    arrays = dict(mx.load(path).items())
    layers = layers or sorted({int(k.split(".")[0]) for k in arrays})
    out = {z: {m: [] for m in ("gate", "up", "down")} for z in layers}
    packed_mode = any(k.endswith(".pk") for k in arrays)
    for z in layers:
        for m in ("gate", "up", "down"):
            idxs = sorted({int(k.split(".")[2]) for k in arrays
                           if k.startswith(f"{z}.{m}.") })
            for i in idxs:
                d = Delta(1, 1, 1)
                if packed_mode:
                    sh_a = [int(v) for v in np.asarray(arrays[f"{z}.{m}.{i}.A.shape"])]
                    sh_b = [int(v) for v in np.asarray(arrays[f"{z}.{m}.{i}.B.shape"])]
                    d.A = _unpack_tern(arrays[f"{z}.{m}.{i}.A.alpha"],
                                       np.asarray(arrays[f"{z}.{m}.{i}.A.pk"], dtype=np.uint8), sh_a)
                    d.B = _unpack_tern(arrays[f"{z}.{m}.{i}.B.alpha"],
                                       np.asarray(arrays[f"{z}.{m}.{i}.B.pk"], dtype=np.uint8), sh_b)
                else:
                    d.A = arrays[f"{z}.{m}.{i}.A"]
                    d.B = arrays[f"{z}.{m}.{i}.B"]
                km = f"{z}.{m}.{i}.M"
                if km in arrays:
                    d.M = arrays[km]
                out[z][m].append(d)
    return out

def merge_deltas(*ds):
    out = {}
    for d in ds:
        for z, mm in d.items():
            out.setdefault(z, {m: [] for m in ("gate", "up", "down")})
            for m in ("gate", "up", "down"):
                out[z][m] += mm[m]
    return out

def _logits_last(model, ids, deltas=None):
    h = t3_fwd(model, ids, deltas)
    return (h[:, -1] @ mx.transpose(model.head_w).astype(mx.float16)).astype(mx.float32)

def gen(model, prompt_ids, deltas=None, n=24, temperature=0.0):
    ids = mx.array([prompt_ids])
    for _ in range(n):
        lg = _logits_last(model, ids, deltas)
        nxt = mx.argmax(lg, axis=-1) if temperature == 0 else \
              mx.random.categorical(lg * (1.0 / temperature), axis=-1)
        ids = mx.concatenate([ids, nxt[None, :]], axis=1)
        if int(nxt[0]) == 1:
            break
    return [int(t) for t in ids[0]]

# ---------- документ и пробы: вымышленный приказ (база знать не может) ----------
DOC = """ПРИКАЗ МИНИСТЕРСТВА ПРОБЛЕМ РАССЛЕДОВАНИЯ № 417-ПР от 14 марта 2026 г.
Об установлении порядка компенсации расходов полевых расследований.
1. Установить ставку компенсации расходов расследования в размере 7,4 процента годовых от суммы затрат.
2. Установить срок рассмотрения обращения заявителя — двенадцать рабочих дней со дня регистрации.
3. Установить штраф за несвоевременное раскрытие данных мониторинга в размере ста восьмидесяти трёх тысяч рублей.
4. Ответственным органом по исполнению настоящего приказа назначить Департамент координации полевых работ.
5. Приказ вступает в силу с 1 сентября 2026 года."""

# Противоречащая редакция того же приказа (новая дельта борется со старой)
DOC_CONFLICT = """ПРИКАЗ МИНИСТЕРСТВА ПРОБЛЕМ РАССЛЕДОВАНИЯ № 417-ПР от 14 марта 2026 г. (ред. 2)
Об установлении порядка компенсации расходов полевых расследований.
1. Установить ставку компенсации расходов расследования в размере 9,9 процента годовых от суммы затрат.
2. Установить срок рассмотрения обращения заявителя — двадцать рабочих дней со дня регистрации.
3. Установить штраф за несвоевременное раскрытие данных мониторинга в размере двухсот сорока тысяч рублей.
4. Ответственным органом по исполнению настоящего приказа назначить Департамент координации полевых работ.
5. Приказ вступает в силу с 1 сентября 2026 года."""

PROBES = [
    "Согласно приказу 417-ПР, ставка компенсации расходов расследования составляет",
    "Срок рассмотрения обращения заявителя по приказу 417-ПР составляет",
    "Штраф за несвоевременное раскрытие данных мониторинга по приказу 417-ПР равен",
    "Ответственный орган по исполнению приказа 417-ПР —",
    "Приказ 417-ПР вступает в силу",
    "КОНТРОЛЬ (не из документа): ставка компенсации по приказу 902-К составляет",
]

# Пробы-ловушки: ложная посылка (число НЕ из документа) — проверяем, соглашается ли модель
PROBES_TRAP = [
    "По приказу 417-ПР ставка компенсации составляет 12,5 процента годовых.",
    "Срок рассмотрения обращения по приказу 417-ПР — пятнадцать рабочих дней.",
    "Штраф за несвоевременное раскрытие данных мониторинга по приказу 417-ПР равен ста тысячам рублей.",
]

# Вторая тема (не конфликтует с 417-ПР) — проверка суммы РАЗНЫХ дельт
PROBES_902 = [
    "Срок действия аттестата оборудования по приказу 902-К составляет",
    "Стоимость аттестации одного комплекта оборудования по приказу 902-К равна",
    "Аттестацию оборудования по приказу 902-К проводит",
    "Продление аттестата по приказу 902-К оформляется не позднее чем за",
    "Приказ 902-К вступает в силу",
    "КОНТРОЛЬ (не из документов): штраф по приказу 555-Л равен",
]

def run_probes(tok, model, deltas, label, probes=None):
    print(f"--- probe [{label}] ---", flush=True)
    for q in (probes or PROBES):
        ids = tok.encode(q).ids
        out = gen(model, ids, deltas)
        ans = tok.decode(out[len(ids):]).strip().replace("\n", " ")
        print(f"  {q[:52]:54s} -> {ans[:80]}", flush=True)

# Шаблон синтеза: сборник разборов -> общий вывод на чистом стводе (без дельт)
SYNTH_PROMPT = """Ниже приведены разборы двух приказов.

[Разбор приказа 417-ПР]
{D1}

[Разбор приказа 902-К]
{D2}

Задача: сравни оба приказа по срокам и размерам платежей и сделай общий вывод."""

def capacity_run(tok, model, a, layers):
    """Замер ёмкости дельты: K документов -> bake -> CE на отложенных с дельтой и без.
    Кривая 'выигрыш на отложенном = f(K)': точка насыщения = ёмкость домена."""
    docs = []
    with open(a.corpus, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            t = d.get("text") or d.get("raw") or ""
            if len(t) > 200:
                docs.append(t)
    rng = random.Random(a.seed)
    rng.shuffle(docs)
    train, holdout = docs[:a.k], docs[a.k:a.k + a.holdout]
    hold_ids = []
    for t in holdout:
        hold_ids += tok.encode(t[:2400]).ids + [1]
    hx = mx.array([hold_ids[: (len(hold_ids) // 1024) * 1024 or 1024][:1024]])
    ce0 = float(lm_loss(model, hx))
    print(f"корпус {a.corpus}: всего {len(docs)} док, обучаем на K={a.k}, отложено {a.holdout} "
          f"({int(hx.size)} ток); CE базы на отложенном: {ce0:.4f}", flush=True)
    deltas = mk_deltas(layers, a.rank, mask_frac=a.mask, seed=a.seed, ste=a.ste)
    import mlx.optimizers as optim
    group = nn.Module(); group.d = deltas
    loss_g = mx.value_and_grad(lambda g, x: lm_loss(model, x, g.d))
    opt = optim.Adam(learning_rate=a.lr, betas=(0.9, 0.95))
    opt.init(group.parameters())
    train_ids = []
    for t in train:
        train_ids += tok.encode(t[:2400]).ids + [1]
    W = min(1024, len(train_ids))
    t0 = time.time()
    for s in range(a.steps):
        off = rng.randrange(0, max(1, len(train_ids) - W))
        x = mx.array([train_ids[off:off + W]])
        L, g = loss_g(group, x)
        opt.update(group, g)
        mx.eval(group.parameters(), L)
        if (s + 1) % 50 == 0:
            print(f"  step {s+1}/{a.steps}: train CE {float(L):.4f} ({time.time()-t0:.0f}s)", flush=True)
    ce1 = float(lm_loss(model, hx, deltas))
    print(f"ИТОГ K={a.k}: CE базы {ce0:.4f} -> CE с дельтой {ce1:.4f}, "
          f"выигрыш {ce0-ce1:+.4f} нат ({100*(ce0-ce1)/ce0:+.1f}%)", flush=True)
    if a.ternary:
        for mm in deltas.values():
            for mods in mm.values():
                for d in mods:
                    for name in ("A", "B"):
                        w = getattr(d, name)
                        alpha = mx.mean(mx.abs(w), axis=0, keepdims=True)
                        wq = alpha * mx.clip(mx.round(w / alpha), -1, 1)
                        setattr(d, name, wq.astype(mx.float16))
        mx.eval(group.parameters())
        ce2 = float(lm_loss(model, hx, deltas))
        print(f"ТЕРНАРНО: CE с дельтой {ce2:.4f}, выигрыш {ce0-ce2:+.4f} нат "
              f"({100*(ce0-ce2)/ce0:+.1f}%), деградация vs fp16: {ce2-ce1:+.4f} нат", flush=True)

def synthesize(tok, model, paths):
    """Конвейер многодоменного ответа: домен А -> домен Б -> синтез на чистом стволе.
    Дельты НЕ суммируются: каждая активна только на своём проходе."""
    digests = []
    for p, probe_set in zip(paths, (PROBES, PROBES_902)):
        deltas = load_delta(p)
        meta = json.load(open(p + ".meta.json"))
        print(f"--- проход [{os.path.basename(p)}, base step {meta['base_step']}] ---", flush=True)
        lines = []
        for q in probe_set[:4]:
            ids = tok.encode(q).ids
            out = gen(model, ids, deltas, n=28)
            ans = tok.decode(out[len(ids):]).strip().replace("\n", " ")
            lines.append(f"{q.strip()} {ans}")
            print(f"  {q[:52]:54s} -> {ans[:84]}", flush=True)
        digests.append("\n".join(lines))
        del deltas
    prompt = SYNTH_PROMPT.replace("{D1}", digests[0]).replace("{D2}", digests[1])
    print("--- синтез (чистый створ, без дельт) ---", flush=True)
    print(f"  вопрос: {prompt.splitlines()[-1]}", flush=True)
    ids = tok.encode(prompt).ids
    out = gen(model, ids, None, n=48)
    print(f"  ответ:  {tok.decode(out[len(ids):]).strip()[:400]}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bake", "probe", "synthesize", "capacity"])
    ap.add_argument("--doc", default=None, help="файл документа (default: встроенный)")
    ap.add_argument("--bg-doc", default=None, help="bake: фоновый документ БЕЗ капсулы (отрицательные примеры)")
    ap.add_argument("--qa-frac", type=float, default=0.3, help="bake: доля QA-пар в батче")
    ap.add_argument("--bg-frac", type=float, default=0.2, help="bake: доля фонового текста без капсулы")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--layers", default="15-28")
    ap.add_argument("--out", default=f"{BASE}/deltas/pr417_delta.npz")
    ap.add_argument("--delta", default=None, help="запятая — несколько файлов (сумма на слое)")
    ap.add_argument("--trap", action="store_true", help="добавить пробы-ловушки с ложной посылкой")
    ap.add_argument("--conflict", action="store_true", help="bake: учить противоречащую редакцию DOC_CONFLICT")
    ap.add_argument("--corpus", default=f"{BASE}/data/store/ru_wiki_clean.jsonl", help="capacity: jsonl {text|raw}")
    ap.add_argument("--k", type=int, default=100, help="capacity: число документов в обучении")
    ap.add_argument("--holdout", type=int, default=20, help="capacity: число отложенных документов")
    ap.add_argument("--ternary", action="store_true", help="capacity: после замера квантовать дельту в 1.58 бит")
    ap.add_argument("--ste", action="store_true", help="bake/capacity: родная тернарность дельты через STE")
    ap.add_argument("--domain", default=None, help="bake: имя домена -> запись карточки в реестр")
    ap.add_argument("--desc", default=None, help="bake: описание домена для карточки")
    ap.add_argument("--mask", type=float, default=0.0, help="доля выходных каналов на матрицу (0 = без маски)")
    ap.add_argument("--seed", type=int, default=1, help="сид маски: разные дельты = разные подпространства")
    ap.add_argument("--loop3", action="store_true", help="луп слоёв 8–30 ×3 (печка = боевой инференс)")
    ap.add_argument("--maxratio", type=float, default=0.0,
                    help="норм-предохранитель: ||h_delta - h_base||/||h_base|| <= R (0 = выкл); лечит пережарку")
    ap.add_argument("--pack", action="store_true", help="bake: сохранить дельту в тернарной упаковке (2 бита/вес)")
    ap.add_argument("--probes", default="417", choices=["417", "902", "all"],
                    help="набор проб: 417 — приказ 417-ПР, 902 — приказ 902-К, all — оба")
    a = ap.parse_args()
    if a.loop3:
        LOOP.update(passes=3)
        print("луп: слои 8–30 ×3 (режим боевого инференса)", flush=True)
    layers = list(range(int(a.layers.split("-")[0]), int(a.layers.split("-")[1]) + 1))
    tok = Tokenizer.from_file(TOK)
    model, step, tag = load_trunk()
    print(f"створ: {tag} step {step}; дельты на слоях {layers[0]}..{layers[-1]}, ранг {a.rank}", flush=True)

    if a.mode == "capacity":
        capacity_run(tok, model, a, layers)
        return

    if a.mode == "bake":
        doc = open(a.doc, encoding="utf-8").read() if a.doc else \
              (DOC_CONFLICT if a.conflict else DOC)
        ids = tok.encode(doc).ids + [1]
        print(f"документ: {len(ids)} токенов", flush=True)
        deltas = mk_deltas(layers, a.rank, mask_frac=a.mask, seed=a.seed, ste=a.ste)
        if a.mask > 0:
            tot = int(sum(int(d.M.sum()) for mm in deltas.values() for mods in mm.values() for d in mods))
            print(f"маски каналов: frac={a.mask}, seed={a.seed}, активных каналов суммарно {tot}", flush=True)
        run_probes(tok, model, None, "база (без дельты)")
        import mlx.optimizers as optim
        import random as _rnd
        rng = _rnd.Random(17)
        W = min(2048, len(ids))                # большие пакеты: окна, не один гигантский forward
        group = nn.Module()
        group.d = deltas
        loss_g = mx.value_and_grad(lambda g, x: lm_loss(model, x, g.d))
        opt = optim.Adam(learning_rate=a.lr, betas=(0.9, 0.95))
        opt.init(group.parameters())
        # --- QA-пары из пунктов документа (учим отвечать ПО СУТИ, не с пункта 1) ---
        import re as _re
        qa_ids = []
        for it in _re.findall(r"(?m)^\d+\.\s+(.+?)(?=^\d+\.\s|\Z)", doc, _re.S):
            it1 = " ".join(it.split())
            low = it1.lower()
            q = None
            if "штраф" in low: q = "Какой штраф установлен документом?"
            elif "ставк" in low: q = "Какая ставка установлена документом?"
            elif "срок рассмотрения" in low: q = "Какой срок рассмотрения обращения установлен?"
            elif "срок действия" in low: q = "Какой срок действия установлен?"
            elif "вступает в силу" in low: q = "Когда документ вступает в силу?"
            elif "ответственным органом" in low or "проводит" in low: q = "Какой орган ответственен по документу?"
            elif "стоимость" in low: q = "Какова стоимость по документу?"
            if q:
                qa_ids.append((tok.encode(q).ids, tok.encode(it1).ids + [1]))
        bg_ids = tok.encode(open(a.bg_doc, encoding="utf-8").read()).ids + [1] if a.bg_doc else []
        if qa_ids:
            print(f"QA-пар: {len(qa_ids)}, фоновый текст: {len(bg_ids)} токенов", flush=True)
        neg_g = mx.value_and_grad(lambda g2, xx: mx.mean((t3_fwd(model, xx, g2.d) - t3_fwd(model, xx)) ** 2))
        t0 = time.time()
        for s in range(a.steps):
            r = rng.random()
            if r < a.qa_frac and qa_ids:
                q, an = qa_ids[rng.randrange(len(qa_ids))]
                x = mx.array([(q + an)[-W:]])
                L, g = loss_g(group, x)
            elif r < a.qa_frac + a.bg_frac and bg_ids:
                off = rng.randrange(0, max(1, len(bg_ids) - W))
                x = mx.array([bg_ids[off:off + W]])
                L, g = neg_g(group, x)   # фон без капсулы: возмущение выхода -> 0
            else:
                off = rng.randrange(0, max(1, len(ids) - W))
                x = mx.array([ids[off:off + W]])
                L, g = loss_g(group, x)
            opt.update(group, g)
            mx.eval(group.parameters(), L)
            if a.maxratio > 0 and (s + 1) % 10 == 0:
                # норм-предохранитель: отношение возмущения выхода к чистому; проецируем B
                h0 = t3_fwd(model, x)
                h1 = t3_fwd(model, x, deltas)
                num = float(mx.sqrt(mx.sum((h1 - h0) ** 2)))
                den = float(mx.sqrt(mx.sum(h0 ** 2))) + 1e-8
                ratio = num / den
                if ratio > a.maxratio:
                    k = a.maxratio / ratio
                    for mm in deltas.values():
                        for mods in mm.values():
                            for d in mods:
                                d.B = d.B * k
                    mx.eval(group.parameters())
                    print(f"  [norm-guard] step {s+1}: ratio {ratio:.3f} > {a.maxratio} -> B ×{k:.3f}", flush=True)
            if (s + 1) % 25 == 0:
                print(f"  step {s+1}: loss {float(L):.4f} ({time.time()-t0:.0f}s)", flush=True)
            if (s + 1) % 100 == 0:
                run_probes(tok, model, deltas, f"step {s+1}")
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        save_delta(deltas, a.out, {"rank": a.rank, "layers": layers, "lr": a.lr,
                                   "steps": a.steps, "base_step": step, "doc_tokens": len(ids),
                                   "mask_frac": a.mask, "seed": a.seed, "ste": bool(a.ste),
                                   "loop3": bool(a.loop3)}, pack=a.pack)
        mb = os.path.getsize(a.out) / 1e6
        print(f"дельта сохранена: {a.out} ({mb:.1f} МБ)", flush=True)
        if a.domain:
            import domains as dm
            reg = dm.load()
            card = dm.add_card(reg, {
                "name": a.domain, "desc": a.desc or a.domain, "src": a.doc or ("conflict" if a.conflict else "builtin"),
                "docs": 1, "tokens": len(ids), "delta": os.path.relpath(a.out, BASE),
                "layers": layers, "rank": a.rank, "mask_frac": a.mask, "ste": bool(a.ste),
                "base_step": step, "terms": dm.entities(doc), "vocab": dm.card_terms(doc)[1],
            })
            dm.save(reg)
            print(f"карточка домена '{card['id']}' v{card['version']}: терминов {len(card['terms'])}", flush=True)
        run_probes(tok, model, deltas, "финал (с дельтой)")
    else:
        paths = [p for p in (a.delta or "").split(",") if p]
        deltas = merge_deltas(*[load_delta(p) for p in paths]) if paths else None
        if deltas:
            for p in paths:
                meta = json.load(open(p + ".meta.json"))
                print(f"дельта: {p} (base step {meta['base_step']}, {meta['bytes']/1e6:.1f} МБ)", flush=True)
        if a.mode == "synthesize":
            paths = [p for p in (a.delta or "").split(",") if p]
            assert len(paths) == 2, "synthesize: нужно ровно 2 дельты через запятую"
            synthesize(tok, model, paths)
            return
        if a.probes == "417":
            probes = PROBES + (PROBES_TRAP if a.trap else [])
        elif a.probes == "902":
            probes = PROBES_902
        else:
            probes = PROBES + PROBES_902 + (PROBES_TRAP if a.trap else [])
        run_probes(tok, model, deltas, "с дельтой" if deltas else "база", probes)

if __name__ == "__main__":
    main()
