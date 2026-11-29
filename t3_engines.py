#!/usr/bin/env python3
# t3_engines.py — движки рантайма под единым контуром (поз.64: один сервер, два движка).
#   CEngine  — libt3cpu, CPU-only (машины без GPU; поз.71)
#   MlxEngine— MLX+GPU (арифметика обучения, эталонная семантика; поз.63 v1)
# Автовыбор: GPU свободен (тренер не жрёт unified memory) -> MLX, иначе C.
# Контур (fetch, домены, provenance, think) — в t3_cpu_server.py, движок подменяется.
import os, subprocess
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
TOK = f"{BASE}/tokenizers/bpe_117k/tokenizer.json"


def _sample_np(lg, temp, top_k, rng):
    if temp <= 0 or top_k == 1:
        return int(np.argmax(lg))
    if top_k <= 0:
        mx_ = lg.max()
        e = np.exp((lg - mx_) / temp)
        return int(rng.choice(len(lg), p=(e / e.sum())))
    idx = np.argpartition(lg, -top_k)[-top_k:]
    sub = lg[idx]
    mx_ = sub.max()
    e = np.exp((sub - mx_) / temp)
    return int(rng.choice(idx, p=(e / e.sum())))


class CEngine:
    """C-ядро (libt3cpu): CPU-only, pack-формат, капсулы swap указателем."""
    def __init__(self, bin_path=None, seed=None):
        from t3_engine import T3Engine
        bp = bin_path or f"{BASE}/checkpoints/t3_v2/t3_cpu_pack.bin"
        self.eng = T3Engine(bp, TOK, seed=seed)
        self.tok = self.eng.tok
        self.active_domain = None
    def prefill(self, ids): self.eng.prefill(ids)
    def step(self, t): return self.eng.step(t)
    def logits(self): return self.eng.logits
    def sample(self, temp, top_k, rng): return self.eng.sample(temp, top_k)
    def swap(self, npz_path):
        self.eng.swap(npz_path)
        self.active_domain = self.eng.active_domain
    def unload(self): self.eng.unload_capsule(); self.active_domain = None


class MlxEngine:
    """MLX+GPU: родная арифметика обучения — нулевой дрейф, эталонная семантика."""
    def __init__(self, seed=None):
        import mlx.core as mx
        import delta_lab as dl
        self.mx, self.dl = mx, dl
        dl.LOOP.update(passes=3)
        self.model, self.step_no, self.tag = dl.load_trunk()
        self.tok = __import__("tokenizers").Tokenizer.from_file(dl.TOK)
        self.rng = np.random.default_rng(seed)
        self.sess = dl.KVSession(self.model, None)
        self.active_domain = None
        self._ids = []
    def prefill(self, ids):
        h = self.sess.prefill(self.mx.array([ids]))
        self._lg = (h[:, -1] @ self.mx.transpose(self.model.head_w)).astype(self.mx.float32)
        self._ids = list(ids)
    def step(self, t):
        self._lg = self.sess.step(t)
        self._ids.append(t)
        return self.logits()
    def logits(self):
        return np.asarray(self._lg[0], dtype=np.float32)
    def sample(self, temp, top_k, rng):
        return _sample_np(self.logits(), temp, top_k, self.rng)
    def swap(self, npz_path):
        deltas = self.dl.load_delta(npz_path)
        self.sess.swap(deltas)
        self.active_domain = os.path.basename(npz_path)
    def unload(self):
        self.sess.swap(None)
        self.active_domain = None


def trainer_running():
    try:
        out = subprocess.run(["pgrep", "-f", "train_t3.py --config"],
                             capture_output=True, text=True, timeout=5)
        return bool(out.stdout.strip())
    except Exception:
        return False


def make_engine(kind="auto", bin_path=None, seed=None):
    """auto: GPU-свободен (тренер не работает) -> MLX (эталон), иначе C (CPU)."""
    if kind == "cpu":
        return CEngine(bin_path, seed), "cpu"
    if kind == "mlx":
        eng = MlxEngine(seed)
        return eng, "mlx(gpu)"
    # auto
    if trainer_running():
        return CEngine(bin_path, seed), "cpu(тренер на GPU)"
    try:
        eng = MlxEngine(seed)
        return eng, "mlx(gpu)"
    except Exception:
        return CEngine(bin_path, seed), "cpu(fallback)"
