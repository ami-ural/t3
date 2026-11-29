#!/usr/bin/env python3
# t3_engine.py — обвязка libt3cpu (C-ядро) с API уровня KVSession (delta_lab).
# prefill/step/swap/sample; swap капсулы из npz-дельты через конвертер export_capsule.
# Контур (fetch-протокол, домены, provenance) живёт в t3_cpu_server.py — здесь только механизм.
import ctypes, os, sys, tempfile, time
import numpy as np
from tokenizers import Tokenizer
import export_capsule as ec

BASE = os.path.dirname(os.path.abspath(__file__))
_LIBNAME = {"darwin": "libt3cpu.dylib", "linux": "libt3cpu.so", "win32": "libt3cpu.dll"}[sys.platform]
LIB = ctypes.CDLL(os.path.join(BASE, _LIBNAME))
LIB.t3_init.argtypes = [ctypes.c_char_p]; LIB.t3_init.restype = ctypes.c_int
LIB.t3_prefill.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_int]
LIB.t3_forward.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_int]
LIB.t3_reset_pos.restype = None
LIB.t3_logits.restype = ctypes.POINTER(ctypes.c_float)
LIB.t3_argmax.restype = ctypes.c_int
LIB.t3_sample.argtypes = [ctypes.c_float, ctypes.c_int]; LIB.t3_sample.restype = ctypes.c_int
LIB.t3_seed.argtypes = [ctypes.c_uint64]
LIB.t3_capsule_load.argtypes = [ctypes.c_char_p]; LIB.t3_capsule_load.restype = ctypes.c_int
LIB.t3_capsule_unload.restype = None

FETCH, FETCH_END, EOS = 3, 4, 1   # служебные id (канон §1.5)


class T3Engine:
    """Мозг рантайма: C-ядро (луп ×3, капсулы, prefill) + сэмплер + токенизатор.
    Каркас дёргает prefill/step/swap/sample; позиция и KV-кэш — внутри ядра."""

    def __init__(self, bin_path, tok_path, seed=None):
        rc = LIB.t3_init(os.path.abspath(bin_path).encode())
        assert rc == 0, f"t3_init -> {rc}"
        self.tok = Tokenizer.from_file(tok_path)
        self.V = 120000
        self.active_domain = None
        self._ids = []          # токены текущего прогона (prompt+generated) для ре-префилла
        LIB.t3_seed((seed if seed is not None else time.time_ns()) & 0xFFFFFFFFFFFFFFFF)

    # --- контур токенов ---
    def prefill(self, ids):
        a = (ctypes.c_uint32 * len(ids))(*ids)
        LIB.t3_prefill(a, len(ids))
        self._ids = list(ids)

    def step(self, token):
        a = (ctypes.c_uint32 * 1)(token)
        LIB.t3_forward(a, 1)
        self._ids.append(token)
        return self.logits

    @property
    def logits(self):
        p = LIB.t3_logits()
        return np.frombuffer(ctypes.string_at(p, self.V * 4), dtype=np.float32).copy()

    def sample(self, temp=0.0, top_k=0):
        return LIB.t3_sample(temp, top_k)

    # --- капсулы (виртуальные слои): swap = указатель в ядре ---
    def swap(self, delta_npz=None, layers=range(15, 29)):
        """delta_npz: путь к .npz дельте домена (None = выгрузка).
        Кэш: deltas/<имя>.bin используется если свежее .npz (печка теперь печёт .bin сразу).
        Mid-generation swap делает ре-префилл: KV под капсулой пересчитывается
        (в C-кэше нет частичной инвалидации слоёв 15+, как у KVSession.swap MLX)."""
        if delta_npz is None:
            LIB.t3_capsule_unload(); self.active_domain = None
            return
        cap = os.path.splitext(delta_npz)[0] + ".bin"
        if not (os.path.exists(cap) and os.path.getmtime(cap) >= os.path.getmtime(delta_npz)):
            ec.main(delta_npz, cap, layers=layers)
        rc = LIB.t3_capsule_load(cap.encode())
        assert rc == 0, f"t3_capsule_load -> {rc}"
        self.active_domain = os.path.basename(delta_npz)
        if len(self._ids) > 1:          # ре-префилл под новой капсулой
            LIB.t3_reset_pos()
            self.prefill(self._ids)

    def unload_capsule(self):
        self.swap(None)
