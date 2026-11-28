#!/usr/bin/env python3
# test_prefill.py — сверка M-параллельного prefill с последовательным decode + замер выигрыша.
# Бит-паритет ожидается: та же построчная арифметика (quant_row -> tern_mm_i8), тот же порядок аккумуляции.
import ctypes, numpy as np, time, sys

LIB = ctypes.CDLL("/Users/roman/проекты/t3/libt3cpu.dylib")
LIB.t3_init.argtypes = [ctypes.c_char_p]
LIB.t3_init.restype = ctypes.c_int
LIB.t3_prefill.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_int]
LIB.t3_forward.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_int]
LIB.t3_logits.restype = ctypes.POINTER(ctypes.c_float)
LIB.t3_argmax.restype = ctypes.c_int
LIB.t3_reset_pos.restype = None

BIN = "/Users/roman/проекты/t3/checkpoints/t3_v2/t3_cpu.bin".encode("utf-8")
rc = LIB.t3_init(BIN)
assert rc == 0, f"t3_init -> {rc}"
V = 120000

def logits_copy():
    p = LIB.t3_logits()
    return np.array([p[i] for i in range(V)], dtype=np.float32)

def ids_arr(ids):
    a = (ctypes.c_uint32 * len(ids))(*ids)
    return a

T = int(sys.argv[1]) if len(sys.argv) > 1 else 64
ids = [(7 + i * 37) % 110000 + 5 for i in range(T)]  # фиксированные id из диапазона словаря

# --- путь 1: M-параллельный prefill ---
t0 = time.time()
LIB.t3_prefill(ids_arr(ids), T)
t_pre = time.time() - t0
logits_pre = logits_copy()
am_pre = LIB.t3_argmax()

# --- путь 2: последовательный decode (старый путь) ---
LIB.t3_reset_pos()
t0 = time.time()
LIB.t3_forward(ids_arr(ids), T)
t_seq = time.time() - t0
logits_seq = logits_copy()
am_seq = LIB.t3_argmax()

diff = np.abs(logits_pre - logits_seq)
top5_pre = set(np.argsort(logits_pre)[-5:])
top5_seq = set(np.argsort(logits_seq)[-5:])

print(f"T={T}")
print(f"prefill: {t_pre:.3f} с ({T/t_pre:.1f} ток/с)   decode-seq: {t_seq:.3f} с ({T/t_seq:.1f} ток/с)   выигрыш x{t_seq/t_pre:.2f}")
print(f"max |Δlogit| = {diff.max():.6f}   mean = {diff.mean():.8f}")
print(f"argmax: prefill={am_pre} decode={am_seq}  совпал={am_pre == am_seq}")
print(f"top5 совпали: {top5_pre == top5_seq}  (пересечение {len(top5_pre & top5_seq)}/5)")
