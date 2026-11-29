#!/usr/bin/env python3
# probe_logits_mlx.py — дамп логитов MLX-ствола на заданных ids (паритет-проба против gguf).
# Использует тот же контур, что и MLX-сервер: delta_lab.load_trunk + KVSession, passes=1.
import sys
import numpy as np
import mlx.core as mx
import delta_lab as dl

ids = [int(x) for x in sys.argv[1].split(",")]
dl.LOOP.update(passes=1)
model, step, tag = dl.load_trunk()
sess = dl.KVSession(model, None)
h = sess.prefill(mx.array([ids]))
lg = (h[:, -1] @ mx.transpose(model.head_w)).astype(mx.float32)
v = np.asarray(lg[0], dtype=np.float32)
np.save("/tmp/t3_logits_mlx.npy", v)
print(f"step {step} tag {tag} ids {len(ids)} vocab {v.size}")
from tokenizers import Tokenizer
tok = Tokenizer.from_file(dl.TOK)
top = np.argpartition(-v, 5)[:5]
top = top[np.argsort(-v[top])]
print("top-5:")
for i in top:
    print(f"  {i}  {v[i]:.4f}  {tok.id_to_token(int(i))!r}")
