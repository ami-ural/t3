import json, math, os, sys, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mxu
DIM, LAYERS, HEADS, KVH, DFF, V, CTX = 1024, 12, 8, 2, 2816, 120000, 4096
class Lin(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        s = math.sqrt(2.0/d_in)
        self.latent = mx.random.normal((d_in, d_out)) * s
    def __call__(self, x):
        w = self.latent.astype(mx.float16)
        a = mx.mean(mx.abs(w), axis=0, keepdims=True)
        wq = a * mx.clip(mx.round(w/a), -1, 1)
        return x @ (w + mx.stop_gradient(wq - w))
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.RMSNorm(DIM); self.qkv = Lin(DIM, (HEADS+2*KVH)*(DIM//HEADS))
        self.proj = Lin(DIM, DIM); self.ln2 = nn.RMSNorm(DIM)
        self.gate = Lin(DIM, DFF); self.up = Lin(DIM, DFF); self.down = Lin(DFF, DIM)
        self.hd = DIM//HEADS
    def __call__(self, x):
        B,T,_ = x.shape
        q = self.ln1(x)
        q = self.qkv(q).reshape(B,T,HEADS+2*KVH,self.hd)
        qh,kh,vh = q[:,:,:HEADS], q[:,:,HEADS:HEADS+KVH], q[:,:,HEADS+KVH:]
        inv = (1.0/10000.0)**(mx.arange(self.hd//2)/(self.hd//2))
        ang = mx.arange(T)[:,None]*inv[None,:]
        cos,sin = mx.cos(ang)[None,:,None,:], mx.sin(ang)[None,:,None,:]
        def rope(t):
            h=self.hd//2; t1,t2 = t[...,:h], t[...,h:]
            return mx.concatenate([t1*cos-t2*sin, t1*sin+t2*cos], axis=-1)
        qh,kh = rope(qh), rope(kh)
        kh = mx.repeat(kh, HEADS//KVH, axis=2); vh = mx.repeat(vh, HEADS//KVH, axis=2)
        _mask = mx.where(mx.tril(mx.ones((T,T))), 0.0, -mx.inf)[None,None]
        att = mx.fast.scaled_dot_product_attention(qh.transpose(0,2,1,3), kh.transpose(0,2,1,3),
                vh.transpose(0,2,1,3), scale=self.hd**-0.5, mask=_mask)
        att = att.transpose(0,2,1,3).reshape(B,T,-1)
        x = x + self.proj(att)
        h2 = self.ln2(x)
        return x + self.down(nn.silu(self.gate(h2))*self.up(h2))
class Proxy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, DIM)
        self.blocks = [Block() for _ in range(LAYERS)]
        self.lnf = nn.RMSNorm(DIM)
        self.head_w = self.embed.weight
    def __call__(self, ids):
        h = self.embed(ids)
        for b in self.blocks: h = b(h)
        return self.lnf(h)
model = Proxy(); mx.eval(model.parameters())
model.load_weights([(k[2:].replace("|","."), v) for k, v in mx.load(os.environ.get("SCORER", "checkpoints/scorer/model.npz")).items()])
mx.eval(model.parameters())
print("скорер загружен", flush=True)
class Data:
    def __init__(self, seed=4242):
        import random
        self.rng = random.Random(seed)
        all_sh = sorted(f"data/shards/{f}" for f in os.listdir("data/shards") if f.endswith(".u32"))
        half = os.environ.get("HALF", "none")
        rng_spec = os.environ.get("RANGE", "")
        if rng_spec:
            a, b = rng_spec.split("-")
            self.shards = all_sh[int(a):int(b)+1]
        elif False: pass
        if half == "even":
            self.shards = [s for i, s in enumerate(all_sh) if i % 2 == 0]
        elif half == "odd":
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
                out[i, ctx-need:ctx-need+take] = self.cur[self.pos:self.pos+take].astype(np.int32)
                self.pos += take; need -= take
                if self.pos >= self.cur.size: self.cur = None
        return mx.array(out)
data = Data(); lg = model.head_w
done = 0; target = float(sys.argv[1]) if len(sys.argv) > 1 else 3.5e9
out = open("data/shards/scores.f16", "wb"); t0 = time.time()
while done < target:
    ids = data.batch(2, CTX)
    h = model(ids)
    logits = (h[:, :-1, :] @ mx.transpose(lg)).astype(mx.float32)
    ce = (mx.logsumexp(logits, -1) - mx.take_along_axis(logits, ids[:, 1:][:, :, None], 2).squeeze(2)).astype(mx.float16)
    out.write(np.asarray(ce).tobytes()); done += ce.size
    if int(done) % 100000000 < 8192:
        print(f"  {done/1e9:.2f} млрд, {(time.time()-t0)/60:.0f} мин", flush=True)
out.close(); print("SCORE-DONE", done/1e9)
