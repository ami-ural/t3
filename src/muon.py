#!/usr/bin/env python3
"""Т-3, реестр п.21/26: Muon на MLX (подготовка к A/B-гейту v2.3).
Матричные параметры (ndim==2, оба измерения >=16): моментум -> ортогонализация
Ньютона-Шульца (квинтическая итерация, Keller Jordan) -> обновление со шкалой
Moonlight 0.2*sqrt(max(m,n)). Прочие параметры (эмбеддинг, нормы, α-скейлы) —
вспомогательный AdamW (optimizer-model consistency, прецедент индустрии).
Интерфейс совместим с MLX Optimizer: update(model, grads), .state, .learning_rate
— чекпоинтинг train_t3.py работает без изменений."""
import math
import mlx.core as mx
import mlx.optimizers as optim
import mlx.utils as mxu

NS = (3.4445, -4.7750, 2.0315)   # квинтические коэффициенты (Keller Jordan)

def _ns(G, steps=5):
    a, b, c = NS
    X = G / (mx.sqrt(mx.sum(G * G)) + 1e-7)      # норма Фробениуса
    t = X.shape[0] > X.shape[1]
    if t:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if t:
        X = X.T
    return X

class Muon(optim.Optimizer):
    def __init__(self, learning_rate=0.02, momentum=0.95, nesterov=True,
                 ns_steps=5, weight_decay=0.0, aux_lr=3e-4, split_qkv=True):
        super().__init__()
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.weight_decay = weight_decay
        self.aux_lr = aux_lr
        self.split_qkv = split_qkv

    def _is_muon(self, p):
        return p.ndim == 2 and min(p.shape) >= 16

    def apply_single(self, gradient, parameter, state):
        if not self._is_muon(parameter):
            # вспомогательный AdamW (переписан компактно; состояние в state)
            t = state.get("t", 1)
            m = state.get("m", mx.zeros_like(gradient))
            v = state.get("v", mx.zeros_like(gradient))
            b1, b2, eps = 0.9, 0.95, 1e-8
            m = b1 * m + (1 - b1) * gradient
            v = b2 * v + (1 - b2) * gradient * gradient
            mh = m / (1 - b1 ** t)
            vh = v / (1 - b2 ** t)
            state["m"], state["v"], state["t"] = m, v, t + 1
            return parameter - self.aux_lr * mh / (mx.sqrt(vh) + eps)
        buf = state.get("buf", mx.zeros_like(gradient))
        buf = self.momentum * buf + (1 - self.momentum) * gradient   # EMA-моментум (канон)
        g = (1 - self.momentum) * gradient + self.momentum * buf if self.nesterov else buf
        if self.split_qkv and g.shape[1] == 3 * g.shape[0]:          # fused QKV (v2.7)
            d = g.shape[0]
            parts = [_ns(g[:, i*d:(i+1)*d].astype(mx.bfloat16), self.ns_steps)
                     for i in range(3)]
            O = mx.concatenate(parts, axis=1).astype(mx.float32)
        else:
            O = _ns(g.astype(mx.bfloat16), self.ns_steps).astype(mx.float32)
        m_, n_ = parameter.shape
        scale = max(1.0, m_ / n_) ** 0.5          # шкала Keller (Moonlight-вариант 0.2*sqrt(max) — флагом)
        upd = scale * O
        if self.weight_decay:
            upd = upd + self.weight_decay * parameter
        state["buf"] = buf
        return parameter - self.learning_rate * upd

    def update(self, model, gradients):
        params = model.parameters()
        def upd(g, p, st):
            return self.apply_single(g, p, st)
        new_params, new_state = self._upd_tree(params, gradients, self.state, upd)
        model.update(new_params)
        self.state = new_state
        mx.eval(model.parameters(), self.state)

    def _upd_tree(self, params, grads, state, fn):
        if isinstance(params, dict):
            np_, ns_ = {}, {}
            for k in params:
                p2, s2 = self._upd_tree(params[k], grads[k],
                                        state.get(k, {}) if isinstance(state, dict) else {},
                                        fn)
                np_[k], ns_[k] = p2, s2
            return np_, ns_
        st = dict(state) if isinstance(state, dict) else {}
        return fn(grads, params, st), st
