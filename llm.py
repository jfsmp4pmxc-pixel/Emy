"""
llm.py — LLM decoder-only (GPT-style) pure Python.
Chỉ dùng: math, random, re, os, pickle, datetime.

Chạy local:
    python llm.py                                  # auto-load hoặc train rồi chat
    RETRAIN=1 python llm.py                        # buộc train lại
    CORPUS=data.txt python llm.py                  # corpus riêng cho lần train đầu
    TRAIN_ONLY=1 python llm.py                     # chỉ train, không vào chat

Dùng trên GitHub Actions:
    TRAIN_ONLY=1 RETRAIN=1 python llm.py
"""
import math
import random
import re
import os
import pickle
from datetime import datetime

# ============================================================
# 1. TENSOR & AUTOGRAD
# ============================================================

def _prod(shape):
    p = 1
    for s in shape: p *= s
    return p

class Tensor:
    __slots__ = ('data', 'shape', 'grad', 'requires_grad', '_prev', '_backward', '_op')
    def __init__(self, data, shape, requires_grad=False, _prev=(), _op=''):
        self.data = data
        self.shape = shape
        self.requires_grad = requires_grad
        self.grad = [0.0] * len(data) if requires_grad else None
        self._prev = _prev
        self._backward = lambda: None
        self._op = _op

    def backward(self):
        topo, seen = [], set()
        def build(v):
            if id(v) not in seen:
                seen.add(id(v))
                for c in v._prev: build(c)
                topo.append(v)
        build(self)
        for i in range(len(self.grad)): self.grad[i] = 1.0
        for v in reversed(topo): v._backward()

    def __add__(self, o): return add(self, o if isinstance(o, Tensor) else _scalar(o, self.shape))
    def __sub__(self, o): return sub(self, o if isinstance(o, Tensor) else _scalar(o, self.shape))
    def __mul__(self, o): return mul(self, o if isinstance(o, Tensor) else _scalar(o, self.shape))
    def __truediv__(self, o): return div(self, o if isinstance(o, Tensor) else _scalar(o, self.shape))
    def __matmul__(self, o): return matmul(self, o)
    def __neg__(self): return neg(self)
    def __pow__(self, p): return power_op(self, p)
    def reshape(self, *s):
        if len(s) == 1 and isinstance(s[0], (tuple, list)): s = tuple(s[0])
        return reshape(self, s)
    def transpose(self, *a):
        if len(a) == 1 and isinstance(a[0], (tuple, list)): a = tuple(a[0])
        return transpose(self, a)

def _scalar(v, shape): return Tensor([float(v)] * _prod(shape), shape)

# ---------- ops ----------

def add(a, b):
    assert a.shape == b.shape
    out = Tensor([x + y for x, y in zip(a.data, b.data)], a.shape,
                 a.requires_grad or b.requires_grad, (a, b), '+')
    if out.requires_grad:
        def _bw():
            if a.requires_grad:
                for i in range(len(a.grad)): a.grad[i] += out.grad[i]
            if b.requires_grad:
                for i in range(len(b.grad)): b.grad[i] += out.grad[i]
        out._backward = _bw
    return out

def sub(a, b):
    assert a.shape == b.shape
    out = Tensor([x - y for x, y in zip(a.data, b.data)], a.shape,
                 a.requires_grad or b.requires_grad, (a, b), '-')
    if out.requires_grad:
        def _bw():
            if a.requires_grad:
                for i in range(len(a.grad)): a.grad[i] += out.grad[i]
            if b.requires_grad:
                for i in range(len(b.grad)): b.grad[i] -= out.grad[i]
        out._backward = _bw
    return out

def mul(a, b):
    assert a.shape == b.shape
    out = Tensor([x * y for x, y in zip(a.data, b.data)], a.shape,
                 a.requires_grad or b.requires_grad, (a, b), '*')
    if out.requires_grad:
        def _bw():
            if a.requires_grad:
                for i in range(len(a.grad)): a.grad[i] += out.grad[i] * b.data[i]
            if b.requires_grad:
                for i in range(len(b.grad)): b.grad[i] += out.grad[i] * a.data[i]
        out._backward = _bw
    return out

def div(a, b):
    assert a.shape == b.shape
    out = Tensor([x / y for x, y in zip(a.data, b.data)], a.shape,
                 a.requires_grad or b.requires_grad, (a, b), '/')
    if out.requires_grad:
        def _bw():
            if a.requires_grad:
                for i in range(len(a.grad)): a.grad[i] += out.grad[i] / b.data[i]
            if b.requires_grad:
                for i in range(len(b.grad)): b.grad[i] -= out.grad[i] * a.data[i] / (b.data[i] * b.data[i])
        out._backward = _bw
    return out

def neg(a):
    out = Tensor([-x for x in a.data], a.shape, a.requires_grad, (a,), 'neg')
    if a.requires_grad:
        def _bw():
            for i in range(len(a.grad)): a.grad[i] -= out.grad[i]
        out._backward = _bw
    return out

def power_op(a, p):
    out = Tensor([x ** p for x in a.data], a.shape, a.requires_grad, (a,), 'pow')
    if a.requires_grad:
        def _bw():
            for i in range(len(a.grad)):
                a.grad[i] += out.grad[i] * p * (a.data[i] ** (p - 1))
        out._backward = _bw
    return out

def exp_op(a):
    out_data = [math.exp(x) for x in a.data]
    out = Tensor(out_data, a.shape, a.requires_grad, (a,), 'exp')
    if a.requires_grad:
        def _bw():
            for i in range(len(a.grad)): a.grad[i] += out.grad[i] * out_data[i]
        out._backward = _bw
    return out

def log_op(a):
    out = Tensor([math.log(x) for x in a.data], a.shape, a.requires_grad, (a,), 'log')
    if a.requires_grad:
        def _bw():
            for i in range(len(a.grad)): a.grad[i] += out.grad[i] / a.data[i]
        out._backward = _bw
    return out

def mean_last(a, keepdims=True):
    C = a.shape[-1]
    outer = _prod(a.shape[:-1]) if len(a.shape) > 1 else 1
    out_data = [0.0] * outer
    for i in range(outer):
        off = i * C; s = 0.0
        for j in range(C): s += a.data[off + j]
        out_data[i] = s / C
    out_shape = a.shape[:-1] + (1,) if keepdims else a.shape[:-1]
    out = Tensor(out_data, out_shape, a.requires_grad, (a,), 'mean')
    if a.requires_grad:
        def _bw():
            for i in range(outer):
                g = out.grad[i] / C; off = i * C
                for j in range(C): a.grad[off + j] += g
        out._backward = _bw
    return out

def matmul(a, b):
    if len(a.shape) == 2 and len(b.shape) == 2:
        return _matmul_2d(a, b)
    ashape, bshape = a.shape, b.shape
    if len(ashape) < len(bshape):
        a = broadcast_to(a, bshape[:-2] + ashape); ashape = a.shape
    if len(bshape) < len(ashape):
        b = broadcast_to(b, ashape[:-2] + bshape); bshape = b.shape
    assert ashape[:-2] == bshape[:-2]
    M, K = ashape[-2], ashape[-1]
    K2, N = bshape[-2], bshape[-1]
    assert K == K2
    batch_shape = ashape[:-2]
    batch_size = _prod(batch_shape) if batch_shape else 1
    ad, bd = a.data, b.data
    out_data = [0.0] * (batch_size * M * N)
    for bb in range(batch_size):
        a_off = bb * M * K; b_off = bb * K * N; o_off = bb * M * N
        for i in range(M):
            iN = o_off + i * N; iK = a_off + i * K
            for k in range(K):
                aik = ad[iK + k]
                kN = b_off + k * N
                for j in range(N):
                    out_data[iN + j] += aik * bd[kN + j]
    out = Tensor(out_data, batch_shape + (M, N),
                 a.requires_grad or b.requires_grad, (a, b), '@')
    if out.requires_grad:
        def _bw():
            od = out.grad
            if a.requires_grad:
                ag = a.grad
                for bb in range(batch_size):
                    a_off = bb*M*K; b_off = bb*K*N; o_off = bb*M*N
                    for i in range(M):
                        iN = o_off + i*N; iK = a_off + i*K
                        for k in range(K):
                            s = 0.0; kN = b_off + k*N
                            for j in range(N): s += od[iN + j] * bd[kN + j]
                            ag[iK + k] += s
            if b.requires_grad:
                bg = b.grad
                for bb in range(batch_size):
                    a_off = bb*M*K; b_off = bb*K*N; o_off = bb*M*N
                    for i in range(M):
                        iK = a_off + i*K; iN = o_off + i*N
                        for k in range(K):
                            aik = ad[iK + k]; kN = b_off + k*N
                            for j in range(N): bg[kN + j] += aik * od[iN + j]
        out._backward = _bw
    return out

def _matmul_2d(a, b):
    M, K = a.shape; K2, N = b.shape
    assert K == K2
    ad, bd = a.data, b.data
    out_data = [0.0] * (M * N)
    for i in range(M):
        iN = i * N; iK = i * K
        for k in range(K):
            aik = ad[iK + k]; kN = k * N
            for j in range(N):
                out_data[iN + j] += aik * bd[kN + j]
    out = Tensor(out_data, (M, N), a.requires_grad or b.requires_grad, (a, b), '@')
    if out.requires_grad:
        def _bw():
            od = out.grad
            if a.requires_grad:
                for i in range(M):
                    for k in range(K):
                        s = 0.0; kN = k * N; iN = i * N
                        for j in range(N): s += od[iN + j] * bd[kN + j]
                        a.grad[i*K + k] += s
            if b.requires_grad:
                for i in range(M):
                    iK = i * K; iN = i * N
                    for k in range(K):
                        aik = ad[iK + k]; kN = k * N
                        for j in range(N): b.grad[kN + j] += aik * od[iN + j]
        out._backward = _bw
    return out

def reshape(a, new_shape):
    new_shape = tuple(new_shape) if not isinstance(new_shape, int) else (new_shape,)
    assert _prod(new_shape) == _prod(a.shape)
    out = Tensor(list(a.data), new_shape, a.requires_grad, (a,), 'reshape')
    if a.requires_grad:
        def _bw():
            for i in range(len(a.grad)): a.grad[i] += out.grad[i]
        out._backward = _bw
    return out

def _strides(shape):
    st = []; s = 1
    for d in reversed(shape):
        st.append(s); s *= d
    st.reverse()
    return st

def transpose(a, axes):
    if not axes: axes = tuple(reversed(range(len(a.shape))))
    axes = tuple(axes)
    new_shape = tuple(a.shape[i] for i in axes)
    src_st = _strides(a.shape)
    n_out = len(a.data)
    out_data = [0.0] * n_out
    for flat in range(n_out):
        idx = []; rem = flat
        for d in reversed(new_shape):
            idx.append(rem % d); rem //= d
        idx.reverse()
        src_idx = [0] * len(a.shape)
        for i, ax in enumerate(axes): src_idx[ax] = idx[i]
        src_flat = 0
        for si, st in zip(src_idx, src_st): src_flat += si * st
        out_data[flat] = a.data[src_flat]
    out = Tensor(out_data, new_shape, a.requires_grad, (a,), 'T')
    if a.requires_grad:
        def _bw():
            for flat in range(n_out):
                idx = []; rem = flat
                for d in reversed(new_shape):
                    idx.append(rem % d); rem //= d
                idx.reverse()
                src_idx = [0] * len(a.shape)
                for i, ax in enumerate(axes): src_idx[ax] = idx[i]
                src_flat = 0
                for si, st in zip(src_idx, src_st): src_flat += si * st
                a.grad[src_flat] += out.grad[flat]
        out._backward = _bw
    return out

def broadcast_to(a, target_shape):
    target_shape = tuple(target_shape)
    if a.shape == target_shape: return a
    src_shape = a.shape
    n = len(target_shape)
    src_pad = (1,) * (n - len(src_shape)) + src_shape
    for s, t in zip(src_pad, target_shape):
        assert s == t or s == 1
    src_st = _strides(src_shape)
    n_t = _prod(target_shape)
    out_data = [0.0] * n_t
    for flat in range(n_t):
        idx = []; rem = flat
        for d in reversed(target_shape):
            idx.append(rem % d); rem //= d
        idx.reverse()
        src_idx = [0 if src_pad[i] == 1 else idx[i] for i in range(n)][n - len(src_shape):]
        src_flat = 0
        for si, st in zip(src_idx, src_st): src_flat += si * st
        out_data[flat] = a.data[src_flat]
    out = Tensor(out_data, target_shape, a.requires_grad, (a,), 'broadcast')
    if a.requires_grad:
        def _bw():
            for flat in range(n_t):
                idx = []; rem = flat
                for d in reversed(target_shape):
                    idx.append(rem % d); rem //= d
                idx.reverse()
                src_idx = [0 if src_pad[i] == 1 else idx[i] for i in range(n)][n - len(src_shape):]
                src_flat = 0
                for si, st in zip(src_idx, src_st): src_flat += si * st
                a.grad[src_flat] += out.grad[flat]
        out._backward = _bw
    return out

def softmax_last(a):
    C = a.shape[-1]
    outer = _prod(a.shape[:-1]) if len(a.shape) > 1 else 1
    out_data = [0.0] * len(a.data)
    for i in range(outer):
        off = i * C
        m = a.data[off]
        for j in range(1, C):
            if a.data[off + j] > m: m = a.data[off + j]
        s = 0.0
        for j in range(C):
            e = math.exp(a.data[off + j] - m)
            out_data[off + j] = e; s += e
        inv = 1.0 / s
        for j in range(C): out_data[off + j] *= inv
    out = Tensor(out_data, a.shape, a.requires_grad, (a,), 'softmax')
    if a.requires_grad:
        def _bw():
            for i in range(outer):
                off = i * C
                dot = 0.0
                for j in range(C): dot += out_data[off + j] * out.grad[off + j]
                for j in range(C):
                    a.grad[off + j] += out_data[off + j] * (out.grad[off + j] - dot)
        out._backward = _bw
    return out

def masked_fill(a, mask, value=-1e9):
    out_data = [v if m else value for v, m in zip(a.data, mask)]
    out = Tensor(out_data, a.shape, a.requires_grad, (a,), 'mask')
    if a.requires_grad:
        def _bw():
            for i in range(len(a.grad)):
                if mask[i]: a.grad[i] += out.grad[i]
        out._backward = _bw
    return out

def gelu(a):
    c = math.sqrt(2.0 / math.pi)
    out_data, cache = [], []
    for x in a.data:
        z = 2.0 * c * (x + 0.044715 * x * x * x)
        s = 1.0 if z > 100.0 else (0.0 if z < -100.0 else 1.0 / (1.0 + math.exp(-z)))
        out_data.append(x * s); cache.append(s)
    out = Tensor(out_data, a.shape, a.requires_grad, (a,), 'gelu')
    if a.requires_grad:
        def _bw():
            for i in range(len(a.grad)):
                x = a.data[i]; s = cache[i]
                fp = 2.0 * c * (1.0 + 3.0 * 0.044715 * x * x)
                a.grad[i] += out.grad[i] * (s + x * s * (1.0 - s) * fp)
        out._backward = _bw
    return out

def embedding_lookup(weight, idx_ints, out_prefix):
    V, C = weight.shape
    N = len(idx_ints)
    out_data = [0.0] * (N * C)
    for i, tok in enumerate(idx_ints):
        ro = tok * C; oo = i * C
        for j in range(C): out_data[oo + j] = weight.data[ro + j]
    out = Tensor(out_data, tuple(out_prefix) + (C,), weight.requires_grad, (weight,), 'embed')
    if weight.requires_grad:
        def _bw():
            for i, tok in enumerate(idx_ints):
                go = i * C; wo = tok * C
                for j in range(C): weight.grad[wo + j] += out.grad[go + j]
        out._backward = _bw
    return out

def concat_axis2(a, b):
    """Concat (B, nh, Ta, hd) + (B, nh, Tb, hd) -> (B, nh, Ta+Tb, hd)."""
    Ba, nha, Ta, hda = a.shape
    Bb, nhb, Tb, hdb = b.shape
    assert Ba == Bb and nha == nhb and hda == hdb
    B, nh, hd = Ba, nha, hda
    T = Ta + Tb
    out_data = [0.0] * (B * nh * T * hd)
    for bi in range(B):
        for hi in range(nh):
            sb = (bi * nh + hi) * Ta * hd
            db = (bi * nh + hi) * T * hd
            for k in range(Ta * hd): out_data[db + k] = a.data[sb + k]
            sb2 = (bi * nh + hi) * Tb * hd
            db2 = db + Ta * hd
            for k in range(Tb * hd): out_data[db2 + k] = b.data[sb2 + k]
    out = Tensor(out_data, (B, nh, T, hd),
                 a.requires_grad or b.requires_grad, (a, b), 'concat')
    if out.requires_grad:
        def _bw():
            for bi in range(B):
                for hi in range(nh):
                    db = (bi * nh + hi) * T * hd
                    sb = (bi * nh + hi) * Ta * hd
                    for k in range(Ta * hd): a.grad[sb + k] += out.grad[db + k]
                    db2 = db + Ta * hd
                    sb2 = (bi * nh + hi) * Tb * hd
                    for k in range(Tb * hd): b.grad[sb2 + k] += out.grad[db2 + k]
        out._backward = _bw
    return out

def cross_entropy_loss(logits, target_ints):
    B, T, V = logits.shape
    N = B * T
    ld = logits.data
    probs = [0.0] * (N * V)
    loss = 0.0
    for i in range(N):
        off = i * V
        m = ld[off]
        for j in range(1, V):
            if ld[off + j] > m: m = ld[off + j]
        s = 0.0
        for j in range(V):
            e = math.exp(ld[off + j] - m)
            probs[off + j] = e; s += e
        inv = 1.0 / s
        for j in range(V): probs[off + j] *= inv
        t = target_ints[i]
        loss += -(ld[off + t] - m - math.log(s))
    loss /= N
    out = Tensor([loss], (1,), logits.requires_grad, (logits,), 'ce')
    if logits.requires_grad:
        def _bw():
            g = out.grad[0] / N
            for i in range(N):
                off = i * V; t = target_ints[i]
                for j in range(V):
                    logits.grad[off + j] += (probs[off + j] - (1.0 if j == t else 0.0)) * g
        out._backward = _bw
    return out

# ============================================================
# 2. LAYERS
# ============================================================

def _randn(rng, shape, std=0.02):
    return Tensor([rng.gauss(0.0, std) for _ in range(_prod(shape))], shape, True)
def _zeros(shape): return Tensor([0.0] * _prod(shape), shape, True)
def _ones(shape):  return Tensor([1.0] * _prod(shape), shape, True)

class Linear:
    def __init__(self, in_f, out_f, bias, rng):
        self.weight = _randn(rng, (in_f, out_f))
        self.bias = _zeros((out_f,)) if bias else None
    def __call__(self, x):
        out = matmul(x, self.weight)
        if self.bias is not None:
            out = add(out, broadcast_to(self.bias, out.shape))
        return out

class LayerNorm:
    def __init__(self, dim, bias=True):
        self.weight = _ones((dim,))
        self.bias = _zeros((dim,)) if bias else None
        self.eps = 1e-5
    def __call__(self, x):
        mean = mean_last(x, True)
        centered = sub(x, broadcast_to(mean, x.shape))
        var = mean_last(mul(centered, centered), True)
        var_eps = add(var, _scalar(self.eps, var.shape))
        inv_std = power_op(var_eps, -0.5)
        normed = mul(centered, broadcast_to(inv_std, x.shape))
        out = mul(normed, broadcast_to(self.weight, x.shape))
        if self.bias is not None:
            out = add(out, broadcast_to(self.bias, x.shape))
        return out

class Attention:
    def __init__(self, cfg, rng):
        self.nh = cfg.n_head
        self.hd = cfg.n_embd // cfg.n_head
        self.q_proj = Linear(cfg.n_embd, cfg.n_embd, cfg.bias, rng)
        self.k_proj = Linear(cfg.n_embd, cfg.n_embd, cfg.bias, rng)
        self.v_proj = Linear(cfg.n_embd, cfg.n_embd, cfg.bias, rng)
        self.o_proj = Linear(cfg.n_embd, cfg.n_embd, cfg.bias, rng)

    def __call__(self, x, mask_bool=None, cache=None, use_cache=False):
        B, T, C = x.shape
        nh, hd = self.nh, self.hd
        q = self.q_proj(x); k = self.k_proj(x); v = self.v_proj(x)
        q = transpose(reshape(q, (B, T, nh, hd)), (0, 2, 1, 3))
        k = transpose(reshape(k, (B, T, nh, hd)), (0, 2, 1, 3))
        v = transpose(reshape(v, (B, T, nh, hd)), (0, 2, 1, 3))

        if cache is not None:
            k_prev, v_prev = cache
            k = concat_axis2(k_prev, k)
            v = concat_axis2(v_prev, v)

        new_cache = (k, v) if use_cache else None

        kT = transpose(k, (0, 1, 3, 2))
        scores = matmul(q, kT)
        scores = mul(scores, _scalar(1.0 / math.sqrt(hd), scores.shape))
        if mask_bool is not None:
            scores = masked_fill(scores, mask_bool)
        att = softmax_last(scores)
        out = matmul(att, v)
        out = transpose(out, (0, 2, 1, 3))
        out = reshape(out, (B, T, C))
        out = self.o_proj(out)
        return out, new_cache

class MLP:
    def __init__(self, cfg, rng):
        self.fc = Linear(cfg.n_embd, 4 * cfg.n_embd, cfg.bias, rng)
        self.proj = Linear(4 * cfg.n_embd, cfg.n_embd, cfg.bias, rng)
    def __call__(self, x): return self.proj(gelu(self.fc(x)))

class Block:
    def __init__(self, cfg, rng):
        self.ln1 = LayerNorm(cfg.n_embd, cfg.bias)
        self.attn = Attention(cfg, rng)
        self.ln2 = LayerNorm(cfg.n_embd, cfg.bias)
        self.mlp = MLP(cfg, rng)
    def __call__(self, x, mask_bool=None, cache=None, use_cache=False):
        a, nc = self.attn(self.ln1(x), mask_bool, cache, use_cache)
        x = add(x, a)
        x = add(x, self.mlp(self.ln2(x)))
        return x, nc

# ============================================================
# 3. CONFIG & GPT
# ============================================================

class Config:
    def __init__(self, **kw):
        self.vocab_size    = kw.get("vocab_size", 0)
        self.block_size    = kw.get("block_size", 64)
        self.n_layer       = kw.get("n_layer", 2)
        self.n_head        = kw.get("n_head", 2)
        self.n_embd        = kw.get("n_embd", 32)          # tăng 24 → 32
        self.bias          = kw.get("bias", False)
        self.batch_size    = kw.get("batch_size", 8)       # tăng 4 → 8
        self.max_iters     = kw.get("max_iters", 600)      # tăng 50 → 600
        self.eval_interval = kw.get("eval_interval", 100)
        self.eval_iters    = kw.get("eval_iters", 8)
        self.lr            = kw.get("lr", 3e-3)            # giảm 5e-3 → 3e-3
        self.min_lr        = kw.get("min_lr", 3e-4)
        self.warmup_iters  = kw.get("warmup_iters", 30)
        self.weight_decay  = kw.get("weight_decay", 0.01)
        self.grad_clip     = kw.get("grad_clip", 1.0)
        self.seed          = kw.get("seed", 1337)
        self.ckpt_dir      = kw.get("ckpt_dir", "checkpoints")
    def to_dict(self): return dict(self.__dict__)
    @classmethod
    def from_dict(cls, d): return cls(**d)

class GPT:
    def __init__(self, cfg):
        self.cfg = cfg
        rng = random.Random(cfg.seed)
        self.tok_emb = _randn(rng, (cfg.vocab_size, cfg.n_embd))
        self.pos_emb = _randn(rng, (cfg.block_size, cfg.n_embd))
        self.blocks = [Block(cfg, rng) for _ in range(cfg.n_layer)]
        self.ln_f = LayerNorm(cfg.n_embd, cfg.bias)

    def parameters(self):
        ps = [self.tok_emb, self.pos_emb]
        for b in self.blocks:
            ps += [b.ln1.weight, b.ln1.bias,
                   b.attn.q_proj.weight, b.attn.q_proj.bias,
                   b.attn.k_proj.weight, b.attn.k_proj.bias,
                   b.attn.v_proj.weight, b.attn.v_proj.bias,
                   b.attn.o_proj.weight, b.attn.o_proj.bias,
                   b.ln2.weight, b.ln2.bias,
                   b.mlp.fc.weight, b.mlp.fc.bias,
                   b.mlp.proj.weight, b.mlp.proj.bias]
        ps += [self.ln_f.weight, self.ln_f.bias]
        return [p for p in ps if p is not None]

    def forward(self, idx_2d, caches=None, use_cache=False):
        B = len(idx_2d); T = len(idx_2d[0])
        offset = caches[0][0].shape[2] if caches else 0
        assert offset + T <= self.cfg.block_size, \
            f"offset+T={offset+T} > block_size={self.cfg.block_size}"

        flat_idx = [tok for row in idx_2d for tok in row]
        tok = embedding_lookup(self.tok_emb, flat_idx, (B, T))
        pos_ids = []
        for _ in range(B):
            pos_ids.extend(range(offset, offset + T))
        pos = embedding_lookup(self.pos_emb, pos_ids, (B, T))
        x = add(tok, pos)

        mask_bool = None
        if T > 1:
            mask_bool = []
            for _ in range(B):
                for _ in range(self.cfg.n_head):
                    for i in range(T):
                        for j in range(T):
                            mask_bool.append(j <= i)

        new_caches = []
        for i, block in enumerate(self.blocks):
            cache = caches[i] if caches else None
            x, nc = block(x, mask_bool, cache, use_cache)
            new_caches.append(nc)

        x = self.ln_f(x)
        w_t = transpose(self.tok_emb, (1, 0))
        logits = matmul(x, w_t)

        if use_cache:
            return logits, new_caches
        return logits

# ============================================================
# 4. TOKENIZER
# ============================================================

class CharTokenizer:
    EXTRA = " .,!?;:'\"()-\n\t0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def __init__(self, text=None, stoi=None):
        if stoi is not None:
            self.stoi = stoi
        else:
            chars = set(text) | set(self.EXTRA)
            self.stoi = {c: i for i, c in enumerate(sorted(chars))}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.vocab_size = len(self.stoi)

    def encode(self, s): return [self.stoi[c] for c in s if c in self.stoi]
    def decode(self, ids): return "".join(self.itos[i] for i in ids)
    def save(self, path):
        with open(path, "wb") as f: pickle.dump(self.stoi, f, protocol=5)
    @staticmethod
    def load(path):
        with open(path, "rb") as f: stoi = pickle.load(f)
        return CharTokenizer(stoi=stoi)

# ============================================================
# 5. DATA
# ============================================================

def get_batch(data, block_size, batch_size, rng):
    xs, ys = [], []
    for _ in range(batch_size):
        i = rng.randrange(0, len(data) - block_size - 1)
        xs.append(list(data[i:i+block_size]))
        ys.append(list(data[i+1:i+1+block_size]))
    return xs, ys

# ============================================================
# 6. OPTIM / TRAINING
# ============================================================

def get_lr(it, cfg):
    if it < cfg.warmup_iters:
        return cfg.lr * (it + 1) / max(1, cfg.warmup_iters)
    if it >= cfg.max_iters: return cfg.min_lr
    r = (it - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * r))

def zero_grad(params):
    for p in params:
        if p.grad is not None:
            for i in range(len(p.grad)): p.grad[i] = 0.0

def clip_grad_norm(params, max_norm):
    total = 0.0
    for p in params:
        if p.grad is not None:
            for g in p.grad: total += g * g
    total = math.sqrt(total)
    if total > max_norm:
        s = max_norm / (total + 1e-8)
        for p in params:
            if p.grad is not None:
                for i in range(len(p.grad)): p.grad[i] *= s

def adamw_step(params, m, v, t, lr, b1, b2, eps, wd):
    for i, p in enumerate(params):
        if p.grad is None: continue
        g = p.grad; md = m[i]; vd = v[i]
        b1p = 1 - b1 ** t; b2p = 1 - b2 ** t
        for k in range(len(p.data)):
            gk = g[k]
            md[k] = b1 * md[k] + (1 - b1) * gk
            vd[k] = b2 * vd[k] + (1 - b2) * gk * gk
            mh = md[k] / b1p; vh = vd[k] / b2p
            upd = mh / (math.sqrt(vh) + eps)
            if wd: upd += wd * p.data[k]
            p.data[k] -= lr * upd

# ============================================================
# 7. GENERATION (với KV-cache)
# ============================================================

def _sample_from(logits_scaled, top_k):
    if top_k is not None:
        k = min(top_k, len(logits_scaled))
        thr = sorted(logits_scaled, reverse=True)[k - 1]
        logits_scaled = [x if x >= thr else -1e30 for x in logits_scaled]
    m = max(logits_scaled)
    probs = [math.exp(x - m) for x in logits_scaled]
    s = sum(probs); probs = [p / s for p in probs]
    r = random.random(); c = 0.0
    for i, p in enumerate(probs):
        c += p
        if r < c: return i
    return len(probs) - 1

def generate_ids(model, prompt_ids, max_new_tokens, temperature=0.8,
                 top_k=40, stop_ids=None):
    """Sinh token với KV-cache. Trả về list ids (prompt + sinh)."""
    V = model.cfg.vocab_size
    max_prompt = model.cfg.block_size - max_new_tokens
    if max_prompt < 1: max_prompt = 1
    prompt = list(prompt_ids[-max_prompt:])
    if not prompt: prompt = [0]

    ids = list(prompt)
    logits, caches = model.forward([ids], caches=None, use_cache=True)

    for step in range(max_new_tokens):
        # Luôn lấy V logits cuối (đúng cho cả prompt lẫn cached single-token)
        last = [x / max(temperature, 1e-8) for x in logits.data[-V:]]
        nxt = _sample_from(last, top_k)
        ids.append(nxt)
        if stop_ids and nxt in stop_ids:
            break
        if step < max_new_tokens - 1:
            if len(ids) >= model.cfg.block_size:
                break
            logits, caches = model.forward([[nxt]], caches=caches, use_cache=True)
    return ids

# ============================================================
# 8. SAVE / LOAD
# ============================================================

def save_model(model, tokenizer, cfg):
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    params = {f"p{i}": (list(p.data), p.shape) for i, p in enumerate(model.parameters())}
    with open(os.path.join(cfg.ckpt_dir, "model.pkl"), "wb") as f:
        pickle.dump({"params": params, "config": cfg.to_dict()}, f, protocol=5)
    tokenizer.save(os.path.join(cfg.ckpt_dir, "tokenizer.pkl"))

def load_model(ckpt_dir="checkpoints"):
    with open(os.path.join(ckpt_dir, "model.pkl"), "rb") as f:
        state = pickle.load(f)
    cfg = Config.from_dict(state["config"])
    model = GPT(cfg)
    for i, p in enumerate(model.parameters()):
        data, shape = state["params"][f"p{i}"]
        p.data = list(data); p.shape = shape
        p.grad = None; p.requires_grad = False
    tok = CharTokenizer.load(os.path.join(ckpt_dir, "tokenizer.pkl"))
    return model, tok, cfg

# ============================================================
# 9. CORPUS MẪU (định dạng hội thoại)
# ============================================================

SAMPLE_TEXT = """Bạn: Xin chào
AI: Chào bạn! Rất vui được gặp bạn.
Bạn: Bạn khỏe không?
AI: Tôi luôn sẵn sàng giúp đỡ. Cảm ơn bạn đã hỏi.
Bạn: Hôm nay trời đẹp quá.
AI: Đúng vậy, thời tiết hôm nay thật tuyệt.
Bạn: Bạn là ai?
AI: Tôi là một trợ lý AI nhỏ được huấn luyện bằng Python thuần.
Bạn: Bạn làm được gì?
AI: Tôi có thể trò chuyện, trả lời câu hỏi và kể chuyện ngắn.
Bạn: Cảm ơn
AI: Không có gì! Chúc bạn một ngày vui vẻ.
Bạn: Tạm biệt
AI: Tạm biệt bạn. Hẹn gặp lại!
""" * 400

# ============================================================
# 10. TRAIN
# ============================================================

def train(cfg, text):
    rng = random.Random(cfg.seed)
    tok = CharTokenizer(text)
    cfg.vocab_size = tok.vocab_size
    ids = tok.encode(text)
    if len(ids) < cfg.block_size * 2 + 2:
        raise ValueError(f"Corpus quá ngắn: {len(ids)} token")
    n = int(len(ids) * 0.9)
    train_data, val_data = ids[:n], ids[n:]
    print(f"Vocab={cfg.vocab_size}  Train={len(train_data)}  Val={len(val_data)}")

    model = GPT(cfg)
    params = model.parameters()
    print(f"Params={sum(_prod(p.shape) for p in params):,}")

    m = [[0.0] * len(p.data) for p in params]
    v = [[0.0] * len(p.data) for p in params]
    best_val = float("inf")
    t0 = datetime.now()

    for it in range(cfg.max_iters):
        lr = get_lr(it, cfg)
        xs, ys = get_batch(train_data, cfg.block_size, cfg.batch_size, rng)
        logits = model.forward(xs)
        targets = [t for row in ys for t in row]
        loss = cross_entropy_loss(logits, targets)
        zero_grad(params)
        loss.backward()
        clip_grad_norm(params, cfg.grad_clip)
        adamw_step(params, m, v, it + 1, lr, 0.9, 0.95, 1e-8, cfg.weight_decay)

        if it % cfg.eval_interval == 0 or it == cfg.max_iters - 1:
            vl_list = []
            for _ in range(cfg.eval_iters):
                xs, ys = get_batch(val_data, cfg.block_size, cfg.batch_size, rng)
                logits = model.forward(xs)
                targets = [t for row in ys for t in row]
                vl = cross_entropy_loss(logits, targets)
                vl_list.append(vl.data[0])
            vl = sum(vl_list) / len(vl_list)
            el = (datetime.now() - t0).total_seconds()
            print(f"iter {it:4d} | lr {lr:.2e} | loss {loss.data[0]:.4f} | val {vl:.4f} | {el:.1f}s")
            if vl < best_val:
                best_val = vl
                save_model(model, tok, cfg)
                print(f"  ↳ saved (val={vl:.4f})")
    print(f"\nDone. Best val={best_val:.4f}")
    return model, tok, cfg

# ============================================================
# 11. CHAT LOOP
# ============================================================

def chat_loop(model, tok, cfg, state):
    history = ""
    nl_ids = set(tok.encode("\n")) or None

    print("\n" + "=" * 55)
    print(" Chat mode — gõ /help để xem lệnh")
    print("=" * 55)

    while True:
        try:
            user = input("You> ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        user = user.strip()
        if not user: continue

        if user.startswith("/"):
            m = re.match(r"^/(\w+)\s*(.*)$", user)
            cmd = m.group(1).lower() if m else ""
            arg = m.group(2).strip() if m else ""
            if cmd in ("quit", "exit", "q"):
                print("Bye."); break
            elif cmd == "clear":
                history = ""; print("[history cleared]")
            elif cmd == "temp":
                try: state["temperature"] = float(arg); print(f"[temp={state['temperature']}]")
                except: print("[usage: /temp 0.8]")
            elif cmd == "topk":
                try:
                    v = int(arg) if arg else None
                    state["top_k"] = v if (v is None or v > 0) else None
                    print(f"[top_k={state['top_k']}]")
                except: print("[usage: /topk 40]")
            elif cmd == "len":
                try: state["max_new_tokens"] = int(arg); print(f"[max_new_tokens={state['max_new_tokens']}]")
                except: print("[usage: /len 30]")
            elif cmd == "help":
                print("/quit  /clear  /temp <v>  /topk <n>  /len <n>  /help")
            else:
                print(f"[unknown: /{cmd}] — gõ /help")
            continue

        # --- chat ---
        max_new = state["max_new_tokens"]
        max_prompt_chars = cfg.block_size - max_new - 8
        if max_prompt_chars < 10: max_prompt_chars = 10
        if len(history) > max_prompt_chars:
            history = history[-max_prompt_chars:]

        prompt_text = history + f"Bạn: {user}\nAI: "
        prompt_ids = tok.encode(prompt_text)
        if not prompt_ids:
            print("AI> (không có token hợp lệ)")
            continue

        out_ids = generate_ids(model, prompt_ids, max_new_tokens=max_new,
                               temperature=state["temperature"],
                               top_k=state["top_k"],
                               stop_ids=nl_ids)
        new_ids = out_ids[len(prompt_ids):]
        response = tok.decode(new_ids).strip()

        if not response:
            print("AI> ...")
            continue

        print(f"AI> {response}")
        history = prompt_text + response + "\n"

# ============================================================
# 12. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    ckpt_dir = "checkpoints"
    model_pkl = os.path.join(ckpt_dir, "model.pkl")
    tok_pkl = os.path.join(ckpt_dir, "tokenizer.pkl")
    force_retrain = os.environ.get("RETRAIN", "0") == "1"

    have_ckpt = os.path.exists(model_pkl) and os.path.exists(tok_pkl)

    if force_retrain or not have_ckpt:
        if force_retrain and have_ckpt:
            print("🔁 RETRAIN=1 → train lại từ đầu")
        else:
            print("🆕 Không tìm thấy checkpoint → train model mới")
        corpus = os.environ.get("CORPUS")
        if corpus and os.path.exists(corpus):
            print(f"📚 Corpus: {corpus}")
            text = open(corpus, encoding="utf-8").read()
        else:
            print("📚 Corpus: SAMPLE_TEXT (hội thoại mẫu)")
            text = SAMPLE_TEXT
        train(Config(), text)

    # TRAIN_ONLY: dùng cho GH Actions (chỉ train, không vào chat)
    if os.environ.get("TRAIN_ONLY", "0") == "1":
        print("✅ TRAIN_ONLY=1 → thoát sau khi train")
        raise SystemExit(0)

    print(f"\n📦 Loading model từ '{ckpt_dir}'...")
    model, tok, cfg = load_model(ckpt_dir)
    n_params = sum(_prod(p.shape) for p in model.parameters())
    print(f"✅ Loaded: vocab={cfg.vocab_size}, params={n_params:,}, "
          f"block_size={cfg.block_size}")

    state = {"temperature": 0.8, "top_k": 40, "max_new_tokens": 30}
    chat_loop(model, tok, cfg, state)