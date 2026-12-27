# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Adapt tuple and dtype constexpr parameters to libtriton_jit's scalar ABI."""

import triton
import triton.language as tl

from flaggems_vllm.ops.fused_qk_norm_rope import _fused_qk_norm_rope_kernel
from flaggems_vllm.ops.fused_qk_rmsnorm_rope_gate import (
    _fused_qk_rmsnorm_rope_gate_kernel,
)
from flaggems_vllm.ops.grouped_topk import _legacy_sigmoid
from flaggems_vllm.ops.pad_indexer_heads import _pad_indexer_heads_kernel
from flaggems_vllm.ops.qwen4.hc_combine import _hc_combine_kernel


def _jit(fn):
    while not isinstance(fn, triton.runtime.JITFunction):
        fn = fn.fn
    return fn


_combine = _jit(_hc_combine_kernel)
_pad = _jit(_pad_indexer_heads_kernel)


@triton.jit
def _dense_combine(r, b, i, out, D: tl.constexpr, H: tl.constexpr, GATED: tl.constexpr):
    _combine(r, b, i, out, (0, D, H, H * D, D, H, GATED), 512, True)


@triton.jit(do_not_specialize=["m", "h", "pad"])
def _dense_pad(x, y, m, h, pad, TAIL: tl.constexpr, ITEM: tl.constexpr):
    _pad(x, y, m, h, pad, TAIL, ITEM, True, ((), (), 1, 0, True), 8192, 1024)


@triton.jit(do_not_specialize=["eps"])
def _rope(
    qkv,
    qw,
    kw,
    cache,
    pos,
    eps,
    Q: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    NEOX: tl.constexpr,
):
    _fused_qk_norm_rope_kernel(
        qkv,
        qw,
        kw,
        cache,
        pos,
        (Q + K + V) * D,
        R,
        eps,
        Q,
        K,
        D,
        D,
        D // 2,
        R,
        R // 2,
        NEOX,
        qkv.dtype.element_ty,
        4,
        1,
    )


@triton.jit(do_not_specialize=["eps", "beta"])
def _rope_gate(
    q,
    k,
    y,
    z,
    gate,
    qw,
    kw,
    cache,
    pos,
    eps,
    beta,
    Q: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
):
    _fused_qk_rmsnorm_rope_gate_kernel(
        q,
        k,
        y,
        z,
        gate,
        qw,
        kw,
        cache,
        pos,
        0,
        1,
        2 * Q * D,
        K * D,
        Q * D,
        K * D,
        Q * D,
        R,
        eps,
        beta,
        Q,
        K,
        D,
        R,
        R // 2,
        q.dtype.element_ty,
        D,
        R // 2,
        R < D,
        False,
        0,
        0,
    )


@triton.jit
def _score(value, SIGMOID: tl.constexpr, FAST: tl.constexpr):
    if SIGMOID:
        if FAST:
            return tl.sigmoid(value.to(tl.float32))
        else:
            return _legacy_sigmoid(value, value.dtype).to(tl.float32)
    else:
        return value.to(tl.float32)


@triton.jit
def _route(
    scores,
    bias,
    weights,
    ids,
    scale,
    m,
    pitch,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUPS: tl.constexpr,
    KEEP: tl.constexpr,
    TOPK: tl.constexpr,
    RENORM: tl.constexpr,
    SIGMOID: tl.constexpr,
    FAST: tl.constexpr,
):
    # Stable rank and lowest-index tie break without packed INT64 topk.
    row = tl.program_id(0) + tl.program_id(1) * tl.num_programs(0)
    if row >= m:
        return
    j = tl.arange(0, BLOCK)
    valid = j < EXPERTS
    raw = tl.load(scores + row * pitch + j, valid, 0.0)
    x = _score(raw, SIGMOID, FAST)
    b = tl.load(bias + j, valid, 0.0)
    if FAST:
        rank = x + b.to(tl.float32)
    else:
        # Match the generic API's input-precision sigmoid, bias and group sum.
        rank = (x + b.to(raw.dtype).to(tl.float32)).to(raw.dtype).to(tl.float32)
    live = valid
    if GROUPS > 1:
        width: tl.constexpr = EXPERTS // GROUPS
        padded: tl.constexpr = BLOCK // width
        tiled = tl.reshape(tl.where(valid, rank, -float("inf")), (padded, width))
        col = tl.arange(0, width)[None, :]
        best = tl.max(tiled, 1)
        i = tl.min(tl.where(tiled == best[:, None], col, width), 1)
        second = tl.max(tl.where(col != i[:, None], tiled, -float("inf")), 1)
        priority = best + second
        if not FAST:
            priority = priority.to(raw.dtype).to(tl.float32)
        group = tl.arange(0, padded)
        available = group < GROUPS
        live = j < 0
        for _ in tl.static_range(KEEP):
            value = tl.max(tl.where(available, priority, -float("inf")), 0)
            winner = tl.min(tl.where(available & (priority == value), group, GROUPS), 0)
            live = live | (valid & ((j // width) == winner))
            available = available & (group != winner)
    total = 0.0
    for step in tl.static_range(TOPK):
        value = tl.max(tl.where(live, rank, -float("inf")), 0)
        winner = tl.min(tl.where(live & (rank == value), j, EXPERTS), 0)
        # Nonfinite scores are outside the numerical contract. Keep IDs bounded.
        fallback = tl.min(tl.where(live, j, EXPERTS), 0)
        winner = tl.where(winner == EXPERTS, tl.minimum(fallback, EXPERTS - 1), winner)
        v = _score(tl.load(scores + row * pitch + winner), SIGMOID, FAST)
        tl.store(ids + row * TOPK + step, winner)
        tl.store(weights + row * TOPK + step, v)
        total += v
        live = live & (j != winner)
    factor = scale
    if RENORM:
        factor = scale / (total + 1.0e-20)
    for step in tl.static_range(TOPK):
        dst = weights + row * TOPK + step
        tl.store(dst, tl.load(dst) * factor)
