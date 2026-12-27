# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Test-only Python launch baselines for the four MLU-specific benchmark paths.

These launch the same private kernels as C++ for the benchmark shapes. The
correctness oracle is computed independently by check_mlu.sample.
"""

import torch
import triton

from flaggems_vllm._cpp_mlu import _route
from flaggems_vllm._cpp_mlu_fp8 import _cache, _inv, _quant


def _grid(rows):
    tiles = triton.cdiv(rows, 16383)
    return triton.cdiv(rows, tiles), tiles


def route(scores, groups, keep, topk, renorm, scale, bias, scoring):
    m, experts = scores.shape
    w = torch.empty((m, topk), device=scores.device, dtype=torch.float32)
    ids = torch.empty_like(w, dtype=torch.int32)
    width = experts // groups
    fast = (
        experts <= 256
        and topk <= 8
        and (groups == 1 or (width <= 32 and width * keep <= 128))
    )
    _route[_grid(m)](
        scores,
        bias,
        w,
        ids,
        scale,
        m,
        scores.stride(0),
        experts,
        triton.next_power_of_2(experts),
        groups,
        keep,
        topk,
        renorm,
        scoring == 1,
        fast,
        num_warps=1,
        num_stages=1,
    )
    return w, ids


def quant(x, group, eps=1e-10, dtype=torch.float32):
    m, d = x.shape
    groups = x.numel() // group
    fp32 = dtype == torch.float32
    q = torch.empty_like(x, dtype=dtype)
    s = torch.empty((m, d // group), device=x.device, dtype=torch.float32)
    _quant[(min(groups, 16383),)](
        x,
        q if fp32 else q.view(torch.uint8),
        s,
        eps,
        groups,
        group,
        False,
        fp32,
        num_warps=1,
        num_stages=1,
    )
    return q, s


def cache(k, out, slots, block, fmt):
    assert block == 128 and fmt == "ue8m0"
    pages, page, _ = out.shape
    scales = out.view(pages, -1)[:, page * 128 :].view(torch.float32)
    m = k.size(0)
    _cache[_grid(m)](k, out, scales, slots, pages, m, page, num_warps=1, num_stages=1)


def inv(
    x,
    pos,
    table,
    groups,
    per,
    nope=448,
    rope=64,
    block=128,
    eps=1e-10,
    dtype=torch.float8_e4m3fn,
):
    assert (nope, rope, block) == (448, 64, 128)
    m, heads, _ = x.shape
    aligned = triton.cdiv(m, 4) * 4
    q = torch.empty((groups, m, 512 * per), device=x.device, dtype=dtype)
    s = torch.empty((groups, 4 * per, aligned), device=x.device, dtype=torch.float32)
    rows, tiles = _grid(aligned)
    _inv[(rows, heads, tiles)](
        x,
        pos,
        table,
        q.view(torch.uint8),
        s,
        m,
        eps,
        heads,
        per,
        num_warps=1,
        num_stages=1,
    )
    return q.transpose(0, 1), s[:, :, :m].transpose(1, 2).transpose(0, 1)


LAUNCHERS = {
    "grouped_topk": route,
    "per_token_group_quant_fp8": quant,
    "indexer_k_quant_and_cache": cache,
    "fused_inv_rope_fp8_quant": inv,
}
