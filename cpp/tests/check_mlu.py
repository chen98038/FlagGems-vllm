# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Integration and paired latency tests for the installed MLU native wheel."""

import importlib
import json
import os
import statistics
import sys
import time
import traceback

import torch
import torch_mlu  # noqa: F401

import flaggems_vllm as g
from flaggems_vllm import _cpp_ops as native

B = torch.bfloat16
INT = torch.int32
F = torch.float32
sync = torch.mlu.synchronize


def rms(x, w):
    return (
        x.float()
        * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        * w.float()
    )


def sample(name, m, dtype):
    h = 2048 if m != 7 else 513

    def rand(*size, dt=dtype):
        return torch.randn(*size, dtype=dt)

    x = rand(m, h)
    w = rand(h)
    if name == "gemma_rms_norm":
        return [x, w, 1e-6], rms(x, 1 + w.float()).to(dtype), []
    if name == "fused_add_rms_norm":
        r = rand(m, h)
        t = x.float() + r.float()
        return [x, r, (h,), w, 1e-6], (rms(t, w).to(dtype), t.to(dtype)), [0, 1]
    if name == "fused_q_kv_rmsnorm":
        k, v = rand(m, 512), rand(512)
        return [x, k, w, v, 1e-6], (rms(x, w).to(dtype), rms(k, v).to(dtype)), []
    if name == "moe_sum":
        a = rand(m, 4, h)
        return [a, torch.zeros_like(x)], a.float().sum(1).to(dtype), [1]
    if name == "hc_expand":
        return [x, 4], x.unsqueeze(1).expand(m, 4, h).contiguous(), []
    if name == "gate_sigmoid_mul":
        a = rand(m, h)
        return [x, a], (x.float() * a.float().sigmoid()).to(dtype), []
    if name == "fused_indexer_weight_scale":
        a, b = rand(m, 32, dt=F), rand(m, 32, 1, dt=F)
        return [a, b, 0.125], a * b.squeeze(-1) * 0.125, []
    if name == "fused_kimi_k3_mla_kv_concat":
        a, b = rand(m, 16, 128), rand(m, 64)
        y = torch.cat((a, b[:, None, :].expand(m, 16, 64)), dim=2)
        return [a, b, torch.zeros_like(y)], y, [2]
    if name == "expand_pools_and_append_tail":
        a = torch.arange(m * 128, dtype=INT).reshape(m, 128) % 83
        lengths = torch.arange(m, dtype=INT) + 4096
        tail = lengths[:, None] // 4 * 4 + torch.arange(3, dtype=INT)
        hist = (a[:, :, None] * 4 + torch.arange(4, dtype=INT)).flatten(1)
        return (
            [a, lengths, 4],
            torch.cat((hist, torch.where(tail < lengths[:, None], tail, -1)), 1),
            [],
        )
    if name == "topk_softplus_sqrt":
        s = torch.stack([torch.randperm(128).float() / 16 - 4 for _ in range(m)])
        v, ids = torch.nn.functional.softplus(s).sqrt().topk(4)
        w = v / v.sum(-1, True)
        return (
            [
                torch.zeros_like(w),
                torch.zeros_like(ids, dtype=INT),
                torch.zeros_like(ids, dtype=INT),
                s,
                True,
                1.0,
            ],
            (w, ids.int(), torch.arange(m * 4, dtype=INT).view(m, 4)),
            [0, 1, 2],
        )
    if name == "compute_global_topk_indices_and_lens":
        idx = torch.arange(128, dtype=INT).repeat(m, 1)
        req = torch.arange(m, dtype=INT)
        table = torch.arange(m * 64, dtype=INT).view(m, 64)
        return (
            [idx, req, table, 16, torch.ones(m, dtype=INT)],
            (idx + req[:, None] * 1024, torch.full((m,), 128, dtype=INT)),
            [],
        )
    if name == "combine_topk_swa_indices":
        idx = torch.arange(m * 32, dtype=INT).view(m, 32) % 61
        args = [
            idx,
            torch.tensor([0, m], dtype=INT),
            torch.tensor([m + 128], dtype=INT),
            torch.tensor([m + 16], dtype=INT),
            16,
            4,
            32,
            512,
            256,
        ]
        y = torch.full((m, 128), -1, dtype=INT)
        y[:, :32] = idx
        y[:, 32:48] = (
            torch.arange(m, dtype=INT)[:, None] + 257 + torch.arange(16, dtype=INT)
        )
        return args, (y, torch.full((m,), 48, dtype=INT)), []
    if name in ("pack_seq_triton", "unpack_seq_triton"):
        a = rand(3 * m, 128)
        lengths = torch.tensor([1, 2] * m, dtype=INT)
        packed = torch.nn.utils.rnn.pad_sequence(
            a.split(lengths.tolist()), batch_first=True, padding_value=-float("inf")
        )
        if name == "pack_seq_triton":
            return [a, lengths, dict(max_length=2)], packed, []
        return [packed, lengths, dict(total_tokens=3 * m)], a, []
    if name == "silu_and_mul_with_clamp":
        y = rand(m, h)
        return (
            [x, y, 3.0],
            (
                torch.nn.functional.silu(x.float().clamp(max=3))
                * y.float().clamp(-3, 3)
            ).to(dtype),
            [],
        )
    if name == "triton_ihc_post":
        r = rand(m, 4, h)
        p = rand(m, 4, dt=F)
        return (
            [x, r, p],
            (x.float()[:, None, :] * p[:, :, None] + r.float()).to(dtype),
            [],
        )
    if name == "triton_ihc_pre":
        a = rand(m, 4, h)
        w = rand(8, 4 * h, dt=F) * 0.01
        s, b = rand(2, dt=F), rand(8, dt=F)
        flat = a.float().flatten(1)
        z = (flat @ w.T) * torch.rsqrt(flat.square().mean(1, True) + 1e-5)
        p = (z[:, :4] * s[0] + b[:4]).sigmoid() + 1e-6
        return (
            [a, w, s, b, 2.0, 1e-6, 1e-5],
            (
                (a.float() * p[:, :, None]).sum(1).to(dtype),
                2 * (z[:, 4:] * s[1] + b[4:]).sigmoid() + 1e-6,
            ),
            [],
        )
    if name == "ple_gate":
        from tests.test_ple_fusion import _gate_norm_reference

        a = [
            rand(m, 4, 2560),
            rand(m, 4, 2560),
            rand(m, 2560),
            *[rand(10240, dt=F) * 0.1 for _ in range(3)],
        ]
        return a + [4, 1e-6], _gate_norm_reference(*a, 1e-6), []
    if name == "hc_combine":
        a = rand(m, h * 4)
        u = rand(m, 4, dt=F)
        y = a.float().view(m, 4, h) + x.float()[:, None, :] * (
            2 * (u / 4).sigmoid()
        ).unsqueeze(-1)
        return [a, x, u, 4], y.flatten(1).to(dtype), []
    if name == "pad_indexer_heads":
        a = rand(m, 16, 128)
        return [a, 16], torch.nn.functional.pad(a, (0, 0, 0, 16)), []
    if name in ("fused_qk_norm_rope", "fused_qk_rmsnorm_rope_gate"):
        angle = rand(256, 32, dt=F)
        table = torch.cat((angle.cos(), angle.sin()), -1).to(dtype)
        pos = torch.arange(m, dtype=torch.int64)
        a, b = rand(128) * 0.1, rand(128) * 0.1
        if name == "fused_qk_norm_rope":
            from tests.test_fused_qk_norm_rope import literal_fused_qk_norm_rope

            args = [rand(m, 12 * 128), 8, 2, 2, 128, 1e-6, a, b, table, True, pos]
            return args, literal_fused_qk_norm_rope(*args), [0]
        from tests.test_fused_qk_rmsnorm_rope_gate import (
            literal_fused_qk_rmsnorm_rope_gate,
        )

        args = [
            rand(m, 16 * 128),
            rand(m, 2 * 128),
            a,
            b,
            table,
            pos,
            1e-6,
            8,
            2,
            128,
            64,
        ]
        return args, literal_fused_qk_rmsnorm_rope_gate(*args), []
    if name.startswith("fused_kimi_k3_mla_") and name.endswith("insert"):
        key = "_key_" in name
        ds = "_ds_mla_" in name
        slots = torch.arange(m, dtype=torch.int64) + 1
        kv, kp = rand(m, 512), rand(m, 64)
        cache = torch.zeros(
            (m // 16 + 2, 16, 656 if ds else 576), dtype=torch.uint8 if ds else dtype
        )
        if key:
            q, kn = rand(m, 8, 192), rand(m, 8, 128)
            target = torch.cat([kn, kp[:, None, :].expand(-1, 8, -1)], -1)
            args = [q, kn, kp, kv]
        else:
            ql, qp = rand(m, 8, 512), rand(m, 8, 64)
            target = torch.cat([ql, qp], -1)
            args = [ql, qp, kv, kp]
        gold = cache.clone()
        if ds:
            from tests.test_fused_kimi_k3_mla_decode_q_concat_ds_mla_insert import (
                expected_outputs,
            )

            _, gold = expected_outputs(
                [
                    torch.zeros(m, 1, 512, dtype=dtype),
                    torch.zeros(m, 1, 64, dtype=dtype),
                    kv,
                    kp,
                    None,
                    cache,
                    slots,
                    16,
                ]
            )
        else:
            gold.view(-1, 576)[slots] = torch.cat((kv, kp), -1)
        return (
            args + [torch.zeros_like(target), cache, slots, 16],
            (target, gold),
            [4, 5],
        )
    if name == "grouped_topk":
        from tests.test_grouped_topk import _torch_padding_routing_reference

        scores = torch.stack([torch.randperm(64).float() / 32 for _ in range(m)])
        b = torch.arange(64).float().square() * 1e-5
        args = [scores, 4, 2, 4, True, 1.0, b, 0]
        return args, _torch_padding_routing_reference(*args), []
    if name == "moe_align_block_size":
        ids = torch.randint(0, 128, (m, 8), dtype=INT)
        return [ids, 16, 128], ids, []
    if name == "fused_kda_gate_chunk_cumsum":
        from tests.test_fused_kda_gate_chunk_cumsum import reference

        args = [rand(1, m, 4, 64), rand(4, dt=F) * 0.1, rand(4, 64, dt=F)]
        return args, reference(*args), []
    if name == "silu_and_mul_quant":
        a = rand(m, 2048)
        lhs, rhs = a.float().chunk(2, 1)
        y = (torch.nn.functional.silu(lhs) * rhs / 0.125).clamp(-448, 448)
        return [a, torch.tensor([0.125])], y.to(torch.float8_e4m3fn), []
    if name == "per_token_group_quant_fp8":
        a = rand(m, 1024)
        z = a.float().view(m, 8, 128)
        s = z.abs().amax(-1).clamp_min(1e-10) / 448
        q = (z / s.unsqueeze(-1)).to(torch.float8_e4m3fn).view(m, 1024)
        return [a, 128, 1e-10, torch.float8_e4m3fn], (q, s), []
    if name == "indexer_k_quant_and_cache":
        k = rand(m, 128)
        slots = torch.arange(m, dtype=torch.long) + 1
        if m > 1:
            slots[-1] = -1
        z = torch.zeros(m // 16 + 2, 16, 132, dtype=torch.uint8)
        ref = z.clone()
        flat = ref.view(ref.size(0), -1)
        for row, slot in zip(k.float(), slots.tolist()):
            if slot < 0:
                continue
            page, j = divmod(slot, 16)
            s = (row.abs().amax().clamp_min(1e-4) / 448).log2().ceil().exp2()
            flat[page, j * 128 : (j + 1) * 128] = (
                (row / s).to(torch.float8_e4m3fn).view(torch.uint8)
            )
            flat[page, 2048:].view(F)[j] = s
        return [k, z, slots, 128, "ue8m0"], ref, [1]
    if name == "fused_inv_rope_fp8_quant":
        a = rand(m, 8, 512)
        pos = torch.arange(m, dtype=torch.long)
        angle = rand(m, 32, dt=F)
        c, s = angle.cos(), angle.sin()
        table = torch.cat([c, s], -1)
        u = a.float()
        lhs, rhs = u[:, :, 448::2].clone(), u[:, :, 449::2].clone()
        u[:, :, 448::2] = lhs * c[:, None] + rhs * s[:, None]
        u[:, :, 449::2] = rhs * c[:, None] - lhs * s[:, None]
        u = u.reshape(m, 1, 32, 128)
        scale = u.abs().amax(-1).clamp_min(1e-10) / 448
        q = (u / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(m, 1, 4096)
        return (
            [a, pos, table, 1, 8, 448, 64, 128, 1e-10, torch.float8_e4m3fn],
            (q, scale),
            [],
        )
    if name == "fused_recurrent_kda_fwd":
        heads, d = 4, 64
        q, k, v = [rand(1, m, heads, d) * 0.2 for _ in range(3)]
        gate = -rand(1, m, heads, d, dt=F).abs() * 0.1
        beta = torch.rand(1, m, heads)
        state = rand(m + 1, heads, d, d, dt=F) * 0.1
        cu = torch.arange(m + 1, dtype=INT)
        ids = cu[1:].clone()

        def normalize(x):
            return x.float() * torch.rsqrt(x.float().square().sum(-1, True) + 1e-6)

        a = normalize(q[0]) * (d**-0.5)
        b = normalize(k[0])
        y = state[1:] * gate[0].exp().unsqueeze(-2)
        val = (v[0].float() - (y * b.unsqueeze(-2)).sum(-1)) * beta[0].unsqueeze(-1)
        y += val.unsqueeze(-1) * b.unsqueeze(-2)
        result = (y * a.unsqueeze(-2)).sum(-1).unsqueeze(0).to(dtype)
        return (
            [q, k, v, gate, beta, None, state, True, cu, ids],
            (result, torch.cat([state[:1], y])),
            [6],
        )
    if name == "rejection_sample":
        from tests.test_rejection_sampler import _fixture

        data, ids = _fixture(
            device=torch.device("cpu"), accepted=(2,) * m, vocab=1024, dtype=dtype
        )
        return (
            list(data.values()),
            (torch.tensor(ids), torch.full((m,), 3, dtype=INT)),
            [],
        )
    if name == "gumbel_sample":
        vocab = 1025
        x = rand(m, vocab, dt=F)
        return (
            [
                x,
                torch.arange(m, dtype=INT),
                torch.zeros(m),
                torch.arange(m, dtype=torch.long) + 17,
                torch.arange(m, dtype=torch.long) + 1,
                True,
                False,
            ],
            x.argmax(-1),
            [],
        )
    if name == "fused_mla_kv_concat":
        from tests.test_fused_mla_kv_concat import literal_fused_mla_kv_concat

        angle = rand(256, 32, dt=F)
        table = torch.cat((angle.cos(), angle.sin()), -1).to(dtype)
        pos = torch.arange(m, dtype=torch.long)
        args = [
            pos,
            rand(m, 8, 64),
            rand(m, 1, 64),
            rand(m, 512),
            table,
            True,
            pos + 1,
            torch.zeros(m // 16 + 2, 16, 576, dtype=dtype),
            "auto",
            torch.ones(1),
        ]
        a, b, c = literal_fused_mla_kv_concat(*args)
        return args, (a, b.unsqueeze(1), c), [1, 2, 7]
    if name in ("mhc_pre", "mhc_pre_broadcast"):
        from tests.test_mhc_ops import mhc_pre_ref
        from tests.test_mhc_pre_broadcast import mhc_pre_broadcast_ref

        broadcast = name == "mhc_pre_broadcast"
        d = 1280
        r = rand(m, d, dt=B) if broadcast else rand(m, 4, d, dt=B)
        fn = rand(24, d if broadcast else 4 * d, dt=F) * 0.1
        args = [
            r,
            fn,
            torch.rand(3) * 0.1,
            rand(24, dt=F) * 0.1,
            1e-6,
            1e-6,
            1e-6,
            1.0,
            3,
        ]
        if broadcast:
            args += [rand(d, dt=B)]
            return args, mhc_pre_broadcast_ref(*args), []
        return args, mhc_pre_ref(*args), []
    raise KeyError(name)


# The MLU Python entry points for these ops share the compatible Triton kernels.
SHARED_KERNELS = {
    "per_token_group_quant_fp8",
    "grouped_topk",
    "indexer_k_quant_and_cache",
    "fused_inv_rope_fp8_quant",
}


def verify_alignment(actual, ids):
    tokens, experts, end = (a.cpu() for a in actual)
    n = end.item()
    assert 0 < n <= tokens.numel() and n % 16 == 0
    live = tokens[:n].long()
    active = live < ids.numel()
    assert torch.equal(live[active].sort().values, torch.arange(ids.numel()))
    assert torch.equal(
        ids.flatten()[live[active]], experts[: n // 16].repeat_interleave(16)[active]
    )
    assert (live[~active] == ids.numel()).all()


def check(a, b):
    if isinstance(b, tuple):
        assert isinstance(a, tuple) and len(a) == len(b)
        for u, v in zip(a, b):
            check(u, v)
    elif b is None:
        assert a is None
    else:
        assert a.device.type == "mlu" and a.dtype == b.dtype and a.shape == b.shape
        if b.dtype == torch.float8_e4m3fn:
            raw = a.view(torch.uint8).cpu()
            gap = (raw.short() - b.view(torch.uint8).short()).abs()
            assert gap.max() <= 1 and gap.ne(0).float().mean() <= 0.001, (
                gap.max(),
                gap.ne(0).sum(),
            )
            return
        tol = {
            B: (0.016, 0.01),
            torch.float16: (0.002, 0.002),
            F: (0.0002, 0.00002),
        }.get(b.dtype, (0, 0))
        torch.testing.assert_close(a.cpu(), b, rtol=tol[0], atol=tol[1], equal_nan=True)


def run(name, m, dtype, bench, native_only=False):
    torch.manual_seed(220 + m)
    fn = getattr(g, name)
    assert fn.__cpp_impl__ is getattr(native, name)
    mod = importlib.import_module("flaggems_vllm.ops." + native._mlu_modules[name])
    ref = getattr(mod, name)
    host, expected, writes = sample(name, m, dtype)
    kw = host.pop() if isinstance(host[-1], dict) else {}
    args = [t.to("mlu") if torch.is_tensor(t) else t for t in host]
    backup = {i: args[i].clone() for i in writes}

    def reset():
        for i, t in backup.items():
            args[i].copy_(t)

    stream = torch.mlu.Stream()
    sync()
    for op in (fn,) if native_only else (fn, ref):
        count = native._mlu_native_calls(name)
        with torch.mlu.stream(stream):
            reset()
            result = op(*args, **kw)
        sync()
        assert native._mlu_native_calls(name) == count + int(op is fn), (
            "fallback",
            name,
            m,
        )
        if result is None and len(writes) > 1:
            result = tuple(args[i] for i in writes)
        if result is None and len(writes) == 1:
            result = args[writes[0]]
        if name == "fused_add_rms_norm":
            assert result[0] is args[0] and result[1] is args[1]
        if name == "moe_align_block_size":
            verify_alignment(result, expected)
        elif name in ("mhc_pre", "mhc_pre_broadcast"):
            for a, b in zip(result, expected, strict=True):
                torch.testing.assert_close(a.cpu(), b, atol=0.01, rtol=0.01)
        else:
            check(result, expected)
        for i, t in enumerate(host):
            if torch.is_tensor(t) and i not in writes:
                torch.testing.assert_close(
                    args[i].cpu(), t, rtol=0, atol=0, equal_nan=True
                )
    row = dict(
        op=name,
        m=m,
        dtype=str(next(t.dtype for t in host if torch.is_tensor(t))),
        native=True,
        baseline="shared" if name in SHARED_KERNELS else "original",
    )
    if bench:
        # Both paths use the same data and number of operator calls.
        # Use distinct inputs for in-place updates to prevent state drift.
        n = 32
        batch = [list(args) for _ in range(n)]
        for inp in batch:
            for i, t in backup.items():
                inp[i] = t.clone()
        for op in (fn, ref):
            for inp in batch[:6]:
                op(*inp, **kw)
        sync()
        count = native._mlu_native_calls(name)
        times = [[], []]
        for r in range(9):
            for j in (r % 2, 1 - r % 2):
                op = (ref, fn)[j]
                for inp in batch:
                    for i, t in backup.items():
                        inp[i].copy_(t)
                sync()
                start = time.perf_counter_ns()
                for inp in batch:
                    op(*inp, **kw)
                end = time.perf_counter_ns()
                sync()
                times[j].append(
                    [
                        (end - start) / n / 1000,
                        (time.perf_counter_ns() - start) / n / 1000,
                    ]
                )
        assert native._mlu_native_calls(name) == count + 9 * n
        py, cpp = [statistics.median(x[1] for x in entries) for entries in times]
        row.update(py=py, cpp=cpp, speedup=py / cpp, us=times)
    print("RESULT", json.dumps(row), flush=True)


def main():
    assert torch.mlu.device_count() == 1 and "590" in torch.mlu.get_device_name(0)
    assert g.vendor_name == "cambricon" and os.environ["FLAGGEMS_VLLM_USE_CPP"] == "1"
    print("MLU", torch.mlu.get_device_properties(0), native.__file__, g.__file__)
    print("BINDINGS", native._mlu_modules)
    names = sys.argv[1:] or list(native._mlu_modules)
    assert len(native._mlu_modules) == 39
    assert all(getattr(g, name).__cpp_impl__ is getattr(native, name) for name in names)
    bad = []
    with torch.no_grad():
        for name in names:
            try:
                for m in [1, 7, 65]:
                    print("START", name, m, time.strftime("%T"))
                    run(name, m, B, True)
            except Exception:
                traceback.print_exc()
                bad.append(name)
                print("FAIL", name)
    print("FAILED", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
