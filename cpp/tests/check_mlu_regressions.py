# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Independent checks for MLU dispatch, numerical boundaries and input validation."""

import importlib
import inspect
import os
import pickle
import sys
from multiprocessing.reduction import ForkingPickler

import torch
import torch_mlu  # noqa: F401

import flaggems_vllm as g


def count(name):
    return g._cpp_ops._mlu_native_calls(name) if ENABLED else 0


def check_api():
    from flaggems_vllm._cpp_dispatch import _MLU_OPS

    for name in sorted(_MLU_OPS):
        entry = getattr(g, name)
        original = getattr(importlib.import_module(entry.__module__), name)
        assert inspect.signature(entry) == inspect.signature(original)
        assert entry.__globals__ is original.__globals__
        assert entry.__doc__ == original.__doc__
        assert getattr(g.ops, name) is entry
        if ENABLED:
            assert entry.__wrapped__ is original
            assert pickle.loads(pickle.dumps(entry)) is entry
            assert pickle.loads(ForkingPickler.dumps(entry)) is entry
            assert entry.__cpp_impl__ is getattr(g._cpp_ops, name)
        else:
            assert entry is original
    assert g.ops.FLA.fused_recurrent_kda_fwd is g.fused_recurrent_kda_fwd
    print("PASS_API", len(_MLU_OPS))
    if ENABLED:
        print("PASS_PICKLE", len(_MLU_OPS))


def check_gumbel():
    x = torch.arange(32, dtype=torch.float32, device="mlu")[None, :]
    idx = torch.zeros(1, dtype=torch.int32, device="mlu")
    temp = torch.zeros(1, device="mlu")
    a = torch.arange(2, dtype=torch.long, device="mlu")
    for seed, pos in (
        (a[::2], a[:1]),
        (a[:1], a[::2]),
        (a[::2], a[::2]),
        (a[1:], a[1:]),
    ):
        assert seed.is_contiguous() and pos.is_contiguous()
        initial = count("gumbel_sample")
        y = g.gumbel_sample(x, idx, temp, seed, pos, True, False)
        assert y.cpu().tolist() == [31]
        hit = seed.stride(0) == pos.stride(0) == 1 and ENABLED
        assert count("gumbel_sample") == initial + int(hit)
        print("PASS_SEED", seed.stride(), pos.stride(), hit)


def check_parameters():
    name = "gemma_rms_norm"
    x = torch.ones((4, 512), dtype=torch.bfloat16, device="mlu")
    w = torch.ones(512, dtype=x.dtype, device=x.device)

    class OtherParameter(torch.nn.Parameter):
        pass

    for weight, fast in (
        (w, True),
        (torch.nn.Parameter(w, False), True),
        (torch.nn.Parameter(w, True), False),
        (OtherParameter(w, False), False),
    ):
        initial = count(name)
        result = g.gemma_rms_norm(x, weight, 1e-6)
        assert count(name) == initial + int(fast and ENABLED)
        torch.testing.assert_close(result.cpu(), torch.full_like(x.cpu(), 2))
        assert weight.cpu().eq(1).all()
        print(
            "PASS_WEIGHT",
            type(weight).__name__,
            weight.requires_grad,
            count(name) - initial,
        )
    # A parameter as a destination must never be treated as a read-only weight.
    dst = torch.nn.Parameter(torch.zeros_like(x), False)
    initial = count("moe_sum")
    g.moe_sum(x[:, None, :], dst)
    assert count("moe_sum") == initial
    torch.testing.assert_close(dst.cpu(), x.cpu())
    print("PASS_MUTABLE_FALLBACK")


def check_groups():
    name = "per_token_group_quant_fp8"
    for m in (511, 512, 513, 1025):
        # Binary scales and exactly representable payloads also check the last
        # partial grid-stride iteration, without a float8 rounding allowance.
        n = m * 32
        scales = torch.exp2((torch.arange(n) % 7).float() - 3)
        raw = (torch.arange(128).float() % 13) - 6
        raw[0] = 448
        host = (scales[:, None] * raw).reshape(m, 4096).bfloat16()
        x = host.to("mlu")
        initial = count(name)
        q, s = g.per_token_group_quant_fp8(
            x, 128, dtype=torch.float8_e4m3fn, scale_ue8m0=m % 2 == 0
        )
        assert count(name) == initial + int(ENABLED)
        assert q.dtype == torch.float8_e4m3fn and q.shape == host.shape
        assert s.shape == (m, 32) and s.dtype == torch.float32
        torch.testing.assert_close(s.cpu().flatten(), scales, rtol=0, atol=0)
        expected = raw.to(q.dtype).view(torch.uint8).expand(n, 128)
        assert torch.equal(q.view(torch.uint8).cpu().reshape(n, 128), expected)
        print("PASS_GRID", m, n, count(name) - initial)
    # On MLU590 the original default storage is FP32. Verify scale even for
    # subnormal outputs, where an ordinary absolute tolerance hides zeros.
    for ue8 in (False, True):
        host = (
            torch.tensor([0.5, 1.0, 8.0])[:, None]
            * torch.linspace(-1.0, 1.0, 512)[None, :]
        )
        host = host.bfloat16()
        peak = host.float().abs().amax(-1, keepdim=True)
        scale = peak / torch.finfo(torch.float32).max
        if ue8:
            scale = scale.clamp_min(1e-10).log2().ceil().exp2()
        expected = (host.float() / scale).clamp(
            -torch.finfo(torch.float32).max, torch.finfo(torch.float32).max
        )
        initial = count(name)
        q, s = g.per_token_group_quant_fp8(host.to("mlu"), 512, scale_ue8m0=ue8)
        assert count(name) == initial + int(ENABLED)
        assert q.dtype == torch.float32
        torch.testing.assert_close(s.cpu(), scale, rtol=2e-6, atol=1.5e-45)
        torch.testing.assert_close(q.cpu(), expected, rtol=3e-6, atol=0)
        print("PASS_DEFAULT", ue8, q.dtype, s.cpu().flatten().tolist())


def check_small_scales():
    name = "per_token_group_quant_fp8"
    limit = torch.finfo(torch.float32).max
    for dtype in (torch.float32, torch.bfloat16):
        peaks = torch.tensor([3e-7, 1e-8, 1e-6, 0.5], dtype=dtype)
        host = peaks[:, None] * torch.tensor([[1.0, -0.5, -1.0, 0.5] * 32], dtype=dtype)
        for ue8 in (False, True):
            scale = host.abs().amax(-1, keepdim=True).float() * (1.0 / limit)
            if ue8:
                scale = scale.clamp_min(1e-10).log2().ceil().exp2()
            expected = (host.float() / scale).clamp(-limit, limit)
            before = count(name)
            q, s = g.per_token_group_quant_fp8(host.to("mlu"), 128, scale_ue8m0=ue8)
            assert count(name) == before + int(ENABLED)
            torch.testing.assert_close(s.cpu(), scale, rtol=0, atol=0)
            torch.testing.assert_close(q.cpu(), expected, rtol=3e-6, atol=0)
            torch.testing.assert_close(
                q.cpu()[0] * s.cpu()[0], host.float()[0], rtol=3e-6, atol=0
            )
            print("PASS_SMALL", dtype, ue8, s.cpu()[0].item(), q.cpu()[0, 0].item())
    z = torch.zeros((1, 128), dtype=torch.float32, device="mlu")
    q, s = g.per_token_group_quant_fp8(z, 128)
    assert not q.cpu().any() and not s.cpu().any()


def check_large_fp8():
    # Alternate powers of two so missing, duplicated and misaddressed rows
    # differ even when their FP8 payloads would otherwise be identical.
    for m in (16380, 16381, 32769):
        scales = torch.exp2((torch.arange(m) % 7).float() - 4)
        x = (scales * 448).bfloat16()[:, None, None].expand(-1, 1, 512).contiguous()
        pos = torch.zeros(m, device="mlu", dtype=torch.long)
        table = torch.zeros((1, 64), dtype=torch.float32)
        table[:, :32] = 1.0
        name = "fused_inv_rope_fp8_quant"
        before = count(name)
        q, s = g.fused_inv_rope_fp8_quant(
            x.to("mlu"), pos, table.to("mlu"), 1, 1, dtype=torch.float8_e4m3fn
        )
        assert count(name) == before + int(ENABLED)
        assert q.shape == (m, 1, 512) and q.dtype == torch.float8_e4m3fn
        assert (q.view(torch.uint8).cpu() == 126).all()
        assert s.stride(2) == (m + 3) // 4 * 4
        torch.testing.assert_close(
            s.cpu(), scales[:, None, None].expand(-1, 1, 4), rtol=0, atol=0
        )
        print("PASS_INV", m, count(name) - before)

    for m in (16383, 16384, 32769):
        scales = torch.exp2((torch.arange(m) % 7).float() - 4)
        keys = (scales * 256).bfloat16()[:, None].expand(-1, 128).contiguous()
        blocks = (m + 15) // 16
        slots = torch.arange(m - 1, -1, -1, dtype=torch.long)
        slots[0] = -1
        cache = torch.zeros((blocks, 16, 132), device="mlu", dtype=torch.uint8)
        name = "indexer_k_quant_and_cache"
        before = count(name)
        g.indexer_k_quant_and_cache(
            keys.to("mlu"), cache, slots.to("mlu"), 128, "ue8m0"
        )
        assert count(name) == before + int(ENABLED)
        flat = cache.cpu().view(blocks, 2112)
        payload = flat[:, :2048].reshape(-1, 128)
        assert (payload[: m - 1] == 120).all() and not payload[m - 1 :].any()
        s = flat[:, 2048:].view(torch.float32).reshape(-1)
        torch.testing.assert_close(s[: m - 1], scales.flip(0)[:-1], rtol=0, atol=0)
        assert not s[m - 1 :].any()
        print("PASS_CACHE", m, count(name) - before)


def check_routing():
    # Every row has a known winner and stable ties. Vary the winning group.
    m = 16384
    first = torch.arange(m) % 8 * 32
    x = torch.zeros((m, 256), dtype=torch.bfloat16)
    x[torch.arange(m)[:, None], first[:, None] + torch.arange(8)] = 1
    name = "grouped_topk"
    before = count(name)
    w, ids = g.grouped_topk(
        x.to("mlu"), 8, 4, 8, True, 1.0, torch.zeros(256, device="mlu"), 0
    )
    assert count(name) == before + int(ENABLED)
    torch.testing.assert_close(
        ids.cpu(), (first[:, None] + torch.arange(8)).int(), rtol=0, atol=0
    )
    assert (w.cpu() == 0.125).all()
    print("PASS_ROUTE_LARGE", m, count(name) - before)
    for experts, k, groups, keep in [(129, 8, 1, 1), (1024, 16, 8, 4)]:
        x = torch.ones((5, experts + 11), device="mlu", dtype=torch.bfloat16)[
            :, :experts
        ]
        bias = torch.zeros(experts, device="mlu", dtype=x.dtype)
        before = count(name)
        w, ids = g.grouped_topk(x, groups, keep, k, True, 1.0, bias, 1)
        assert count(name) == before + int(ENABLED)
        torch.testing.assert_close(
            ids.cpu(), torch.arange(k).int().expand(5, -1), rtol=0, atol=0
        )
        torch.testing.assert_close(w.cpu(), torch.full((5, k), 1.0 / k))
        print("PASS_ROUTE_GAP", experts, count(name) - before)


def check_routing_bias():
    from tests.test_grouped_topk import _torch_padding_routing_reference

    for rows in (7, 16384):
        torch.manual_seed(42)
        scores = torch.randn((rows, 256), device="mlu", dtype=torch.bfloat16)
        bias = torch.randn(256, device="mlu")
        frozen = torch.nn.Parameter(bias, requires_grad=False)
        for scoring in (0, 1):
            weights, ids = _torch_padding_routing_reference(
                scores.cpu(), 8, 4, 8, True, 1.0, bias.cpu(), scoring
            )
            for b, scale in (
                (bias, 1.0),
                (frozen, 1.0),
                (bias[None, :], 1.0),
                (bias, 1),
                (bias[:, None], 2),
            ):
                before = count("grouped_topk")
                w, i = g.grouped_topk(scores, 8, 4, 8, True, scale, b, scoring)
                assert count("grouped_topk") == before + 1
                torch.testing.assert_close(i.cpu(), ids, rtol=0, atol=0)
                torch.testing.assert_close(
                    w.cpu(), weights * scale, rtol=2e-4, atol=2e-5
                )
            print("PASS_ROUTING_BIAS", rows, scoring)


def check_gumbel_grid():
    from tests.test_gumbel_sample import (
        _cpu_winners,
        _deterministic_inputs,
        _fp32_gumbel,
        cpu_uniform32,
    )

    def sample(expected, *args):
        before = count("gumbel_sample")
        got = g.gumbel_sample(*args, True, False)
        assert count("gumbel_sample") == before + 1
        torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)
        print("PASS_GUMBEL_GRID", tuple(args[0].shape))

    x, idx, temp, seeds, pos = _deterministic_inputs(7)
    winners, margins = _cpu_winners(x, idx, temp, seeds, pos)
    assert margins.min() > 0.01
    expected = torch.from_numpy(winners)
    for rows, vocab in (
        (37, 131072),
        (37, 131073),
        (37, 151936),
        (37, 262145),
        (16383, 7),
        (16384, 7),
        (16384, 1025),
        (32769, 7),
    ):
        repeats = (rows + len(x) - 1) // len(x)
        pad = -1000.0 if vocab == 151936 else -float("inf")
        logits = torch.full((rows, vocab), pad, device="mlu")
        logits[:, :7] = x.repeat(repeats, 1)[:rows]
        sample(
            expected.repeat(repeats)[:rows],
            logits,
            idx.repeat(repeats)[:rows],
            temp,
            seeds,
            pos.repeat(repeats)[:rows],
        )

    # The last two tiles share a partial reduction. Exercise a tail winner,
    # ties inside and across partials, and noise keyed by global token ID.
    last = 262144
    tokens = [0, 1024, 131072, last - 1024, last]
    logits = torch.full((11, last + 1), -float("inf"))
    logits[0, last] = 3
    logits[1, [last - 1, last]] = 3
    logits[2, [1024, last]] = 3
    logits[3:, tokens] = 0
    expected = [last, last - 1, 1024]
    for p in range(3, len(logits)):
        expected.append(
            max(tokens, key=lambda i: _fp32_gumbel(cpu_uniform32(11, p, i)))
        )
    sample(
        torch.tensor(expected),
        logits.to("mlu"),
        torch.tensor([0] * 3 + [1] * 8, dtype=torch.int32, device="mlu"),
        torch.tensor([0.0, 1.0], device="mlu"),
        torch.tensor([7, 11], device="mlu"),
        torch.arange(len(logits), device="mlu"),
    )


def check_singleton_strides():
    from tests.test_rejection_sampler import _fixture

    def invalid(name, *args):
        entry = getattr(g, name)
        before = count(name)
        errors = []
        for fn in (entry.__wrapped__, entry):
            try:
                fn(*args)
            except (ValueError, AssertionError, NotImplementedError) as exc:
                errors.append((type(exc), str(exc)))
            else:
                raise AssertionError(f"{name} accepted a non-unit singleton stride")
        assert errors[0] == errors[1], (name, errors)
        assert count(name) == before
        print("PASS_SINGLETON_STRIDE", name)

    x = torch.ones((2, 1), device="mlu")
    odd = x.as_strided((2, 1), (1, 2))
    assert odd.is_contiguous() and odd.stride(1) == 2
    invalid("hc_combine", odd, x, None, 1)
    invalid("hc_combine", x, odd, None, 1)
    invalid("hc_combine", x, x, odd, 1)
    invalid("fused_q_kv_rmsnorm", odd, x, x[0], x[0], 1e-5)
    invalid("fused_q_kv_rmsnorm", x, odd, x[0], x[0], 1e-5)
    lengths = torch.ones(2, device="mlu", dtype=torch.int32)
    pools = torch.zeros((2, 1), device="mlu", dtype=torch.int32)
    invalid(
        "expand_pools_and_append_tail", pools.as_strided((2, 1), (1, 2)), lengths, 4
    )
    invalid("expand_pools_and_append_tail", pools[:1], lengths[::2], 4)
    pos = torch.zeros(2, dtype=torch.long, device="mlu")
    invalid("gumbel_sample", odd, pos.int(), x[0], pos[:1], pos, True, False)
    data, _ = _fixture(device=torch.device("mlu"), accepted=(0,), vocab=17)
    args = list(data.values())
    invalid("rejection_sample", odd[:1], *args[1:])
    for i in (2, 4, 5, 6, 7, 8, 9):
        view = args[i].repeat(2)[::2]
        assert view.is_contiguous() and view.stride(0) == 2
        invalid("rejection_sample", *args[:i], view, *args[i + 1 :])


if __name__ == "__main__":
    ENABLED = os.environ.get("FLAGGEMS_VLLM_USE_CPP") == "1"
    assert g.vendor_name == "cambricon" and torch.mlu.device_count() == 1
    print("DEVICE", torch.mlu.get_device_properties(0), g.__file__, ENABLED)
    with torch.no_grad():
        check_api()
        if ENABLED:
            check_groups()
            check_small_scales()
            check_large_fp8()
            check_routing()
            check_routing_bias()
            check_gumbel_grid()
            check_singleton_strides()
        else:
            # The stock Python launchers retain their device support limits.
            # Importing the package must not load any of the private kernels.
            assert not any(
                key.startswith("flaggems_vllm._cpp_mlu") for key in sys.modules
            )
            assert "flaggems_vllm._cpp_ops" not in sys.modules
            print("PASS_ORIGINAL_DISPATCH")
        check_gumbel()
        check_parameters()
    torch.mlu.synchronize()
    print("REGRESSIONS_PASS", ENABLED)
