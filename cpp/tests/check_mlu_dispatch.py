# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Check the opt-in boundary and re-use of the installed FlagGems JIT on MLU."""

import argparse
import importlib
import sys
from importlib.metadata import distribution
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from smoke import check_jit

import flaggems_vllm as g


def main(mode):
    assert g.vendor_name == "cambricon" and torch.mlu.device_count() == 1
    mod = importlib.import_module("flaggems_vllm.ops.gate_sigmoid_mul")
    if mode != "enabled":
        assert "flaggems_vllm._cpp_ops" not in sys.modules
        assert g.gate_sigmoid_mul is mod.gate_sigmoid_mul
        print("PASS", mode, g.__file__)
        return

    from flaggems_vllm import _cpp_ops as ext
    from flaggems_vllm._cpp_dispatch import install_cpp_ops

    assert len(ext._mlu_modules) == 39
    assert Path(g.__file__).parent.samefile(Path(ext.__file__).parent)
    check_jit(Path(distribution("flag-gems-cpp-mlu").locate_file("flag_gems")))
    replacements = {name: object() for name in ext._mlu_modules}
    before = replacements.copy()
    install_cpp_ops(replacements, "cambricon")
    assert replacements == before
    for name in replacements:
        assert getattr(g, name).__cpp_impl__ is getattr(ext, name)
    x = torch.randn((4, 512), dtype=torch.bfloat16, device="mlu")
    gate = torch.randn_like(x)
    op = g.gate_sigmoid_mul
    count = lambda: ext._mlu_native_calls("gate_sigmoid_mul")
    start = count()
    y = op(gate=gate, attn_out=x)
    torch.testing.assert_close(y, mod.gate_sigmoid_mul(x, gate))
    assert count() == start + 1
    for a, b in ((x.t(), gate.t()), (x[:0], gate[:0]), (x, gate[:1])):
        torch.testing.assert_close(op(a, b), mod.gate_sigmoid_mul(a, b))
    assert count() == start + 1
    for args, kw in (
        ((x,), {}),
        ((x, gate, gate), {}),
        ((x, gate), {"gate": gate}),
        ((x, gate), {"wrong": True}),
        ((x, "invalid"), {}),
        ((x, gate[:, :5]), {}),
    ):

        def exception_type(fn):
            try:
                fn(*args, **kw)
            except Exception as exc:
                return type(exc)
            raise AssertionError("expected an invalid-input exception")

        assert exception_type(op) == exception_type(mod.gate_sigmoid_mul)
    assert count() == start + 1
    # Non-finite values, signed zero and an unaligned input view.
    a = torch.tensor(
        [1.0, -0.0, float("nan"), float("-inf"), float("inf")], device="mlu"
    )[1:]
    b = torch.zeros_like(a)
    out = op(a, b).cpu()
    torch.testing.assert_close(out, a.cpu() * 0.5, equal_nan=True)
    assert torch.signbit(out[0]) and count() == start + 2
    a = x.requires_grad_(True)
    op(a, gate)
    assert count() == start + 2
    torch.mlu.synchronize()
    print(
        "PASS", mode, len(replacements), "bindings, keywords, errors, fallback and JIT"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["missing", "disabled", "enabled"])
    main(parser.parse_args().mode)
