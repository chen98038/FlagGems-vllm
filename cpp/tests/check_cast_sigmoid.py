# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Integration test for an installed Python wheel and optional native wheel."""

import argparse
import importlib
import os
import sys
from unittest.mock import patch


def check(backend, mode):
    import torch
    from smoke import _DEVICES

    device, vendor = _DEVICES[backend]
    if device != "cuda":
        importlib.import_module("torch_" + device)
    api = getattr(torch, device)
    os.environ["FLAGGEMS_VLLM_USE_CPP"] = "0" if mode == "off" else "1"
    import flaggems_vllm as gems

    assert gems.vendor_name == vendor
    module = importlib.import_module("flaggems_vllm.ops.cast_sigmoid")
    op = gems.cast_sigmoid
    if mode != "on":
        assert "flaggems_vllm._cpp_ops" not in sys.modules
        assert op is module.cast_sigmoid
        print("PASS", backend, mode, op.__module__, flush=True)
        return

    from flaggems_vllm import _cpp_ops

    assert op is _cpp_ops.cast_sigmoid and op is not module.cast_sigmoid
    torch.manual_seed(42)
    dtypes = (torch.float16, torch.bfloat16, torch.float32)
    shapes = (
        (),
        (1,),
        (7,),
        (33, 5),
        (1, 256),
        (17, 129),
        (128, 256),
        (1023,),
        (4096, 256),
        (1048576,),
        (4096, 4096),
        (257, 1024),
        (2, 4, 8, 64, 32),
        (1, 1, 1, 1, 1, 1, 3, 5),
        (0, 7),
    )
    count = 0

    def compare(host, **kwargs):
        nonlocal count
        x = host.to(device)
        result = op(x=x, **kwargs)
        assert result.shape == x.shape and result.device == x.device
        assert result.is_contiguous()
        if x.numel():
            assert result.data_ptr() != x.data_ptr()
        ref = host.float().sigmoid().to(kwargs.get("out_dtype") or host.dtype)
        torch.testing.assert_close(result.cpu(), ref, equal_nan=True)
        torch.testing.assert_close(x.cpu(), host, equal_nan=True, rtol=0, atol=0)
        count += 1

    # Fail if a supported call silently enters the Python launcher or tuner.
    with patch.object(module, "_cast_sigmoid_kernel", None):
        for dtype in dtypes:
            for shape in shapes:
                compare(torch.randn(shape, dtype=dtype))
            compare(torch.randn(4, 129, dtype=dtype).t(), compute_dtype=None)
            compare(torch.randn(65, dtype=dtype)[1:], out_dtype=None)
            compare(
                torch.tensor(
                    [-float("inf"), -88.0, -0.0, 0.0, 88.0, float("inf"), float("nan")],
                    dtype=dtype,
                )
            )
            for out in dtypes:
                compare(torch.randn(37, 129, dtype=dtype), out_dtype=out)
            if dtype != torch.float32:
                for shape in ((1, 256), (128, 256), (4096, 256)):
                    compare(torch.randn(shape, dtype=dtype), out_dtype=torch.float32)
            print("CHECK_DTYPE", backend, dtype, count, flush=True)
        stream = api.Stream()
        with api.stream(stream):
            compare(torch.randn(17, 129, dtype=torch.bfloat16), out_dtype=torch.float32)
        stream.synchronize()

    x = torch.ones(8, device=device)
    for args in (
        ("invalid",),
        (torch.ones(1),),
        (torch.empty(1, device="meta"),),
        (torch.empty([1] * 9, device=device),),
        (x.int(),),
        (x, torch.int32),
        (x, None, torch.float16),
        (x, None, torch.bfloat16),
    ):
        try:
            module.cast_sigmoid(*args)
        except (TypeError, NotImplementedError) as exc:
            expected = (type(exc), str(exc))
        else:
            raise AssertionError("Python unexpectedly accepted invalid arguments")
        try:
            op(*args)
        except (TypeError, NotImplementedError) as exc:
            assert (type(exc), str(exc)) == expected
        else:
            raise AssertionError("C++ unexpectedly accepted invalid arguments")

    class FallbackProbe:
        def __getitem__(self, grid):
            raise RuntimeError("Python launcher reached")

    with patch.object(module, "_cast_sigmoid_kernel", FallbackProbe()):
        try:
            op(x.requires_grad_(True))
        except RuntimeError as exc:
            assert str(exc) == "Python launcher reached"
        else:
            raise AssertionError("expected gradient fallback")
    print(
        "PASS",
        backend,
        mode,
        count,
        "native cases, 8 errors, grad fallback",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend")
    parser.add_argument("mode", choices=("on", "off", "missing"))
    args = parser.parse_args()
    check(args.backend, args.mode)
