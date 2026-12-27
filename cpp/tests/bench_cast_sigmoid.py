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

"""Paired eager timings of the public Pybind11 binding and its Python baseline."""

import argparse
import importlib
import json
import os
import statistics
import time
from unittest.mock import patch


def measure(op, x, out_dtype, count, sync):
    sync()
    start = time.perf_counter_ns()
    for _ in range(count):
        op(x, out_dtype=out_dtype)
    submitted = time.perf_counter_ns()
    sync()
    end = time.perf_counter_ns()
    return [(point - start) / (count * 1000) for point in (submitted, end)]


def benchmark(backend, rounds):
    import torch
    from smoke import _DEVICES

    device, vendor = _DEVICES[backend]
    if device != "cuda":
        importlib.import_module("torch_" + device)
    os.environ["FLAGGEMS_VLLM_USE_CPP"] = "1"
    import flaggems_vllm as gems
    from flaggems_vllm import _cpp_ops

    api = getattr(torch, device)
    module = importlib.import_module("flaggems_vllm.ops.cast_sigmoid")
    native = gems.cast_sigmoid
    original = module.cast_sigmoid
    assert gems.vendor_name == vendor and native is _cpp_ops.cast_sigmoid
    assert original is not native
    torch.manual_seed(42)
    shapes = (
        (1, 256),
        (128, 256),
        (4096, 256),
        (17, 129),
        (4096, 4096),
        (1,),
        (1048576,),
    )
    for shape in shapes:
        x = torch.randn(shape, dtype=torch.bfloat16, device=device)
        ref = x.cpu().float().sigmoid()
        count = 100 if x.numel() < 1048576 else (40 if x.numel() == 1048576 else 10)
        # Preserve Python's original launch policy. Exclude all cold work.
        for label, fn in (("python", original), ("cpp", native)):
            print("WARM", backend, label, shape, flush=True)
            y = fn(x, out_dtype=torch.float32)
            torch.testing.assert_close(y.cpu(), ref, rtol=2e-5, atol=2e-6)
            measure(fn, x, torch.float32, 10, api.synchronize)
        # Confirm the same input succeeds with the Python launcher disabled.
        with patch.object(module, "_cast_sigmoid_kernel", None):
            y = native(x, out_dtype=torch.float32)
            torch.testing.assert_close(y.cpu(), ref, rtol=2e-5, atol=2e-6)
        samples = {"python": [], "cpp": []}
        for i in range(rounds):
            order = (("python", original), ("cpp", native))
            for label, fn in (reversed(order) if i % 2 else order):
                samples[label].append(
                    measure(fn, x, torch.float32, count, api.synchronize)
                )
        medians = {
            name: [statistics.median(col) for col in zip(*values)]
            for name, values in samples.items()
        }
        print(
            "BENCH",
            json.dumps(
                dict(
                    backend=backend,
                    shape=shape,
                    count=count,
                    rounds=rounds,
                    median_us=medians,
                    samples_us=samples,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend")
    parser.add_argument("--rounds", type=int, default=11)
    args = parser.parse_args()
    benchmark(args.backend, args.rounds)
