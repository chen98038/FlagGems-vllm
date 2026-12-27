# Optional MLU C++ wrappers for FlagGems-vllm

The `flaggems-vllm-cpp-mlu` Linux wheel provides 40 opt-in bindings for
Cambricon MLU eager inference. It includes `cast_sigmoid` and the
[39 operators listed in MLU.md](MLU.md). Installing the Python package alone
keeps the original Python dispatch. The legacy `USE_C_EXTENSION` switch is
independent.

## Build

Use a matching installation of Torch, torch_mlu, Cambricon Triton, Neuware,
setuptools, wheel and a C++20 compiler. Install compatible `flag-gems` and
`flag-gems-cpp-mlu` wheels first. The latter supplies the backend, JIT and fmt
headers, compiler scripts and `libtriton_jit.so`. The build checks for these
files and requires an explicit MLU target.

Run from the repository root in a clean environment. Set `NEUWARE_HOME` to
the local SDK directory.

```bash
export NEUWARE_HOME=/usr/local/neuware
export FLAGGEMS_VLLM_CPP_BACKEND=MLU TRITON_JIT_BACKEND=MLU
python -m pip install --no-build-isolation --no-deps .
python -m pip wheel --no-build-isolation --no-deps -w dist ./cpp
python -m pip install --no-deps dist/flaggems_vllm_cpp_mlu-*.whl
```

Install the Python and native wheels from the same revision in the same
site-packages directory. An editable installation or `PYTHONPATH=src` can
shadow the extension. The native wheel pins the Python package and the
FlagGems MLU native dependency. Rebuild after changing Torch or the JIT.
The shared library searches `$ORIGIN/../flag_gems/lib` for the JIT. A
conflicting library on `LD_LIBRARY_PATH` can take precedence.

## Enable

Set the switch before importing the package in each worker. The dispatcher
only activates on Cambricon. Restart workers with the switch unset or set to
0 to use the Python path. If the wheel is missing or incompatible, a warning
identifies the problem and Python dispatch stays active.

```bash
export FLAGGEMS_VLLM_USE_CPP=1
python - <<'PY'
import torch, torch_mlu
import flaggems_vllm as gems
from flaggems_vllm import _cpp_ops

assert gems.cast_sigmoid is _cpp_ops.cast_sigmoid
x = torch.randn((128, 256), device="mlu", dtype=torch.bfloat16)
y = gems.cast_sigmoid(x, out_dtype=torch.float32)
PY
```

The `cast_sigmoid` binding replaces only the top-level entry. It supports
strided FP16, BF16 and FP32 inputs of rank 0 through 8. It launches the
existing Triton kernel with 8192 elements per tile, one warp and one stage,
splitting launches at 65535 programs. Computation uses FP32, and output
defaults to the input dtype. Unsupported arguments, gradients, tensor
subclasses and detected tracing or capture use Python before launch. A
native launch failure propagates without retrying.

## Verify

Select one idle MLU and set a private `TRITON_CACHE_DIR`. The smoke test
checks both native library load orders in fresh processes, the loaded JIT,
the active stream and restoration of the previous stream. The cast check
blocks the original Python launcher for supported cases. The benchmark
reports submission and batch-synchronized latency in microseconds per call.

```bash
python cpp/tests/smoke.py MLU
python cpp/tests/check_cast_sigmoid.py MLU off
python cpp/tests/check_cast_sigmoid.py MLU on
python cpp/tests/bench_cast_sigmoid.py MLU
bash cpp/tests/run_mlu_ci.sh
```

For the device-independent build and dispatch tests run
`python -m unittest discover -s tests -v` from the `cpp` directory.
See [MLU.md](MLU.md) for the remaining operators, numerical checks,
benchmark baselines and limitations of the original Python paths.
