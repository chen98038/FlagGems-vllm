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

"""Opt-in native bindings installed once after vendor dispatch."""

import json
import warnings
from importlib import import_module
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import torch

_BACKENDS = {
    "nvidia": "CUDA",
    "iluvatar": "IX",
    "mthreads": "MUSA",
    "cambricon": "MLU",
    "ascend": "NPU",
}


def _load_extension(backend):
    spec = find_spec("flaggems_vllm._cpp_ops")
    if not spec or not spec.origin:
        raise ImportError("flaggems_vllm._cpp_ops is not installed")
    manifest = Path(spec.origin).with_name("_cpp_build.json")
    info = json.loads(manifest.read_text(encoding="utf-8"))
    native = f"flag-gems-cpp-{backend.lower()}"
    expected = {
        "backend": backend,
        "torch": version("torch"),
        "native": f"{native}=={version(native)}",
        "flaggems_vllm": version("flaggems-vllm"),
        "cxx11_abi": int(torch._C._GLIBCXX_USE_CXX11_ABI),
    }
    if not isinstance(info, dict) or any(info.get(k) != v for k, v in expected.items()):
        raise ImportError(f"incompatible native build: {info!r}, expected {expected!r}")
    ext = import_module("flaggems_vllm._cpp_ops")
    if ext.backend != backend or ext.cxx11_abi != expected["cxx11_abi"]:
        raise ImportError("native backend or Torch ABI mismatch")
    return ext


def install_cpp_ops(namespace, vendor):
    backend = _BACKENDS.get(vendor)
    if not backend:
        return
    from flaggems_vllm.ops.cast_sigmoid import cast_sigmoid

    # A vendor override must keep its own launch policy.
    if namespace.get("cast_sigmoid") is not cast_sigmoid:
        return
    try:
        namespace["cast_sigmoid"] = _load_extension(backend).cast_sigmoid
    except (ImportError, OSError, ValueError, AttributeError, RuntimeError) as exc:
        warnings.warn(
            f"FlagGems-vllm C++ disabled for {vendor}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
