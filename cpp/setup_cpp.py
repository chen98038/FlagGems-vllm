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

"""Build the MLU extension against the installed FlagGems MLU wheel."""

import os
import re
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path

# Increment together with _cpp_dispatch._MLU_ABI on incompatible changes.
MLU_ABI = 4


def native_version(python_version):
    sep = "." if "+" in python_version else "+"
    return f"{python_version}{sep}mluabi{MLU_ABI}"


_VERSION_RE = re.compile(r"^\s*(\d+)\.(\d+)")


def triton_ge_3p5(raw_version):
    """Return True when Triton's major.minor version is at least 3.5."""
    match = _VERSION_RE.match(raw_version or "")
    if not match:
        raise RuntimeError(f"Cannot parse Triton version: {raw_version!r}")
    return (int(match.group(1)), int(match.group(2))) >= (3, 5)


def check_mlu_backend():
    # Preserve the explicit opt-in used by existing MLU build scripts.
    if os.environ.get("FLAGGEMS_VLLM_CPP_BACKEND", "").upper() != "MLU":
        raise RuntimeError(
            "Set FLAGGEMS_VLLM_CPP_BACKEND=MLU to build the MLU extension"
        )


def native_package():
    name = "flag-gems-cpp-mlu"
    dist = metadata.distribution(name)
    root = Path(dist.locate_file("flag_gems")).resolve()
    required = [
        "include/flag_gems/backend_utils.h",
        "include/triton_jit/triton_jit_function.h",
        "include/triton_jit/backends/mlu_backend.h",
        "include/fmt/core.h",
        "include/fmt/format-inl.h",
        "lib/libtriton_jit.so",
        "share/triton_jit/scripts/standalone_compile.py",
    ]
    missing = [item for item in required if not (root / item).is_file()]
    if missing:
        raise RuntimeError(f"{name} at {root} is missing {', '.join(missing)}")
    return root, f"{name}=={dist.version}"


def resolve_build_paths(root):
    home = os.environ.get("NEUWARE_HOME")
    if not home:
        raise RuntimeError("Set NEUWARE_HOME to the Neuware SDK directory")
    sdk = Path(home).resolve()
    sdk_lib = sdk / "lib64"
    if not sdk_lib.is_dir() and (sdk / "lib").is_dir():
        sdk_lib = sdk / "lib"

    spec = find_spec("torch_mlu")
    if spec is None or not spec.origin:
        raise RuntimeError("Install torch_mlu for the selected Torch build")
    csrc = Path(spec.origin).resolve().parent / "csrc"
    includes = [root / "include", sdk / "include", csrc / "include"]
    nested = csrc / "include/torch_mlu"
    if nested.is_dir():
        includes.append(nested)
    libraries = [root / "lib", sdk_lib, csrc / "lib"]
    for path in includes + libraries:
        if not path.is_dir():
            raise RuntimeError(f"Missing MLU development directory: {path}")
    return sdk, includes, libraries, "$ORIGIN/../flag_gems/lib"


def build_extension(root):
    import torch
    import triton
    from torch.utils.cpp_extension import CppExtension

    sdk, includes, libraries, rpath = resolve_build_paths(root)
    libs = ["torch_mlu", "cnrt", "cndrv"]
    macros = [
        ("FLAGGEMS_USE_MLU", "1"),
        ("BACKEND_MLU", "1"),
        ("FGV_MLU_ABI", str(MLU_ABI)),
        ("FMT_HEADER_ONLY", "1"),
    ]
    if triton_ge_3p5(triton.__version__):
        macros.append(("TRITON_GE_3P5", "1"))
    print(
        f"FlagGems-vllm backend=MLU native={root} sdk={sdk} "
        f"torch={torch.__version__} ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)} "
        f"triton={triton.__version__} headers={includes[1]} libs={libs}"
    )
    sources = ["csrc/bindings.cpp", "lib/cast_sigmoid.cpp"]
    sources.extend(sorted(str(p) for p in Path("lib/mlu").glob("*.cpp")))
    return CppExtension(
        "flaggems_vllm._cpp_ops",
        sources=sources,
        include_dirs=list(map(str, includes)),
        library_dirs=list(map(str, libraries)),
        libraries=["triton_jit", *libs],
        define_macros=macros,
        extra_compile_args=["-std=c++20", "-O2", "-g0"],
        extra_link_args=[f"-Wl,-rpath,{rpath}"],
    )
