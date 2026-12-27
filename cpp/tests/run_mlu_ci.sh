#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# Called only by the selected Cambricon job. Do not install into its shared venv.
set -euo pipefail
umask 077
ulimit -c 0
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
df -h . "${RUNNER_TEMP:-/tmp}"
: "${MLU_VISIBLE_DEVICES:=${AVAILABLE_GPUS%%,*}}"
[[ "$MLU_VISIBLE_DEVICES" =~ ^[0-9]+$ ]] || { echo "Select one free MLU"; exit 1; }
export MLU_VISIBLE_DEVICES
work=$(mktemp -d "${RUNNER_TEMP:-/tmp}/fgv-mlu.XXXXXXXX")
trap 'python -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$work"' EXIT
export TRITON_CACHE_DIR="$work/cache" TORCH_EXTENSIONS_DIR="$work/ext"
export FLAGGEMS_VLLM_CPP_BACKEND=MLU TRITON_JIT_BACKEND=MLU
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export MAX_JOBS="${MAX_JOBS:-2}" OMP_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset FLAGGEMS_VLLM_USE_CPP USE_C_EXTENSION
# Build from the checked-out revision. A supplied wheel pair is useful for
# replaying an existing CI build locally, not used by the GitHub workflow.
if [[ $# -eq 0 ]]; then
    mkdir "$work/python" "$work/dist"
    cp -R src README.md LICENSE pyproject.toml "$work/python/"
    cp -R cpp "$work/"
    python -m pip wheel --no-build-isolation --no-deps --no-cache-dir -w "$work/dist" "$work/python"
    wheels=$work/dist
else
    wheels=$1
fi
mkdir "$work/deps"
if [[ -n "${FLAGGEMS_MLU_WHEEL_DIR:-}" ]]; then
    python -m pip install --no-compile --no-index --no-deps --target "$work/deps" \
        "$FLAGGEMS_MLU_WHEEL_DIR"/flag_gems-*.whl "$FLAGGEMS_MLU_WHEEL_DIR"/flag_gems_cpp_mlu-*.whl
fi
python -m pip install --no-compile --no-index --no-deps --target "$work/base" "$wheels"/flaggems_vllm-*.whl
extra_path=${PYTHONPATH:+:$PYTHONPATH}
export PYTHONPATH="$work/base:$work/deps:$repo$extra_path"
if [[ $# -eq 0 ]]; then
    python -m pip wheel --no-build-isolation --no-deps --no-cache-dir -w "$work/dist" "$work/cpp"
fi
python -m pip install --no-compile --no-index --no-deps --target "$work/site" \
    "$wheels"/flaggems_vllm-*.whl "$wheels"/flaggems_vllm_cpp_mlu-*.whl
root=$(python -c 'from importlib.metadata import distribution; print(distribution("flag-gems-cpp-mlu").locate_file("flag_gems").resolve())')
ln -s "$root" "$work/site/flag_gems"
FLAGGEMS_VLLM_USE_CPP=1 python cpp/tests/check_mlu_dispatch.py missing
export PYTHONPATH="$work/site:$work/deps:$repo$extra_path"
export FGV_TEST_SITE="$work/site"
for mode in 0 1; do
    export FLAGGEMS_VLLM_USE_CPP=$mode
    python - <<'PY'
import os
import runpy
import sys
from pathlib import Path

import pytest
import torch_mlu  # noqa: F401

import flaggems_vllm as g

assert Path(g.__file__).resolve().is_relative_to(Path(os.environ["FGV_TEST_SITE"]))
sys.path.insert(0, str(Path("cpp/tests").resolve()))
import check_mlu_dispatch

check_mlu_dispatch.main("enabled" if os.environ["FLAGGEMS_VLLM_USE_CPP"] == "1" else "disabled")
runpy.run_path("cpp/tests/check_mlu_regressions.py", run_name="__main__")
cases = [
    "-q", "-o", "pythonpath=", "-p", "no:cacheprovider", "--quick",
    "tests/test_rejection_sampler.py::test_rejection_sample_backend_dispatch",
    "tests/test_fused_recurrent_kda_fwd.py::test_baseline_perf_cases",
]
# The unmodified Python launchers lack the MLU routing and FP8 paths.
# Test those paths through the extension and keep disabled-mode coverage
# of the public API and the original callable identities.
if os.environ["FLAGGEMS_VLLM_USE_CPP"] == "1":
    cases.extend([
        "tests/test_per_token_group_quant_fp8.py::test_per_token_group_quant_fp8",
        "tests/test_grouped_topk.py::test_grouped_topk_deepseek_v3_2",
        "tests/test_grouped_topk.py::test_grouped_topk_single_group_strided_ties",
        "tests/test_grouped_topk.py::test_grouped_topk_generic_sigmoid_precision",
    ])
sys.exit(pytest.main(cases))
PY
done
if [[ "${2:-}" != "--contracts-only" ]]; then
    python cpp/tests/check_mlu_edges.py
    python cpp/tests/check_mlu_dtypes.py
    python cpp/tests/check_mlu.py
fi
