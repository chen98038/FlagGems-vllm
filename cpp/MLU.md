# MLU eager bindings

The MLU wheel provides 39 public operators in addition to `cast_sigmoid`.
The top-level API and matching package re-exports share a signature-preserving
adapter. Direct leaf-module imports and the adapter's `__wrapped__` attribute
provide the original Python launcher. Unsupported signatures follow the original
implementation, including any errors it raises. Native launch errors propagate
to the caller. The code never repeats an operation after it starts writing.

Use a clean Python environment with matching FlagGems and FlagGems C++ MLU
wheels, torch_mlu, Cambricon Triton, Neuware, a C++20 compiler and the build
dependencies from [README.md](README.md). Install both wheels from the same
source revision. Build from the repository root.

```bash
export NEUWARE_HOME=/usr/local/neuware
export FLAGGEMS_VLLM_CPP_BACKEND=MLU TRITON_JIT_BACKEND=MLU
python -m pip install --no-build-isolation --no-deps .
python -m pip install --no-build-isolation --no-deps ./cpp
export FLAGGEMS_VLLM_USE_CPP=1
python - <<'PY'
import torch, torch_mlu
import flaggems_vllm as g
from flaggems_vllm import _cpp_ops as native
assert g.moe_sum.__cpp_impl__ is native.moe_sum
x = torch.randn(7, 4, 2048, device="mlu", dtype=torch.bfloat16)
y = torch.empty(7, 2048, device="mlu", dtype=x.dtype)
before = native._mlu_native_calls("moe_sum")
g.moe_sum(x, y)
torch.mlu.synchronize()
assert native._mlu_native_calls("moe_sum") == before + 1
PY
```

The counter is per thread and increments once per successful native operator
call, even for multi-kernel operations. The switch defaults to off. Restart
workers after changing it. For a previous installation of the same version,
reinstall both matching wheels before starting workers. The MLU native
wheel has the local version suffix `mluabi4`. Its manifest, its compiled
protocol version, and the complete set of operator names are checked on
load. A mismatched wheel triggers a warning and keeps Python dispatch.
ABI 4 adds a row offset to the private Gumbel sampling entry point. The adapter keeps
the Python launcher's module and signature. A separate qualified name in
that module lets pickle and multiprocessing resolve the native adapter
without replacing the launcher. Workers receiving these functions must
load the same wheel pair and enable C++ before unpickling.

## Isolation and import requirements

The bindings use the original operator sources as read-only inputs. The existing
kernel files remain unchanged. The public Python launchers and direct module
imports keep their original device limitations. In particular, turning off
the extension restores the original routing and FP8 behavior, including
unsupported conversions on the MLU590. The private Triton modules are only
used by native paths and their explicit tests.

Two package initializers handle MLU import requirements. The Cambricon
descriptor resolves the existing FlagGems core count on demand. Some
Cambricon Triton builds reject the prefill module's `noinline=True` helper
during import. In that case, `compute_topk_scores`, `top_k_per_row_decode`
and `top_k_per_row_prefill` report `NotImplementedError` when called. These
three APIs are outside the 39 bindings. A compatible compiler or the
separate backend import fix restores their regular exports.

## Supported cases

The table describes the primary paths. The checks in [lib/mlu](lib/mlu)
define the exact limits. Inputs must be on the same MLU device without gradients
or lazy view flags. They must be contiguous except for optional gaps between
score rows in grouped routing. Selected read-only weight slots accept the exact
`torch.nn.Parameter` type with `requires_grad=False`. Zero-sized inputs,
other tensor subclasses, tracing, compilation and detected graph capture retain
the Python entry. Python scalar arguments on the native path use exact
built-in types. Packed lengths, positions, slot mappings and request metadata
must meet the original operators' value and non-aliasing contracts. The
wrappers check shapes, dtypes and devices without reading indexing arrays
back to the host.

| Operator | Main native case |
| --- | --- |
| moe_sum | Dense unmasked reduction, up to 16 routed slots, caller-provided output |
| gemma_rms_norm | Contiguous last dimension up to 8192 |
| fused_add_rms_norm | Single normalized dimension up to 8192, distinct in-place inputs |
| fused_q_kv_rmsnorm | Two rank-2 inputs with widths up to 8192. Short grids divisible by four use two launches |
| gate_sigmoid_mul | Identical input shape and dtype |
| fused_indexer_weight_scale | FP32 weights and scales |
| hc_expand | Rank-2 input, 1 to 8 streams |
| fused_kimi_k3_mla_kv_concat | FP16/BF16 widths 128 and 64, distinct output |
| expand_pools_and_append_tail | INT32 pool IDs and sequence lengths, pool size 1 to 16 |
| topk_softplus_sqrt | Up to 512 experts and top 8 without correction or hash lookup |
| compute_global_topk_indices_and_lens | INT32 indices, explicit INT32 validity vector |
| combine_topk_swa_indices | INT32 metadata and aligned output |
| pack_seq_triton, unpack_seq_triton | INT32 lengths, default tile arguments and explicit max_length or total_tokens |
| silu_and_mul_with_clamp | Dense same-dtype tensors and a positive floating limit up to 128 |
| triton_ihc_pre, triton_ihc_post | FP16/BF16, up to 8 streams. Pre uses the two-stage decode path below 256 tokens |
| ple_gate | FP16/BF16 activations and contiguous FP32 weights |
| hc_combine | Rank-2 residual and block, up to 8 streams |
| pad_indexer_heads | Contiguous floating storage with a bounded, grid-stride copy |
| fused_qk_norm_rope, fused_qk_rmsnorm_rope_gate | Head dimensions 64/128/256, rotary widths 32/64/128, 1-D positions, no MRoPE |
| fused_kimi_k3_mla_key_concat_kv_cache_insert, fused_kimi_k3_mla_decode_q_concat_kv_cache_insert | Copy-only dense Kimi cache, page record width 576, INT64 slots |
| fused_kimi_k3_mla_key_concat_ds_mla_insert, fused_kimi_k3_mla_decode_q_concat_ds_mla_insert | Copy-only byte cache, record width 656. Prefill uses groups of four heads |
| grouped_topk | Up to 1024 experts, 8 groups, 4 selected groups and top 16. Multiple groups require power-of-two group width. Scores can have gaps between rows with unit column stride. Contiguous bias with one element per expert may be a frozen parameter or a reshaped tensor. The scaling factor accepts a float or a 32-bit integer |
| moe_align_block_size | Unmapped INT32 routes, power-of-two expert counts 16 through 256, up to 8192 routes |
| fused_kda_gate_chunk_cumsum | Dense non-packed input, explicit bias, ordinary gate, chunk size 64, FP32 output |
| silu_and_mul_quant | Two-dimensional FP16/BF16, one FP32 scale, default E4M3FN storage |
| per_token_group_quant_fp8 | Contiguous matrices, power-of-two groups through 8192, row-major scales. MLU590 keeps FP32 by default and accepts explicit torch.float8_e4m3fn |
| indexer_k_quant_and_cache | 128-wide keys, 132-byte records with UE8M0 scaling and INT64 slots |
| fused_inv_rope_fp8_quant | Explicit torch.float8_e4m3fn, 512-wide heads, 64 rotary dimensions and unpacked scales |
| fused_recurrent_kda_fwd | One token per sequence, dense state, 1-D state indices, K=V=64 or 128, default normalized Q/K |
| rejection_sample | Ordinary speculative chain, no draft logits cache, FP32 sampling, up to 16 steps |
| gumbel_sample | Contiguous non-drafting logits without bias or cache, FP32 sampling. Long batches use row offsets and wide vocabularies reduce contiguous token ranges in at most 256 partial results per row |
| fused_mla_kv_concat | 64-wide RoPE, 512-wide latent, auto cache storage |
| mhc_pre, mhc_pre_broadcast | BF16, four streams, 1 to 512 tokens and widths divisible by 128 |

The extension uses FlagGems device guards, current streams, and its installed
libtriton_jit. Launch geometry is static or derived from shapes. Cold
specializations still compile. Three FP8 paths store the E4M3FN encoding via byte views and reuse
the repository's software encoder. The MLU routing path avoids packed INT64
ranking. The sampler uses explicit 32-bit halves of the generator state. A singleton
seed or position with non-unit stride uses the original implementation.
Native per-token quantization iterates over groups with a bounded launch grid.
The default FP32 path normalizes with the rounded stored scale.
If that scale underflows to zero, nonzero values saturate and zeros stay
zero. The original magnitudes cannot be recovered from a zero scale.
UE8M0 uses a positive scale floor.

Grouped routing, indexer cache updates and inverse RoPE split long token
ranges across grid dimensions so X never exceeds 16383. The native path preserves
FP32 selection for the original fast shapes and the input-precision
rounding of the generic sigmoid path for larger configurations.

## Validation

Run in the same installed environment with the repository root on PYTHONPATH,
without adding src. Select one idle MLU and a private Triton cache first.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export FLAGGEMS_VLLM_USE_CPP=1
python cpp/tests/check_mlu_dispatch.py enabled
python cpp/tests/check_mlu_regressions.py
python cpp/tests/check_mlu.py
python cpp/tests/check_mlu_edges.py
python cpp/tests/check_mlu_dtypes.py
FLAGGEMS_VLLM_USE_CPP=0 python cpp/tests/check_mlu_dispatch.py disabled
FLAGGEMS_VLLM_USE_CPP=0 python cpp/tests/check_mlu_regressions.py
```

The benchmark checks outputs and mutations against independent references on
a separate stream, then measures warm public calls. It alternates nine pairs
of 32 calls and excludes input restoration from timing. For 35 operators,
the timing baseline calls the original Python entry. For grouped routing,
indexer cache, inverse RoPE and per-token group quantization, the test-only
[launchers](tests/mlu_launchers.py) invoke the same private Triton kernels
from Python. The benchmark labels these four results `adapter`. Report
their launch overhead separately from the `original` comparisons. Both
groups use independent correctness references.
The scripts do not estimate model throughput or certify all input combinations.
Native regression checks cover very small FP32 scales, row counts on both
sides of the grid limit, padded and reversed slots, strided scores and
serialization. With the extension off, checks verify all original callable
identities and the absence of private kernel imports. Tests for the MLU-only
routing and FP8 paths run with the extension enabled.

The existing Cambricon CI job runs the wheel checks when selected by the
repository's vendor workflow. It uses an installed FlagGems native package or
a runner-local directory of matching FlagGems Python and native wheels from
the repository variable `FLAGGEMS_MLU_WHEEL_DIR`. Python-only environments
run disabled-mode regressions and report the missing native coverage.
To replay the checks on a prepared host, use `bash cpp/tests/run_mlu_ci.sh`.
The optional arguments `/path/to/wheel-pair --contracts-only` reuse an
existing FlagGems-vllm build and run only the packaging and public API checks.
