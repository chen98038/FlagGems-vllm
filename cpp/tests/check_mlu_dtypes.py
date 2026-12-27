# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Additional CPU-reference checks for floating native specializations."""

import sys
import traceback

import torch
from check_mlu import native, run

FLOAT = [
    "moe_sum",
    "gemma_rms_norm",
    "fused_add_rms_norm",
    "gate_sigmoid_mul",
    "hc_expand",
    "hc_combine",
    "silu_and_mul_with_clamp",
    "pad_indexer_heads",
    "pack_seq_triton",
    "unpack_seq_triton",
    "fused_q_kv_rmsnorm",
]
HALF = FLOAT + [
    "fused_kimi_k3_mla_kv_concat",
    "fused_kimi_k3_mla_key_concat_kv_cache_insert",
    "fused_kimi_k3_mla_decode_q_concat_kv_cache_insert",
    "fused_kimi_k3_mla_key_concat_ds_mla_insert",
    "fused_kimi_k3_mla_decode_q_concat_ds_mla_insert",
    "fused_qk_norm_rope",
    "fused_qk_rmsnorm_rope_gate",
    "fused_mla_kv_concat",
    "per_token_group_quant_fp8",
    "indexer_k_quant_and_cache",
    "fused_inv_rope_fp8_quant",
    "silu_and_mul_quant",
    "fused_kda_gate_chunk_cumsum",
    "fused_recurrent_kda_fwd",
    "triton_ihc_post",
    "triton_ihc_pre",
    "ple_gate",
    "rejection_sample",
]


if __name__ == "__main__":
    assert torch.mlu.device_count() == 1 and "590" in torch.mlu.get_device_name(0)
    print("DTYPE_DEVICE", torch.mlu.get_device_properties(0), native.__file__)
    failed = []
    with torch.no_grad():
        for dtype, names in [(torch.float16, HALF), (torch.float32, FLOAT)]:
            for name in names:
                if sys.argv[1:] and name not in sys.argv[1:]:
                    continue
                try:
                    run(name, 8, dtype, False, native_only=True)
                except Exception:
                    traceback.print_exc()
                    failed.append((name, str(dtype)))
                    print("FAIL_DTYPE", name, dtype)
    print("DTYPE_FAILURES", failed)
    sys.exit(bool(failed))
