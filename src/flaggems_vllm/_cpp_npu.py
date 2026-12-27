# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Bound the Ascend launch grid without changing the Python operator."""

import triton
import triton.language as tl


@triton.jit
def _cast_sigmoid_grid_stride_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    for pid in range(tl.program_id(0), tl.cdiv(N, BLOCK_SIZE), tl.num_programs(0)):
        offsets = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        y = 1.0 / (1.0 + tl.math.exp2(-x * 1.4426950408889634))
        tl.store(y_ptr + offsets, y.to(y_ptr.dtype.element_ty), mask=mask)
