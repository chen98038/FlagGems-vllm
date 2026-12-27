// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <flag_gems/backend_utils.h>
#include <torch/extension.h>
#include <triton_jit/triton_jit_function.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace py = pybind11;

namespace {
bool supported(const at::Tensor& x) {
#if defined(BACKEND_CUDA) || defined(BACKEND_IX)
  if (!x.is_cuda()) return false;
#else
  if (!x.is_privateuseone()) return false;
#endif
  return x.layout() == at::kStrided && !x.is_nested() && !x.requires_grad() &&
         !x.is_neg() && x.dim() <= 8 &&
         (x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16 ||
          x.scalar_type() == at::kFloat);
}

at::Tensor cast_sigmoid(const at::Tensor& x, at::ScalarType dtype,
                        const std::string& source) {
  auto y = at::empty(x.sizes(), x.options().dtype(dtype));
  const int64_t n = x.numel();
  if (n == 0) return y;

  const auto input = x.contiguous();
  const auto stream = flag_gems::backend::getCurrentStream(x.device());
  const auto raw = flag_gems::backend::getRawStream(stream);
  // The JIT sees the same Triton math as Python, without running LibTuner.
#if defined(BACKEND_NPU)
  constexpr auto kernel = "_cast_sigmoid_grid_stride_kernel";
  static const unsigned cores = py::module_::import("triton.runtime")
                                    .attr("driver").attr("active").attr("utils")
                                    .attr("get_aivector_core_num")().cast<unsigned>();
  TORCH_CHECK(cores > 0, "cast_sigmoid requires Ascend vector cores");
#else
  constexpr auto kernel = "_cast_sigmoid_kernel";
#endif
  static const auto& fn = triton_jit::TritonJITFunction::get_instance(source, kernel);
#if defined(BACKEND_MLU)
  // MLU multiplies grid_x by num_warps before checking its 65535 limit.
  constexpr int block = 8192;
  constexpr unsigned warps = 1, stages = 1;
  constexpr int64_t limit = (65535 / warps) * block;
#else
  // Keep the int32 element count and rounded tile offsets in range.
  constexpr int64_t limit = 1LL << 30;
#if defined(BACKEND_NPU)
  constexpr int block = 8192;
  constexpr unsigned warps = 4, stages = 1;
#else
  constexpr int block = 1024;
  constexpr unsigned warps = 4, stages = 2;
#endif
#endif

  auto launch = [&](const at::Tensor& src, const at::Tensor& dst, int64_t size) {
    auto grid = static_cast<unsigned>((size + block - 1) / block);
#if defined(BACKEND_NPU)
    grid = std::min(grid, cores);
#endif
    fn(raw, grid, 1U, 1U, warps, stages, src, dst, static_cast<int>(size), block);
  };
  if (n <= limit) {
    launch(input, y, n);
  } else {
    const auto src = input.view({-1});
    const auto dst = y.view({-1});
    for (int64_t offset = 0; offset < n; offset += limit) {
      const auto size = std::min(n - offset, limit);
      launch(src.narrow(0, offset, size), dst.narrow(0, offset, size), size);
    }
  }
  return y;
}
}  // namespace

void bind_cast_sigmoid(py::module_& m) {
  auto op = py::module_::import("flaggems_vllm.ops.cast_sigmoid");
  auto torch = py::module_::import("torch");
  py::object api = py::module_::import("flaggems_vllm.runtime").attr("torch_device_fn");
#if defined(BACKEND_NPU)
  const auto source_module = py::module_::import("flaggems_vllm._cpp_npu");
#else
  const auto& source_module = op;
#endif
  const std::string source = source_module.attr("__file__").cast<std::string>();
  const py::object fallback = op.attr("cast_sigmoid");
  const py::object tensor = torch.attr("Tensor");
  const py::object fp16 = torch.attr("float16");
  const py::object bf16 = torch.attr("bfloat16");
  const py::object fp32 = torch.attr("float32");
  const py::object compiling = torch.attr("compiler").attr("is_compiling");
  const py::object tracing = torch.attr("jit").attr("is_tracing");
  const py::object capturing = py::getattr(api, "is_current_stream_capturing", py::none());

  auto call = [=](py::object x, py::object out_dtype,
                  py::object compute_dtype) -> py::object {
    // Keep Python's validation, exceptions and tensor-subclass behavior.
    auto original = [&] { return fallback(x, out_dtype, compute_dtype); };
    if (py::type::of(x).ptr() != tensor.ptr() ||
        (!compute_dtype.is_none() && !compute_dtype.is(fp32))) {
      return original();
    }
    const auto input = x.cast<at::Tensor>();
    if (!supported(input) || compiling().cast<bool>() || tracing().cast<bool>()) {
      return original();
    }

    auto dtype = input.scalar_type();
    if (out_dtype.is(fp32)) {
      dtype = at::kFloat;
    } else if (out_dtype.is(fp16)) {
      dtype = at::kHalf;
    } else if (out_dtype.is(bf16)) {
      dtype = at::kBFloat16;
    } else if (!out_dtype.is_none()) {
      return original();
    }

    const c10::DeviceGuard guard(input.device());
    if (!capturing.is_none() && capturing().cast<bool>()) return original();
    // Never retry in Python after a native launch failure.
    return py::cast(cast_sigmoid(input, dtype, source));
  };
  m.def("cast_sigmoid", call, py::arg("x"), py::arg("out_dtype") = py::none(),
        py::arg("compute_dtype") = fp32);
}
