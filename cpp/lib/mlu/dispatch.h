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

#pragma once
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <flag_gems/backend_utils.h>
#include <triton_jit/triton_jit_function.h>
#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <vector>
#include <bit>
#include <cmath>

namespace fgv::mlu {
namespace py = pybind11;
using T = at::Tensor;
using Obj = py::object;

// Allow for up to four warps per program within the MLU X limit.
inline constexpr int kMaxGridX = 65535 / 4;

struct Unsupported {};
inline void require(bool condition) {
  if (!condition) throw Unsupported{};
}
inline int divup(int64_t n, int tile) { return (n + tile - 1) / tile; }
inline int pow2(int n) { return std::bit_ceil(static_cast<unsigned>(n)); }
inline bool floats(const T& x) {
  return x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf ||
         x.scalar_type() == at::kFloat;
}
inline bool narrow(const T& x) {
  return x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf;
}
inline bool shape(const T& x, at::IntArrayRef sizes) { return x.sizes().equals(sizes); }
inline bool separate(const T& x, const T& y) {
  // Fast paths below accept dense contiguous buffers only.
  const auto a = reinterpret_cast<uintptr_t>(x.data_ptr());
  const auto b = reinterpret_cast<uintptr_t>(y.data_ptr());
  return a < b ? b - a >= x.nbytes() : a - b >= y.nbytes();
}

struct Call {
  const std::string& source;
  py::handle tensor_type;
  py::handle parameter_type;
  std::array<py::handle, 32> args{};
  T first;
  unsigned launches = 0;
  bool fuse = true;
  std::string kernel_source;

  bool none(int i) const { return !args[i] || args[i].is_none(); }
  int number(int i, int lo, int hi) const {
    require(args[i] && PyLong_CheckExact(args[i].ptr()));
    int overflow = 0;
    auto n = PyLong_AsLongAndOverflow(args[i].ptr(), &overflow);
    require(!overflow && n >= lo && n <= hi);
    return static_cast<int>(n);
  }
  float scalar(int i) const {
    require(args[i] && PyFloat_CheckExact(args[i].ptr()));
    auto f = PyFloat_AS_DOUBLE(args[i].ptr());
    require(std::isfinite(f) && std::abs(f) <= std::numeric_limits<float>::max());
    return static_cast<float>(f);
  }
  bool boolean(int i) const {
    require(args[i] && PyBool_Check(args[i].ptr()));
    return args[i].ptr() == Py_True;
  }
  // Only a known read-only weight slot may accept a frozen nn.Parameter.
  T weight(int i, int rank) const { return tensor(i, rank, true); }
  T tensor(int i, int rank = -1, bool weight_slot = false, bool row_gaps = false) const {
    auto a = args[i];
    require(a && (py::type::of(a).is(tensor_type) ||
                  (weight_slot && py::type::of(a).is(parameter_type))));
    auto t = a.cast<T>();
    require(t.is_privateuseone() && (!first.defined() || first.device() == t.device()) &&
            t.layout() == at::kStrided && !t.is_nested() && !t.requires_grad() && !t.is_neg() &&
            !t.is_conj() && t.dim() <= 8 && (rank < 0 || rank == t.dim()) && t.numel() > 0 &&
            t.numel() < (1LL << 30));
    // Only grouped routing passes the row pitch to its read-only score load.
    require(t.is_contiguous() ||
            (row_gaps && t.dim() == 2 && t.stride(1) == 1 && t.stride(0) >= t.size(1) &&
             t.stride(0) <= (1LL << 30) / t.size(0)));
    return t;
  }
  template <typename... Args>
  void run(const char* name, int x, int y, int z, Args... params) {
    require(x > 0 && x <= kMaxGridX && y > 0 && y <= 65535 && z > 0 && z <= 65535);
    auto stream =
        flag_gems::backend::getRawStream(flag_gems::backend::getCurrentStream(first.device()));
    const auto& kernel = triton_jit::TritonJITFunction::get_instance(
        kernel_source.empty() ? source : kernel_source, name);
    ++launches;
    triton_jit::CompileOptions options{1, 1, {}};
    if (!fuse) options.extra["enable_fp_fusion"] = "false";
    kernel(stream, x, y, z, options, params...);
  }
};
using Wrapper = Obj (*)(Call&);
void bind(py::module_& m, const char* op, Wrapper wrapper, const char* module = nullptr);
void bind_attention(py::module_& m);
void bind_routing(py::module_& m);
void bind_decode(py::module_& m);
void bind_sequence(py::module_& m);
void bind_dense(py::module_& m);
}  // namespace fgv::mlu
