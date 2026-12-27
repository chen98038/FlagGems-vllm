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

#include "dispatch.h"
namespace fgv::mlu {
namespace {
// The device multiplies grid X by the warp count. Split long rows along
// another axis, preserving the logical row number and the scale strides.
int tiles(int rows) { return divup(rows, 16383); }
void fp8(Call& c) {
  static const auto src =
      py::module_::import("flaggems_vllm._cpp_mlu_fp8").attr("__file__").cast<std::string>();
  c.kernel_source = src;
}
bool dtype(py::handle obj, const char* name) {
  return obj.is(py::module_::import("torch").attr(name));
}
Obj quant(Call& c) {
  auto x = c.tensor(0, 2);
  int group = c.number(1, 1, 8192), m = x.size(0), d = x.size(1);
  auto eps = c.scalar(2);
  require(floats(x) && eps > 0 && std::has_single_bit(unsigned(group)) && d % group == 0 &&
          !c.boolean(4));
  auto format = c.args[3];
  py::object default_dtype;
  if (c.none(3)) {
    default_dtype = py::module_::import("flaggems_vllm.ops.per_token_group_quant_fp8")
                        .attr("SUPPORTED_FP8_DTYPE");
    format = default_dtype;
  }
  bool fp32 = dtype(format, "float32");
  require(fp32 || dtype(format, "float8_e4m3fn"));
  fp8(c);
  auto q = at::empty_like(x, x.options().dtype(fp32 ? at::kFloat : at::kFloat8_e4m3fn));
  auto s = at::empty({m, d / group}, x.options().dtype(at::kFloat));
  int groups = x.numel() / group;
  c.run("_quant", std::min(groups, 16383), 1, 1, x, fp32 ? q : q.view(at::kByte), s, eps,
        groups, group, c.boolean(5), fp32);
  return py::make_tuple(q, s);
}
Obj cache(Call& c) {
  auto k = c.tensor(0, 2), cache = c.tensor(1, 3), slots = c.tensor(2, 1);
  int page = cache.size(1);
  require(narrow(k) && k.size(1) == 128 && slots.numel() == k.size(0) &&
          slots.scalar_type() == at::kLong && cache.scalar_type() == at::kByte &&
          cache.size(2) == 132 && page <= 128 && cache.data_ptr() &&
          reinterpret_cast<uintptr_t>(cache.data_ptr()) % 4 == 0 && separate(k, cache) &&
          separate(slots, cache) && c.number(3, 128, 128) == 128 &&
          PyUnicode_CheckExact(c.args[4].ptr()) && c.args[4].cast<std::string>() == "ue8m0");
  fp8(c);
  auto scales =
      cache.view({cache.size(0), -1}).narrow(1, page * 128, page * 4).view(at::kFloat);
  int m = k.size(0), y = tiles(m);
  c.run("_cache", divup(m, y), y, 1, k, cache, scales, slots, int(cache.size(0)), m, page);
  return py::none();
}
Obj inv(Call& c) {
  auto x = c.tensor(0, 3), p = c.tensor(1, 1), table = c.tensor(2, 2);
  int m = x.size(0), h = x.size(1), g = c.number(3, 1, 128), per = c.number(4, 1, 128);
  auto eps = c.scalar(8);
  require(narrow(x) && eps > 0 && p.numel() == m && p.scalar_type() == at::kLong &&
          table.scalar_type() == at::kFloat && table.size(1) == 64 && x.size(2) == 512 &&
          g * per == h && dtype(c.args[9], "float8_e4m3fn") && !c.boolean(10));
  c.number(5, 448, 448);
  c.number(6, 64, 64);
  c.number(7, 128, 128);
  fp8(c);
  int aligned = divup(m, 4) * 4;
  auto q = at::empty({g, m, 512 * per}, x.options().dtype(at::kFloat8_e4m3fn));
  auto s = at::empty({g, 4 * per, aligned}, x.options().dtype(at::kFloat));
  int z = tiles(aligned);
  c.run("_inv", divup(aligned, z), h, z, x, p, table, q.view(at::kByte), s, m, eps, h, per);
  return py::make_tuple(q.transpose(0, 1), s.narrow(2, 0, m).transpose(1, 2).transpose(0, 1));
}
Obj silu(Call& c) {
  auto x = c.tensor(0, 2), s = c.tensor(1);
  int m = x.size(0), d = x.size(1) / 2;
  require(narrow(x) && x.size(1) == 2 * d && d > 0 && s.scalar_type() == at::kFloat &&
          s.dim() <= 1 && s.numel() == 1 && c.none(2));
  // Follow the public API's dialect choice. Only software E4M3FN mode 5 uses this binding.
  const auto mod = py::module_::import("flaggems_vllm.ops.silu_and_mul_quant")
                       .attr("_FP8_DEFAULT")
                       .cast<py::list>();
  if (!mod.size())
    py::module_::import("flaggems_vllm.ops.silu_and_mul_quant")
        .attr("_setup_fp8")(c.args[0].attr("device"));
  require(dtype(mod[0], "float8_e4m3fn"));
  auto out = at::empty({m, d}, x.options().dtype(at::kFloat8_e4m3fn));
  c.run("_silu_and_mul_quant_kernel", divup(d, 1024), m, 1, x, out.view(at::kByte), s, d, 1024,
        448., 5, false, d % 1024 == 0, 1, 1);
  return py::cast(out);
}
Obj grouped(Call& c) {
  const auto x = c.first, bias = c.weight(6, -1);
  require(x.dim() == 2);
  int e = x.size(1), groups = c.number(1, 1, 8), keep = c.number(2, 1, 4);
  int m = x.size(0), k = c.number(3, 1, 16), width = e / groups;
  require(e <= 1024 && e % groups == 0 && width >= 2 && keep <= groups &&
          (groups == 1 || std::has_single_bit(unsigned(width))) && k <= keep * width &&
          floats(x) && floats(bias) && bias.numel() == e && c.none(8));
  bool fast = e <= 256 && k <= 8 && (groups == 1 || (width <= 32 && width * keep <= 128));
  int pitch = m == 1 ? e : x.stride(0), y = tiles(m);
  auto w = at::empty({m, k}, x.options().dtype(at::kFloat)),
       idx = at::empty({m, k}, x.options().dtype(at::kInt));
  int scoring = c.number(7, 0, 1);
  static const auto src =
      py::module_::import("flaggems_vllm._cpp_mlu").attr("__file__").cast<std::string>();
  c.kernel_source = src;
  // The kernel indexes the contiguous bias by flat expert ID.
  const float scale = c.args[5] && PyLong_CheckExact(c.args[5].ptr())
                          ? static_cast<float>(c.number(5, std::numeric_limits<int>::min(),
                                                        std::numeric_limits<int>::max()))
                          : c.scalar(5);
  c.run("_route", divup(m, y), y, 1, x, bias, w, idx, scale, m, pitch, e, pow2(e), groups, keep,
        k, c.boolean(4), scoring == 1, fast);
  return py::make_tuple(w, idx);
}
Obj align(Call& c) {
  auto ids = c.tensor(0, 2);
  require(ids.scalar_type() == at::kInt && c.none(3) && !c.boolean(4) && c.boolean(5) &&
          !c.boolean(6));
  int n = ids.numel(), block = c.number(1, 4, 128), experts = c.number(2, 16, 256);
  require(std::has_single_bit(unsigned(experts)) && n <= 8192);
  int cap = n + experts * (block - 1), blocks = divup(cap, block),
      tile = pow2(divup(n, experts));
  auto sorted = at::empty({cap}, ids.options()), exp = at::empty({blocks}, ids.options()),
       total = at::empty({1}, ids.options());
  auto sums = at::zeros({experts + 1}, ids.options()),
       counts = at::zeros({experts + 1, experts}, ids.options());
  c.run("moe_align_block_size_stage1", experts, 1, 1, ids, counts, experts, n, tile, sorted,
        exp, cap, blocks, pow2(divup(cap, experts)), pow2(divup(blocks, experts)), true);
  c.run("moe_align_block_size_stage2_vec", experts, 1, 1, counts, experts);
  c.run("moe_align_block_size_stage3", 1, 1, 1, total, counts, sums, experts, experts, block);
  c.run("moe_align_block_size_stage4", experts, 1, 1, ids, sorted, exp, counts, sums, experts,
        block, n, tile, true);
  return py::make_tuple(sorted, exp, total);
}
Obj scan(Call& c) {
  auto g = c.tensor(0, 4), a = c.tensor(1), bias = c.tensor(2);
  int b = g.size(0), t = g.size(1), h = g.size(2), d = g.size(3), bt = c.number(7, 64, 64);
  require(narrow(g) && d <= 256 && h <= 128 && a.numel() == h && bias.numel() == h * d &&
          a.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat && c.none(5) &&
          c.none(6) && dtype(c.args[8], "float32") && !c.boolean(9));
  int nt = divup(t, bt);
  auto y = at::empty_like(g, g.options().dtype(at::kFloat));
  c.run("kda_gate_cumsum_fwd_kernel", divup(d, 32), nt, b * h, g, a, y, bias, std::nullopt,
        std::nullopt, 1.4426950216f, c.scalar(3), c.scalar(4), false, c.scalar(10), t, h, d, bt,
        32, true, false, false, t, nt, b, b, false, false, std::nullopt, std::nullopt);
  return py::cast(y);
}
}  // namespace
void bind_routing(py::module_& m) {
  bind(m, "grouped_topk", grouped);
  bind(m, "moe_align_block_size", align);
  bind(m, "fused_kda_gate_chunk_cumsum", scan);
  bind(m, "silu_and_mul_quant", silu);
  bind(m, "per_token_group_quant_fp8", quant);
  bind(m, "indexer_k_quant_and_cache", cache);
  bind(m, "fused_inv_rope_fp8_quant", inv);
}
}  // namespace fgv::mlu
