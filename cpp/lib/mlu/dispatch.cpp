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
#include <unordered_map>

namespace fgv::mlu {
namespace {
// Per-thread diagnostics allow tests to prove a call did not take the Python path.
thread_local std::unordered_map<std::string, uint64_t> native_calls;
}  // namespace

void bind(py::module_& m, const char* op, Wrapper wrapper, const char* module) {
  const std::string name(op);
  const std::string path(module ? module : op);
  const bool row_gaps = name == "grouped_topk";
  auto mod = py::module_::import(("flaggems_vllm.ops." + path).c_str());
  const auto source = mod.attr("__file__").cast<std::string>();
  const Obj original = mod.attr(op);
  const Obj torch = py::module_::import("torch");
  const Obj tensor = torch.attr("Tensor");
  const Obj parameter = torch.attr("nn").attr("Parameter");
  const Obj compiling = torch.attr("compiler").attr("is_compiling");
  const Obj tracing = torch.attr("jit").attr("is_tracing");
  const Obj capturing =
      py::getattr(torch.attr("mlu"), "is_current_stream_capturing", py::none());
  const auto inspect = py::module_::import("inspect");
  const auto sig = inspect.attr("signature")(original);
  const auto empty = inspect.attr("Parameter").attr("empty");
  std::vector<std::string> keys;
  std::vector<Obj> defaults;
  size_t positional = 0;
  for (auto p : sig.attr("parameters").attr("values")()) {
    keys.push_back(py::str(p.attr("name")));
    defaults.push_back(p.attr("default"));
    if (p.attr("kind").cast<int>() == 1) ++positional;
  }
  TORCH_CHECK(keys.size() <= 32 && positional, "Invalid operator signature: ", name);
  m.attr("_mlu_modules")[py::str(name)] = py::str(path);
  m.def(op, [=](py::args args, py::kwargs kw) -> Obj {
    Call c{source, tensor, parameter};
    try {
      require(args.size() <= positional);
      for (size_t i = 0; i < args.size(); ++i) c.args[i] = args[i];
      for (auto entry : kw) {
        require(PyUnicode_CheckExact(entry.first.ptr()));
        const auto it = std::find(keys.begin(), keys.end(), entry.first.cast<std::string>());
        require(it != keys.end());
        auto& slot = c.args[it - keys.begin()];
        require(!slot);
        slot = entry.second;
      }
      for (size_t i = args.size(); i < keys.size(); ++i) {
        if (!c.args[i]) {
          require(!defaults[i].is(empty));
          c.args[i] = defaults[i];
        }
      }
      c.first = c.tensor(0, -1, false, row_gaps);
      const c10::DeviceGuard guard(c.first.device());
      require(!compiling().cast<bool>() && !tracing().cast<bool>() &&
              (capturing.is_none() || !capturing().cast<bool>()));
      auto out = wrapper(c);
      TORCH_CHECK(c.launches, "MLU fast path did not launch: ", name);
      ++native_calls[name];
      return out;
    } catch (Unsupported&) {
      TORCH_CHECK(!c.launches, "MLU fast path rejected arguments after launch: ", name);
    }
    return original(*args, **kw);
  });
}
}  // namespace fgv::mlu

void bind_mlu_ops(pybind11::module_& m) {
  namespace py = pybind11;
  // Also fail closed when an old Python package loads this newer library.
  const auto dispatch = py::module_::import("flaggems_vllm._cpp_dispatch");
  if (py::getattr(dispatch, "_MLU_ABI", py::int_(-1)).cast<int>() != FGV_MLU_ABI)
    throw py::import_error("FlagGems-vllm MLU binding ABI mismatch");
  m.attr("_mlu_abi") = FGV_MLU_ABI;
  m.attr("_mlu_modules") = py::dict();
  m.def("_mlu_native_calls", [](const std::string& name) {
    auto it = fgv::mlu::native_calls.find(name);
    return it == fgv::mlu::native_calls.end() ? uint64_t{0} : it->second;
  });
  fgv::mlu::bind_dense(m);
  fgv::mlu::bind_sequence(m);
  fgv::mlu::bind_decode(m);
  fgv::mlu::bind_routing(m);
  fgv::mlu::bind_attention(m);
}
