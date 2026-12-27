# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Wheel and dispatch contract checks. No device or Torch installation needed."""

import importlib.util
import inspect
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import setup_cpp


def load_dispatch():
    path = Path(__file__).resolve().parents[2] / "src/flaggems_vllm/_cpp_dispatch.py"
    spec = importlib.util.spec_from_file_location("_test_dispatch", path)
    module = importlib.util.module_from_spec(spec)
    torch = SimpleNamespace(_C=SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True))
    with patch.dict(sys.modules, torch=torch):
        spec.loader.exec_module(module)
    return module


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.dispatch = load_dispatch()

    def test_mlu_version(self):
        self.assertEqual(setup_cpp.MLU_ABI, self.dispatch._MLU_ABI)
        self.assertEqual(len(self.dispatch._MLU_OPS), 39)
        for base in ["0.3.0.dev1", "0.3.0+build"]:
            version = setup_cpp.native_version(base)
            self.assertTrue(version.endswith(f"mluabi{setup_cpp.MLU_ABI}"))
            self.assertEqual(version.count("+"), 1)

    def test_other_vendors_leave_python_dispatch_untouched(self):
        d = self.dispatch
        original = object()
        public = {"cast_sigmoid": original, "moe_sum": original}
        with patch.object(d, "_load_extension") as load:
            for vendor in ("another_vendor", None):
                d.install_cpp_ops(public, vendor)
            load.assert_not_called()
        self.assertEqual(public, {"cast_sigmoid": original, "moe_sum": original})

    def test_adapter(self):
        def public(x, /, n=2, *, alpha=1):
            """Sample public op."""
            return x * n * alpha

        native = Mock(wraps=public)
        entry = self.dispatch._public_entry(public, native)
        self.assertEqual(inspect.signature(public), inspect.signature(entry))
        self.assertIs(entry.__globals__, public.__globals__)
        self.assertIs(entry.__wrapped__, public)
        self.assertEqual(entry.__module__, public.__module__)
        self.assertEqual(entry.__doc__, public.__doc__)
        self.assertEqual(entry(4, alpha=3), 24)
        native.assert_called_once_with(4, alpha=3)
        with self.assertRaises(TypeError):
            entry(x=4)

    def test_pickle_preserves_leaf_and_package(self):
        # A local function models operators returned by a Python factory.
        def sample(x):
            return x + 1

        d = self.dispatch
        leaf = ModuleType("_test_leaf")
        sample.__module__ = leaf.__name__
        leaf.sample = sample
        pkg = SimpleNamespace(sample=sample)
        modules = {
            "flaggems_vllm.ops.cast_sigmoid": SimpleNamespace(cast_sigmoid=object()),
            "flaggems_vllm.ops.sample": leaf,
            "flaggems_vllm.ops": pkg,
            leaf.__name__: leaf,
        }
        ext = SimpleNamespace(_mlu_modules={"sample": "sample"}, sample=lambda x: x + 2)
        public = {"sample": sample}
        with (
            patch.dict(sys.modules, {leaf.__name__: leaf}),
            patch.object(d, "_load_extension", return_value=ext),
            patch.object(d, "import_module", side_effect=modules.__getitem__),
        ):
            d.install_cpp_ops(public, "cambricon")
            entry = public["sample"]
            self.assertIs(pickle.loads(pickle.dumps(entry)), entry)
            self.assertIs(pkg.sample, entry)
            self.assertIs(leaf.sample, sample)
            self.assertIs(entry.__wrapped__, sample)
            self.assertEqual(entry(1), 3)
            self.assertEqual(leaf.sample(1), 2)

    def test_incompatible_wheels(self):
        d = self.dispatch
        with tempfile.TemporaryDirectory() as root:
            spec = SimpleNamespace(origin=str(Path(root) / "_cpp_ops.so"))
            info = dict(
                backend="MLU",
                torch="1",
                native="flag-gems-cpp-mlu==1",
                flaggems_vllm="1",
                cxx11_abi=1,
            )
            manifest = Path(root) / "_cpp_build.json"
            with (
                patch.object(d, "find_spec", return_value=spec),
                patch.object(d, "version", return_value="1"),
                patch.object(d, "import_module") as loader,
            ):
                for stale in [info, dict(info, mlu_abi=d._MLU_ABI - 1)]:
                    manifest.write_text(json.dumps(stale))
                    with self.assertRaisesRegex(
                        ImportError, "incompatible native build"
                    ):
                        d._load_extension()
                loader.assert_not_called()
                manifest.write_text(json.dumps(dict(info, mlu_abi=d._MLU_ABI)))
                ext = SimpleNamespace(backend="MLU", cxx11_abi=1, _mlu_abi=d._MLU_ABI)
                loader.return_value = ext
                with self.assertRaisesRegex(ImportError, "operator bindings"):
                    d._load_extension()
                ext._mlu_modules = {k: k for k in d._MLU_OPS}
                with self.assertRaisesRegex(ImportError, "operator bindings"):
                    d._load_extension()
                for name in d._MLU_OPS:
                    setattr(ext, name, Mock())
                with self.assertRaisesRegex(ImportError, "operator bindings"):
                    d._load_extension()
                ext.cast_sigmoid = Mock()
                self.assertIs(ext, d._load_extension())
                ext._mlu_abi -= 1
                with self.assertRaisesRegex(ImportError, "operator bindings"):
                    d._load_extension()
