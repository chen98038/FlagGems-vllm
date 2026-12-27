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

"""Packaging checks that run without an accelerator or an installed Torch."""

import os
import tempfile
import types
import unittest
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

import setup_cpp
import smoke


def _populate_jit_tree(prefix, with_fmt=True):
    items = [
        "include/triton_jit/triton_jit_function.h",
        "lib/libtriton_jit.so",
        "share/triton_jit/scripts/standalone_compile.py",
    ]
    if with_fmt:
        items.extend(["include/fmt/core.h", "include/fmt/format-inl.h"])
    for rel in items:
        target = prefix / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()


class BuildTest(unittest.TestCase):
    def test_explicit_mlu_build(self):
        with patch.dict(os.environ, {"FLAGGEMS_BACKEND": "other"}, clear=True):
            for backend in ("", "other"):
                os.environ["FLAGGEMS_VLLM_CPP_BACKEND"] = backend
                with self.assertRaisesRegex(
                    RuntimeError, "FLAGGEMS_VLLM_CPP_BACKEND=MLU"
                ):
                    setup_cpp.check_mlu_backend()
            os.environ["FLAGGEMS_VLLM_CPP_BACKEND"] = "mlu"
            setup_cpp.check_mlu_backend()
            self.assertEqual(os.environ["FLAGGEMS_BACKEND"], "other")

    def test_triton_parse(self):
        self.assertFalse(setup_cpp.triton_ge_3p5("3.4.0+mlu2.1.1"))
        self.assertTrue(setup_cpp.triton_ge_3p5("3.5.0-flagtree"))
        self.assertTrue(setup_cpp.triton_ge_3p5("3.6.1"))
        with self.assertRaisesRegex(RuntimeError, "Cannot parse Triton version"):
            setup_cpp.triton_ge_3p5("invalid")

    def test_incomplete_native_wheel(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, {}, clear=True):
                root = Path(folder) / "flag_gems"
                with patch.object(metadata, "distribution") as lookup:
                    lookup.return_value.locate_file.return_value = root
                    lookup.return_value.version = "1.2.3+local1"
                    with self.assertRaisesRegex(RuntimeError, "backend_utils.h"):
                        setup_cpp.native_package()
                    lookup.assert_called_once_with("flag-gems-cpp-mlu")

                    header = root / "include/flag_gems/backend_utils.h"
                    header.parent.mkdir(parents=True, exist_ok=True)
                    header.touch()
                    with self.assertRaisesRegex(RuntimeError, "libtriton_jit.so"):
                        setup_cpp.native_package()

                    _populate_jit_tree(root)
                    with self.assertRaisesRegex(RuntimeError, "mlu_backend.h"):
                        setup_cpp.native_package()

                    (root / "include/triton_jit/backends").mkdir()
                    (root / "include/triton_jit/backends/mlu_backend.h").touch()
                    self.assertEqual(
                        setup_cpp.native_package(),
                        (root.resolve(), "flag-gems-cpp-mlu==1.2.3+local1"),
                    )

    def test_missing_bundled_fmt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "include/flag_gems").mkdir(parents=True)
            (root / "include/flag_gems/backend_utils.h").touch()
            _populate_jit_tree(root, with_fmt=False)
            with patch.object(metadata, "distribution") as lookup:
                lookup.return_value.locate_file.return_value = root
                with self.assertRaisesRegex(RuntimeError, "include/fmt/core.h"):
                    setup_cpp.native_package()

    def test_reject_wrong_stream(self):
        smoke.check_stream(17, 17)
        with self.assertRaisesRegex(RuntimeError, "Stream mismatch"):
            smoke.check_stream(17, 0)

    def test_preload_compatibility(self):
        native = types.SimpleNamespace(version="5.4.0.dev0+mlu472")
        versions = {"torch": "2.11.0+cpu", "flaggems-vllm": "0.3.0.dev1"}
        info = {
            "backend": "MLU",
            "torch": versions["torch"],
            "flaggems_vllm": versions["flaggems-vllm"],
            "native": f"flag-gems-cpp-mlu=={native.version}",
            "cxx11_abi": 1,
        }
        with patch.object(smoke, "version", side_effect=versions.__getitem__):
            smoke.check_build(info, native, 1)
            with self.assertRaisesRegex(RuntimeError, "cxx11_abi mismatch"):
                smoke.check_build(info, native, 0)
            for key in ("backend", "torch", "native", "flaggems_vllm"):
                with self.subTest(key=key), self.assertRaisesRegex(
                    RuntimeError, f"{key} mismatch"
                ):
                    smoke.check_build({**info, key: "other"}, native, 1)

    def test_missing_sdk_and_plugin(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "NEUWARE_HOME"):
                setup_cpp.resolve_build_paths(Path("."))
            os.environ["NEUWARE_HOME"] = "/neuware"
            with patch.object(setup_cpp, "find_spec", return_value=None) as lookup:
                with self.assertRaisesRegex(RuntimeError, "torch_mlu"):
                    setup_cpp.resolve_build_paths(Path("."))
                lookup.assert_called_once_with("torch_mlu")

    def test_mlu_build_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve() / "flag_gems"
            sdk = root.parent / "neuware"
            plugin = root.parent / "torch_mlu"
            nested = plugin / "csrc/include/torch_mlu"
            for directory in (
                root / "include",
                root / "lib",
                sdk / "include",
                sdk / "lib",
                nested,
                plugin / "csrc/lib",
            ):
                directory.mkdir(parents=True)
            spec = types.SimpleNamespace(origin=str(plugin / "__init__.py"))
            with patch.dict(
                os.environ, {"NEUWARE_HOME": str(sdk)}, clear=True
            ), patch.object(setup_cpp, "find_spec", return_value=spec):
                _, includes, libraries, rpath = setup_cpp.resolve_build_paths(root)
                self.assertIn(nested, includes)
                self.assertIn(sdk / "lib", libraries)
                self.assertIn(plugin / "csrc/lib", libraries)
                self.assertEqual(rpath, "$ORIGIN/../flag_gems/lib")
                (sdk / "lib64").mkdir()
                self.assertIn(sdk / "lib64", setup_cpp.resolve_build_paths(root)[2])
