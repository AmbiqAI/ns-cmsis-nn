#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright 2026 Ambiq <opensource@ambiq.com>
# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
#
# Tests for scripts/check_pdsc_capability_headers.py: a heliaCORE component whose public header defines a capability
# macro that names an inline header must declare that header and every header it includes, or a consumer compiled
# against the component's declared files fails. Runs the check against a small synthetic tree with the host C
# compiler ($CC, else cc), and against this repository.
#
# Run with: python3 scripts/tests/test_check_pdsc_capability_headers.py
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "check_pdsc_capability_headers.py"
CC = os.environ.get("CC", "cc")

COMPONENT = 'Cclass="Machine Learning" Cgroup="NN Lib" Csub="heliaCORE" Cvendor="Ambiq"'

TREE = {
    "Include/pub.h": (
        "/** pub_foo, the inline body of Internal/foo.h, is available. */\n"
        "#define ARM_NN_HAS_FOO 1\n"
        "/** A capability with no inline header. */\n"
        "#define ARM_NN_HAS_BAR 1\n"
    ),
    "Include/Internal/foo.h": '#include "Internal/dep.h"\nstatic inline int pub_foo(void) { return pub_dep(); }\n',
    "Include/Internal/dep.h": "static inline int pub_dep(void) { return 1; }\n",
}

ALL_HEADERS = ["Include/pub.h", "Include/Internal/foo.h", "Include/Internal/dep.h"]


def _load_module():
    spec = importlib.util.spec_from_file_location("check_pdsc_capability_headers_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _component(variant: str, headers: list[str]) -> str:
    files = '<file category="include" name="./"/>'
    files += "".join(f'<file category="header" name="{h}"/>' for h in headers)
    return f"<component {COMPONENT} Cvariant=\"{variant}\"><files>{files}</files></component>"


class CheckCapabilityHeaders(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        for rel, text in TREE.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        self.mod = _load_module()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _pdsc(self, *components: str) -> None:
        (self.root / "test.pdsc").write_text("<package><components>" + "".join(components) + "</components></package>")

    def _run(self) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = self.mod.main(["--root", str(self.root), "--cc", CC])
        return status, out.getvalue()

    def test_macros_with_a_header_in_their_comment_are_found(self) -> None:
        self.assertEqual(
            [("Include/pub.h", "ARM_NN_HAS_FOO", ["Internal/foo.h"])], self.mod.capability_headers(self.root)
        )

    def test_component_declaring_every_header_passes(self) -> None:
        self._pdsc(_component("Source", ALL_HEADERS))
        status, out = self._run()
        self.assertEqual(0, status, out)
        self.assertIn("OK: component Cvariant='Source'", out)

    def test_advertised_header_left_out_fails(self) -> None:
        self._pdsc(_component("Source", ALL_HEADERS), _component("Prebuilt", ["Include/pub.h"]))
        status, out = self._run()
        self.assertEqual(1, status, out)
        self.assertIn("OK: component Cvariant='Source'", out)
        self.assertIn("FAIL: component Cvariant='Prebuilt' defines ARM_NN_HAS_FOO, which advertises Internal/foo.h", out)

    def test_header_the_advertised_one_includes_left_out_fails(self) -> None:
        self._pdsc(_component("Prebuilt", ["Include/pub.h", "Include/Internal/foo.h"]))
        status, out = self._run()
        self.assertEqual(1, status, out)
        self.assertIn("Internal/dep.h", out)

    def test_component_without_the_public_header_advertises_nothing(self) -> None:
        self._pdsc(_component("Source", ALL_HEADERS), _component("Docs", []))
        status, out = self._run()
        self.assertEqual(0, status, out)
        self.assertIn("Cvariant='Docs' declares no public header with a capability macro", out)

    def test_no_macro_naming_a_header_fails(self) -> None:
        (self.root / "Include/pub.h").write_text("#define ARM_NN_HAS_BAR 1\n")
        self._pdsc(_component("Source", ALL_HEADERS))
        status, out = self._run()
        self.assertEqual(1, status, out)
        self.assertIn("nothing was checked", out)

    def test_macro_naming_a_missing_header_fails(self) -> None:
        (self.root / "Include/pub.h").write_text("/** See Internal/gone.h. */\n#define ARM_NN_HAS_GONE 1\n")
        self._pdsc(_component("Source", ["Include/pub.h"]))
        status, out = self._run()
        self.assertEqual(1, status, out)
        self.assertIn("ARM_NN_HAS_GONE names Internal/gone.h, which is not in Include/", out)

    def test_this_repository_advertises_inline_headers(self) -> None:
        found = self.mod.capability_headers(SCRIPT_PATH.parents[1])
        self.assertTrue(found)
        self.assertTrue(all(header.startswith("Internal/") for _, _, named in found for header in named))


if __name__ == "__main__":
    unittest.main()
