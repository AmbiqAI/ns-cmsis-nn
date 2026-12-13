#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright 2026 Ambiq <opensource@ambiq.com>
# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
#
# Tests for scripts/check_pdsc_capability_headers.py: a heliaCORE component whose public header has a comment naming
# a header of Include/Internal/, in any comment style and by its path or its bare file name, must declare that header
# and every header it includes, or a consumer compiled against the component's declared files fails; a capability
# macro the comment sits above must be defined in the configuration compiled. Runs the check against a small synthetic
# tree with the host C compiler ($CC, else cc), and against this repository.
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

# A second inline header beside foo.h, for the cases that advertise one more.
PLANTED = "Include/Internal/planted.h"
PLANTED_BODY = "static inline int pub_planted(void) { return 2; }\n"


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
            self._write(rel, text)
        self.mod = _load_module()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def _append_to_pub(self, text: str) -> None:
        self._write("Include/pub.h", TREE["Include/pub.h"] + text)

    def _pdsc(self, *components: str) -> None:
        (self.root / "test.pdsc").write_text("<package><components>" + "".join(components) + "</components></package>")

    def _run(self) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = self.mod.main(["--root", str(self.root), "--cc", CC])
        return status, out.getvalue()

    def _planted_left_out_of_prebuilt(self, rel: str, comment_and_define: str) -> tuple[int, str]:
        """Plants an inline header at `rel` that Source declares and Prebuilt does not, advertised by
        `comment_and_define` in pub.h, and runs the check."""
        self._write(rel, PLANTED_BODY)
        self._append_to_pub(comment_and_define)
        self._pdsc(_component("Source", ALL_HEADERS + [rel]), _component("Prebuilt", ALL_HEADERS))
        return self._run()

    def test_comments_naming_an_internal_header_are_found(self) -> None:
        self.assertEqual(
            [("Include/pub.h", 1, "ARM_NN_HAS_FOO", "Internal/foo.h")],
            [(m.public, m.line, m.macro, m.header) for m in self.mod.mentions(self.root)],
        )

    def test_component_declaring_every_header_passes_and_counts_what_it_compiled(self) -> None:
        self._pdsc(_component("Source", ALL_HEADERS), _component("Prebuilt", ALL_HEADERS))
        status, out = self._run()
        self.assertEqual(0, status, out)
        self.assertIn("OK: component Cvariant='Source': compiled 1 consumer of its 1 advertised inline header", out)
        self.assertIn("OK: component Cvariant='Prebuilt': compiled 1 consumer of its 1 advertised inline header", out)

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

    def test_header_advertised_in_a_plain_block_comment_left_out_fails(self) -> None:
        status, out = self._planted_left_out_of_prebuilt(
            PLANTED, "/* pub_planted, the body of Internal/planted.h, is available. */\n#define ARM_NN_HAS_PLANTED 1\n"
        )
        self.assertEqual(1, status, out)
        self.assertIn("OK: component Cvariant='Source'", out)
        self.assertIn(
            "FAIL: component Cvariant='Prebuilt' defines ARM_NN_HAS_PLANTED, which advertises Internal/planted.h", out
        )

    def test_header_advertised_in_line_comments_left_out_fails(self) -> None:
        status, out = self._planted_left_out_of_prebuilt(
            PLANTED, "// pub_planted, the body of\n// Internal/planted.h, is available.\n#define ARM_NN_HAS_PLANTED 1\n"
        )
        self.assertEqual(1, status, out)
        self.assertIn(
            "FAIL: component Cvariant='Prebuilt' defines ARM_NN_HAS_PLANTED, which advertises Internal/planted.h", out
        )

    def test_header_named_by_its_bare_file_name_left_out_fails(self) -> None:
        status, out = self._planted_left_out_of_prebuilt(
            PLANTED, "/** pub_planted, the inline body of planted.h, is available. */\n#define ARM_NN_HAS_PLANTED 1\n"
        )
        self.assertEqual(1, status, out)
        self.assertIn(
            "FAIL: component Cvariant='Prebuilt' defines ARM_NN_HAS_PLANTED, which advertises Internal/planted.h", out
        )

    def test_header_named_in_a_comment_above_no_macro_left_out_fails(self) -> None:
        status, out = self._planted_left_out_of_prebuilt(
            PLANTED, "/**\n * @brief pub_entry. Its body is pub_planted, Internal/planted.h.\n */\nint pub_entry(void);\n"
        )
        self.assertEqual(1, status, out)
        self.assertIn("FAIL: component Cvariant='Prebuilt' declares Include/pub.h, whose comment at line 6 names "
                      "Internal/planted.h", out)

    def test_header_in_a_subdirectory_with_a_hyphen_left_out_fails(self) -> None:
        status, out = self._planted_left_out_of_prebuilt(
            "Include/Internal/sub/planted-body.h",
            "/** The body is in Internal/sub/planted-body.h. */\n#ifndef ARM_NN_HAS_PLANTED\n"
            "#define ARM_NN_HAS_PLANTED 1\n#endif\n",
        )
        self.assertEqual(1, status, out)
        self.assertIn("defines ARM_NN_HAS_PLANTED, which advertises Internal/sub/planted-body.h", out)

    def test_macro_defined_under_a_condition_the_consumer_does_not_meet_fails(self) -> None:
        guarded = "#if defined(PUB_NEVER_DEFINED)\n#define ARM_NN_HAS_FOO 1\n#endif\n"
        self._write("Include/pub.h", TREE["Include/pub.h"].replace("#define ARM_NN_HAS_FOO 1\n", guarded))
        self._pdsc(_component("Source", ALL_HEADERS))
        status, out = self._run()
        self.assertEqual(1, status, out)
        self.assertIn("FAIL: component Cvariant='Source' defines ARM_NN_HAS_FOO, which advertises Internal/foo.h", out)
        self.assertIn("ARM_NN_HAS_FOO is not defined in the configuration compiled", out)

    def test_component_without_the_public_header_advertises_nothing(self) -> None:
        self._pdsc(_component("Source", ALL_HEADERS), _component("Docs", []))
        status, out = self._run()
        self.assertEqual(0, status, out)
        self.assertIn("Cvariant='Docs' declares no public header that advertises an inline header", out)

    def test_no_comment_naming_a_header_fails(self) -> None:
        self._write("Include/pub.h", "/** A capability with no inline header. */\n#define ARM_NN_HAS_BAR 1\n")
        self._pdsc(_component("Source", ALL_HEADERS))
        status, out = self._run()
        self.assertEqual(1, status, out)
        self.assertIn("nothing was checked", out)

    def test_macro_naming_a_missing_header_fails(self) -> None:
        self._write("Include/pub.h", "/** See Internal/gone.h. */\n#define ARM_NN_HAS_GONE 1\n")
        self._pdsc(_component("Source", ["Include/pub.h"]))
        status, out = self._run()
        self.assertEqual(1, status, out)
        self.assertIn("ARM_NN_HAS_GONE names Internal/gone.h, which is not in Include/", out)

    def test_comment_naming_a_missing_internal_path_fails(self) -> None:
        self._append_to_pub("// The old body was in Internal/sub/gone-body.h.\nint pub_entry(void);\n")
        self._pdsc(_component("Source", ALL_HEADERS))
        status, out = self._run()
        self.assertEqual(1, status, out)
        self.assertIn("FAIL: a comment of Include/pub.h names Internal/sub/gone-body.h, which is not in Include/", out)

    def test_headers_named_in_code_or_strings_are_not_mentions(self) -> None:
        self._write(PLANTED, PLANTED_BODY)
        self._append_to_pub('#include "Internal/planted.h"\nstatic const char *pub_name = "Internal/gone.h";\n')
        self.assertEqual(["Internal/foo.h"], [m.header for m in self.mod.mentions(self.root)])

    def test_this_repository_advertises_inline_headers(self) -> None:
        found = self.mod.mentions(SCRIPT_PATH.parents[1])
        self.assertTrue(found)
        self.assertTrue(all(m.header.startswith("Internal/") for m in found))


if __name__ == "__main__":
    unittest.main()
