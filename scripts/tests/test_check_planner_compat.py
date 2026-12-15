#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Ambiq <opensource@ambiq.com>
# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""Tests for scripts/check_planner_compat.py: the comparison, the skip rules and the allowlist, on fake answers.

The real planners only ever agree on a healthy tree, so a gate tested only against them could not show it still
fails. The versions below are fixture content and must not be updated when the repository releases.
Run with: python3 scripts/tests/test_check_planner_compat.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("check_planner_compat", REPO / "scripts" / "check_planner_compat.py")
compat = importlib.util.module_from_spec(SPEC)
sys.modules["check_planner_compat"] = compat
SPEC.loader.exec_module(compat)


def plan(kernel="arm_k", route=None, ctx_role="scratch", ctx_bytes=64, prepared_bytes=0):
    return {"plan": {"kernel": kernel, "route": route, "ctx_role": ctx_role, "ctx_bytes": ctx_bytes,
                     "prepared_bytes": prepared_bytes}}


def buffer(name, lifetime="call", align=4, optional=False, fmt=None, query="arm_q"):
    return {"name": name, "param": None, "lifetime": lifetime, "align": align, "optional": optional, "format": fmt,
            "size_query": {"symbol": query, "args": {"input_dims": "input_dims"}}}


def impl(impl_id, entry="arm_k", buffers=(), op="depthwise_conv", routed_by="direct"):
    return {"id": impl_id, "op": op, "entry": entry, "routed_by": routed_by, "buffers": list(buffers)}


class CompareAnswerTest(unittest.TestCase):
    def test_growth_fails_and_shrink_passes(self):
        self.assertEqual(compat.compare_answer(plan(ctx_bytes=64), plan(ctx_bytes=68)), (["ctx bytes grew"], []))
        self.assertEqual(compat.compare_answer(plan(ctx_bytes=64), plan(ctx_bytes=32)), ([], ["ctx bytes shrank"]))
        self.assertEqual(compat.compare_answer({"bytes": 8}, {"bytes": 9}), (["buffer bytes grew"], []))
        self.assertEqual(compat.compare_answer({"bytes": 8}, {"bytes": 4}), ([], ["buffer bytes shrank"]))
        self.assertEqual(compat.compare_answer(plan(), plan()), ([], []))

    def test_refusing_an_accepted_layer_fails(self):
        self.assertEqual(compat.compare_answer(plan(), {"refused": "range"}), (["refused"], []))
        self.assertEqual(compat.compare_answer({"bytes": 8}, {"error": "ContractError: gone"}), (["refused"], []))

    def test_newly_accepted_layer_passes(self):
        self.assertEqual(compat.compare_answer({"refused": "unsupported"}, plan()), ([], ["newly accepted"]))
        self.assertEqual(compat.compare_answer({"refused": "range"}, {"refused": "shape"}), ([], []))

    def test_kernel_or_route_change_fails(self):
        self.assertEqual(compat.compare_answer(plan(kernel="arm_a"), plan(kernel="arm_b")), (["kernel changed"], []))
        self.assertEqual(compat.compare_answer(plan(route="w:a"), plan(route="w:b")), (["kernel changed"], []))

    def test_ctx_role_may_only_relax_to_none(self):
        self.assertEqual(compat.compare_answer(plan(ctx_role="scratch"), plan(ctx_role="kernel_sums")),
                         (["ctx role changed"], []))
        self.assertEqual(compat.compare_answer(plan(ctx_role="none", ctx_bytes=0), plan(ctx_role="scratch",
                                                                                      ctx_bytes=0)),
                         (["ctx role changed"], []))
        self.assertEqual(compat.compare_answer(plan(ctx_role="scratch", ctx_bytes=0),
                                               plan(ctx_role="none", ctx_bytes=0)), ([], []))

    def test_prepared_data_must_not_change(self):
        self.assertEqual(compat.compare_answer(plan(prepared_bytes=64), plan(prepared_bytes=48)),
                         (["prepared bytes changed"], []))
        self.assertEqual(compat.compare_answer({"bytes": 64}, {"bytes": 48}, layout=True),
                         (["packed size changed"], []))
        self.assertEqual(compat.compare_answer({"output": "00ff"}, {"output": "00fe"}), (["output changed"], []))
        self.assertEqual(compat.compare_answer({"output": [1, 2]}, {"output": [1, 2]}), ([], []))


class CompareAnswersTest(unittest.TestCase):
    def test_findings_carry_toolchain_target_and_both_answers(self):
        corpus = [{"id": "q0", "call": "pool_s8", "targeted": True, "args": {}},
                  {"id": "q1", "call": "buffer_bytes", "targeted": True,
                   "args": {"implementation": "fc", "buffer": "packed"}},
                  {"id": "q2", "call": "vector_sum_s8", "targeted": False, "args": {}}]
        old = {"-": [None, None, {"output": [1]}], "mve/av0/sr0": [plan(ctx_bytes=8), {"bytes": 16}, None]}
        new = {"-": [None, None, {"output": [1]}], "mve/av0/sr0": [plan(ctx_bytes=12), {"bytes": 12}, None]}
        report = compat.Report()
        compat.compare_answers(corpus, "gcc", old, new, {("fc", "packed")}, report)
        self.assertEqual([(f.kind, f.toolchain, f.target, f.query) for f in report.violations],
                         [("ctx bytes grew", "gcc", "mve/av0/sr0", "q0"),
                          ("packed size changed", "gcc", "mve/av0/sr0", "q1")])
        self.assertIn("8 B", report.violations[0].old)
        self.assertIn("12 B", report.violations[0].new)
        self.assertEqual(report.improvements, [])


class CompareManifestsTest(unittest.TestCase):
    def check(self, old, new):
        report = compat.Report()
        compat.compare_manifests({"implementations": old}, {"implementations": new}, report)
        return sorted(f.kind for f in report.violations), sorted(f.kind for f in report.improvements)

    def test_unchanged_and_additions_pass(self):
        base = [impl("a", buffers=[buffer("ctx")])]
        self.assertEqual(self.check(base, base), ([], []))
        grown = [impl("a", buffers=[buffer("ctx"), buffer("extra", optional=True)]), impl("b")]
        self.assertEqual(self.check(base, grown), ([], ["new implementation"]))

    def test_stricter_buffers_fail(self):
        old = [impl("a", buffers=[buffer("ctx", align=4, optional=True, fmt="packed/1")])]
        new = [impl("a", entry="arm_z", buffers=[buffer("ctx", lifetime="prepared", align=8, fmt="packed/2"),
                                                 buffer("extra")])]
        self.assertEqual(self.check(old, new)[0],
                         ["buffer alignment grew", "buffer became required", "buffer format changed",
                          "buffer lifetime changed", "entry changed", "required buffer added"])

    def test_removed_implementation_fails(self):
        self.assertEqual(self.check([impl("a"), impl("b")], [impl("a")]), (["implementation removed"], []))


class VersionTest(unittest.TestCase):
    def test_previous_releases_start_at_the_first_wheel(self):
        tags = [(3, 9, 0), (3, 10, 0), (3, 10, 1), (3, 11, 0), (3, 12, 0)]
        first = (3, 10, 0)
        self.assertEqual(compat.previous_releases((3, 11, 0), tags, first), [(3, 11, 0), (3, 10, 1), (3, 10, 0)])
        self.assertEqual(compat.previous_releases((3, 9, 0), tags, first), [])

    def test_major_bump_skips(self):
        self.assertIn("new major version", compat.skip_reason((4, 0, 0), (3, 12, 0), []))
        self.assertIsNone(compat.skip_reason((3, 13, 0), (3, 12, 0), []))
        self.assertIsNone(compat.skip_reason((3, 12, 0), (3, 12, 0), ["feat: add a kernel"]))

    def test_pending_breaking_change_skips(self):
        reason = compat.skip_reason((3, 12, 0), (3, 12, 0), ["feat: add a kernel", "fix(planner)!: refuse a layer"])
        self.assertIn("breaking change is pending", reason)
        self.assertIn("refuse a layer", reason)

    def test_stamped_same_major_release_is_enforced_despite_markers(self):
        # A release PR (or --current) already names the version: it wins over a breaking marker.
        self.assertIsNone(compat.skip_reason((3, 13, 0), (3, 12, 0), ["fix!: refuse a layer"]))
        self.assertIsNone(compat.skip_reason((3, 13, 0), (3, 12, 0),
                                             ["fix!: refuse a layer", "chore: pin\n\nRelease-As: 3.13.0"]))

    def test_release_as_decides_the_next_version(self):
        breaking_then_pin = ["fix!: refuse a layer", "chore: pin\n\nRelease-As: 3.13.0"]
        self.assertIsNone(compat.skip_reason((3, 12, 0), (3, 12, 0), breaking_then_pin))
        self.assertIn("Release-As", compat.skip_reason((3, 12, 0), (3, 12, 0), ["chore: x\n\nRelease-As: 4.0.0"]))

    def test_parse_version(self):
        self.assertEqual(compat.parse_version("v3.10.0"), (3, 10, 0))
        with self.assertRaises(ValueError):
            compat.parse_version("3.10")


class ReleasePleaseParityTest(unittest.TestCase):
    """Expected answers follow release-please 17.12.0's src/commit.ts and @conventional-commits/parser 0.4.1."""

    CASES = [
        ("feat!: drop a route", True),
        ("Feat!: drop a route", True),  # any type, any case
        ("fix(planner)!: refuse a layer", True),
        ("feat!:", False),  # no subject: the note text is empty
        ("feat: x\n\nBREAKING CHANGE: the ctx grows", True),
        ("feat: x\n\nBREAKING-CHANGE: the ctx grows", True),
        ("feat: x\n\nBREAKING CHANGE:", False),  # an empty footer value
        ("feat!: x\n\nBREAKING CHANGE:", False),  # the empty footer overwrites the header's note
        ("feat: x\n\nBREAKING CHANGE:\n  continued on the next line", True),
        ("feat: x\n\nbreaking change: lower case is body text", False),
        ("feat: x\n\nFirst paragraph.\n\nSecond paragraph.\n\nBREAKING CHANGE: y", True),
        ("feat: x\n\nFirst paragraph.\nBREAKING CHANGE: y\nmore text", True),  # a footer-shaped body line
        ("docs: y\n\n* feat!: z", False),  # a squash merge's commit list
        ("docs: y\n\nfeat!: z", True),  # a footer that reads as a breaking commit
        ("docs: y\n\nsee BREAKING-CHANGE: z", True),  # matched anywhere in the body
        ("Merge pull request #1 from a/b\n\nBREAKING CHANGE: z", False),  # not a conventional commit at all
        ("chore: deps\n\nfix: a\n\nBREAKING CHANGE: b", True),  # split into two commits
        ("feat: x\r\n\r\nBREAKING CHANGE: crlf", True),
    ]

    def test_breaking(self):
        for message, expected in self.CASES:
            with self.subTest(message=message):
                commits = compat.conventional_commits(message)
                self.assertEqual(any(c["breaking"] for c in commits), expected)

    def test_release_as(self):
        self.assertEqual(compat.next_release(["chore: pin\n\nRelease-As: 3.13.0"]), ("3.13.0", []))
        self.assertEqual(compat.next_release(["chore: pin\n\nrelease-as: 3.13.0"]), ("3.13.0", []))
        self.assertEqual(compat.next_release(["fix!: a", "feat: b"]), (None, ["fix: a"]))


class FailClosedTest(unittest.TestCase):
    def test_missing_previous_wheel_fails(self):
        def no_wheel(version, dest):
            raise compat.subprocess.CalledProcessError(1, ["pip", "download"])

        saved = compat.fetch_wheel, compat.commit_messages_since
        compat.fetch_wheel, compat.commit_messages_since = no_wheel, lambda repo, version: []
        self.addCleanup(setattr, compat, "fetch_wheel", saved[0])
        self.addCleanup(setattr, compat, "commit_messages_since", saved[1])
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(compat.main(["--previous", "3.12.0", "--current", "3.12.0"]), 2)
        self.assertIn("cannot get", err.getvalue())


class CompareApiTest(unittest.TestCase):
    @staticmethod
    def api(params, members=("int32_t w", "int32_t h"), guards=()):
        function = {"name": "arm_k", "returns": "arm_cmsis_nn_status", "guards": list(guards),
                    "params": [{"name": n, "type": t, "direction": d} for n, t, d in params]}
        return {"functions": {"arm_k": function}, "structs": {"cmsis_nn_tile": list(members)}}

    def check(self, old, new):
        report = compat.Report()
        compat.compare_api(old, new, {"arm_k"}, report)
        return sorted(f.kind for f in report.violations)

    BASE = [("input_offset", "const int32_t", "in"), ("output_offset", "const int32_t", "in"),
            ("stride", "const cmsis_nn_tile *", "in"), ("output", "int8_t *", "out")]

    def test_unchanged_passes(self):
        self.assertEqual(self.check(self.api(self.BASE), self.api(self.BASE)), [])

    def test_reordered_same_typed_parameters_fail(self):
        swapped = [self.BASE[1], self.BASE[0], *self.BASE[2:]]
        self.assertEqual(self.check(self.api(self.BASE), self.api(swapped)), ["signature changed"])

    def test_changed_types_count_direction_guards_and_structs_fail(self):
        self.assertEqual(self.check(self.api(self.BASE), self.api(self.BASE[:-1])), ["signature changed"])
        retyped = [("input_offset", "const int16_t", "in"), *self.BASE[1:]]
        self.assertEqual(self.check(self.api(self.BASE), self.api(retyped)), ["signature changed"])
        written = [*self.BASE[:2], ("stride", "const cmsis_nn_tile *", "in,out"), self.BASE[3]]
        self.assertEqual(self.check(self.api(self.BASE), self.api(written)), ["parameter becomes written"])
        self.assertEqual(self.check(self.api(self.BASE), self.api(self.BASE, guards=["ARM_MATH_MVEI"])),
                         ["guards changed"])
        self.assertEqual(self.check(self.api(self.BASE), self.api(self.BASE, members=("int32_t h", "int32_t w"))),
                         ["struct changed"])
        self.assertEqual(self.check(self.api(self.BASE), {"functions": {}, "structs": {}}), ["function removed"])

    def test_parse_structs(self):
        text = "/* c */ typedef struct\n{\n    int32_t w; /**< W */\n    union { int a; int b; } u;\n} cmsis_nn_x;"
        self.assertEqual(compat.parse_structs(text), {"cmsis_nn_x": ["int32_t w", "union { int a", "int b",
                                                                      "} u"]})

    def test_real_tree_against_itself(self):
        api = compat.read_api(REPO)
        manifest = json.loads((REPO / compat.MANIFEST_RELPATH).read_text(encoding="utf-8"))
        symbols = compat.planned_symbols(manifest)
        self.assertTrue(symbols <= set(api["functions"]))
        self.assertIn("cmsis_nn_dw_conv_params", api["structs"])
        report = compat.Report()
        compat.compare_api(api, api, symbols, report)
        self.assertEqual(report.violations, [])


class AllowlistTest(unittest.TestCase):
    def write(self, entries):
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        with handle:
            json.dump({"entries": entries}, handle)
        self.addCleanup(Path(handle.name).unlink)
        return Path(handle.name)

    def test_entry_allows_only_the_refusal_it_names(self):
        entry = {"query": "q0", "toolchain": "gcc", "reason": "the kernel's output never matched for C > 2048",
                 "reference": "#123"}
        entries = compat.load_allowlist(self.write([entry]))
        report = compat.Report(violations=[
            compat.Finding("refused", "gcc", "mve/av0/sr0", "q0", "plan", "refused (range)"),
            compat.Finding("refused", "armclang", "mve/av0/sr0", "q0", "plan", "refused (range)"),
            compat.Finding("ctx bytes grew", "gcc", "mve/av0/sr0", "q0", "8", "12")])
        compat.apply_allowlist(report, entries)
        self.assertEqual([(f.kind, f.toolchain) for f in report.violations],
                         [("refused", "armclang"), ("ctx bytes grew", "gcc")])
        self.assertEqual([f.toolchain for f, _ in report.allowed], ["gcc"])
        self.assertEqual(report.unused_allowlist, [])

    def test_unused_entry_is_reported(self):
        entry = {"query": "q9", "reason": "the kernel's output never matched", "reference":
                 "https://github.com/AmbiqAI/ns-cmsis-nn/issues/1"}
        report = compat.Report()
        compat.apply_allowlist(report, compat.load_allowlist(self.write([entry])))
        self.assertEqual(report.unused_allowlist, [entry])

    def test_entry_needs_reason_and_reference(self):
        for entry in ({"query": "q0", "reason": "never matched the reference"},
                      {"query": "q0", "reason": "never matched the reference", "reference": "issue 12"},
                      {"query": "q0", "reason": "", "reference": "#12"},
                      {"query": "q0", "reason": "never matched the reference", "reference": "#12", "target": "m55"}):
            with self.assertRaises(ValueError):
                compat.load_allowlist(self.write([entry]))

    def test_committed_allowlist_loads(self):
        compat.load_allowlist(compat.ALLOWLIST)


class CorpusTest(unittest.TestCase):
    def manifest(self):
        return json.loads((REPO / compat.MANIFEST_RELPATH).read_text(encoding="utf-8"))

    def test_targets_are_every_valid_combination(self):
        names = [compat.target_name(t) for t in compat.targets()]
        self.assertEqual(names, ["scalar/av0/sr0", "scalar/av0/sr1", "dsp/av0/sr0", "dsp/av0/sr1", "mve/av0/sr0",
                                 "mve/av0/sr1", "mve/av1/sr0", "mve/av1/sr1"])

    def test_corpus_is_deterministic_and_covers_every_call(self):
        first, second = compat.build_corpus(self.manifest()), compat.build_corpus(self.manifest())
        self.assertEqual(first, second)
        self.assertEqual(len({q["id"] for q in first}), len(first))
        calls = {q["call"] for q in first}
        self.assertEqual(calls, {"depthwise_conv_wrapper_s8", "depthwise_conv_s8_opt", "depthwise_conv_s8_entry",
                                 "fully_connected_wrapper_s8", "fully_connected_s8_entry",
                                 "fully_connected_per_channel_packed_s8", "pool_s8", "buffer_bytes",
                                 "pack_fully_connected_per_channel_packed_s8", "vector_sum_s8"})
        entries = {q["args"]["implementation"] for q in first if q["call"] == "depthwise_conv_s8_entry"}
        self.assertEqual(entries, {i["id"] for i in self.manifest()["implementations"]
                                   if i["op"] == "depthwise_conv"})
        queried = {(q["args"]["implementation"], q["args"]["buffer"]) for q in first if q["call"] == "buffer_bytes"}
        self.assertEqual(queried, {(i["id"], b["name"]) for i in self.manifest()["implementations"]
                                   for b in i["buffers"] if b["size_query"] is not None})

    def test_corpus_has_output_sizes_apart_from_the_window_arithmetic(self):
        layers = compat.depthwise_layers()
        self.assertIn({"input_dims": [1, 3, 2, 1], "filter_dims": [1, 3, 3, 1], "output_dims": [1, 1, 2, 1],
                       "ch_mult": 1, "stride": [1, 1], "padding": [1, 0], "dilation": [1, 1]}, layers)
        # the 3x3 kernel's limit, (out_w - 1) * stride_w - pad_w + 1 >= in_w, on both sides
        sides = {(dw["output_dims"][2] - 1) * dw["stride"][1] - dw["padding"][1] + 1 >= dw["input_dims"][2]
                 for dw in layers if dw["filter_dims"][1:3] == [3, 3]}
        self.assertEqual(sides, {False, True})
        pools = compat.pool_layers()
        self.assertTrue(any(p["output_dims"][2] > compat._out(p["input_dims"][2], p["kernel_hw"][1],
                                                              p["stride"][1], p["padding"][1], 1) for p in pools))

    def test_ask_calls_the_planner_method_the_query_names(self):
        calls = []

        class FakePlan:
            kernel, route, ctx_role, ctx_bytes, prepared_bytes = "arm_k", None, "none", 0, 0

        class FakePlanner:
            def __getattr__(self, name):
                return lambda *args, **kwargs: calls.append((name, args, kwargs)) or FakePlan()

        query = {"call": "depthwise_conv_s8_entry", "args": {"implementation": "dw", "ch_mult": 1}}
        answer = compat._ask(FakePlanner(), lambda **t: t, query, {"isa": "dsp"})
        self.assertEqual(calls, [("depthwise_conv_s8_entry", ({"isa": "dsp"}, "dw"), {"ch_mult": 1})])
        self.assertEqual(answer["plan"]["kernel"], "arm_k")


if __name__ == "__main__":
    unittest.main()
