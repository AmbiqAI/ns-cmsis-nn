#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Ambiq <opensource@ambiq.com>
# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""Hold the checkout's host planner to the planner of the previous release.

docs/guides/releases.md ("Compatibility within a major version") promises that a minor or patch release keeps every
plan an earlier release made. This runs both planners over one fixed corpus of layers, for every valid target and
both toolchains, and fails on an answer the promise forbids. A major release (pending or made) skips the check.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
DISTRIBUTION = "ns-cmsis-nn-contracts"
# The first release that publishes a contracts wheel, and the first the promise covers.
FIRST_RELEASE = (7, 50, 0)
TOOLCHAINS = ("gcc", "armclang")
ALLOWLIST = REPO / "scripts" / "data" / "planner_compat_allowlist.json"
MANIFEST_RELPATH = Path("Tests") / "KernelContracts" / "kernel_implementations.json"
BUNDLE_RELPATH = Path("ns_cmsis_nn_contracts") / "_bundle"
NO_TARGET = "-"
REFERENCE_RE = re.compile(r"^(#[1-9]\d*|https://github\.com/[\w.-]+/[\w.-]+/(pull|issues)/[1-9]\d*)$")
BREAKING_SUBJECT_RE = re.compile(r"^[a-z]+(\([^)]*\))?!:")
BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:", re.M)

Version = tuple  # (major, minor, patch)


def parse_version(text: str) -> Version:
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", text.strip())
    if not match:
        raise ValueError(f"{text!r} is not a MAJOR.MINOR.PATCH version")
    return tuple(int(part) for part in match.groups())


def show(version: Version) -> str:
    return ".".join(map(str, version))


# --- Which release to compare against, and whether the promise applies -------------------------------------------


def manifest_version(repo: Path) -> Version:
    """The version .release-please-manifest.json records: the last release, or the one a release PR makes."""
    return parse_version(json.loads((repo / ".release-please-manifest.json").read_text(encoding="utf-8"))["."])


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def release_tags(repo: Path) -> list[Version]:
    versions = []
    for tag in git(repo, "tag", "--list", "v*").split():
        try:
            versions.append(parse_version(tag))
        except ValueError:
            continue
    return versions


def previous_releases(current: Version, tags: Iterable[Version]) -> list[Version]:
    """The tagged releases at or below ``current`` that have a contracts wheel, newest first."""
    return sorted({tag for tag in tags if FIRST_RELEASE <= tag <= current}, reverse=True)


def breaking_changes(messages: Iterable[str]) -> list[str]:
    """The subject of every message release-please reads as breaking: ``type!:`` or a BREAKING CHANGE footer."""
    found = []
    for message in messages:
        subject = message.strip().splitlines()[0] if message.strip() else ""
        if BREAKING_SUBJECT_RE.match(subject) or BREAKING_FOOTER_RE.search(message):
            found.append(subject)
    return found


def commit_messages_since(repo: Path, version: Version) -> list[str]:
    log = git(repo, "log", "--format=%B%x00", f"v{show(version)}..HEAD")
    return [message for message in log.split("\0") if message.strip()]


def skip_reason(current: Version, previous: Version, breaking: Sequence[str]) -> Optional[str]:
    """Why the promise does not bind this tree, or None when it does."""
    if current[0] > previous[0]:
        return f"{show(current)} is a new major version after {show(previous)}; a major release may break the promise"
    if breaking:
        return (f"a breaking change is pending, so the next release after {show(previous)} is a new major version: "
                + "; ".join(repr(subject) for subject in breaking))
    return None


# --- The corpus --------------------------------------------------------------------------------------------------


def targets() -> list[dict]:
    """Every valid build target: autovectorize applies to MVE only, single rounding to every ISA."""
    out = []
    for isa in ("scalar", "dsp", "mve"):
        for autovectorize in ((False, True) if isa == "mve" else (False,)):
            for single_rounding in (False, True):
                out.append({"isa": isa, "autovectorize": autovectorize, "single_rounding": single_rounding})
    return out


def target_name(target: Mapping[str, Any]) -> str:
    return f"{target['isa']}/av{int(target['autovectorize'])}/sr{int(target['single_rounding'])}"


def _out(size: int, kernel: int, stride: int, pad: int, dilation: int) -> int:
    return (size + 2 * pad - dilation * (kernel - 1) - 1) // stride + 1


def _dw_layer(n, h, w, cin, ch_mult, kernel, stride=(1, 1), pad=(0, 0), dilation=(1, 1)) -> Optional[dict]:
    oh = _out(h, kernel[0], stride[0], pad[0], dilation[0])
    ow = _out(w, kernel[1], stride[1], pad[1], dilation[1])
    if oh < 1 or ow < 1:
        return None
    cout = cin * ch_mult
    return {"input_dims": [n, h, w, cin], "filter_dims": [1, kernel[0], kernel[1], cout],
            "output_dims": [n, oh, ow, cout], "ch_mult": ch_mult, "stride": list(stride), "padding": list(pad),
            "dilation": list(dilation)}


def depthwise_layers() -> list[dict]:
    """A grid over the shapes the depthwise routes and gates test, plus the limits they test against."""
    layers = []
    for cin in (1, 3, 4, 8, 15, 16, 17, 64, 65, 2048, 2049):
        for kernel in ((3, 3), (5, 5), (1, 1), (3, 1), (1, 3)):
            for hw in ((3, 3), (8, 8), (7, 9), (16, 16)):
                for stride in ((1, 1), (2, 2), (1, 2)):
                    for pad in ((0, 0), (1, 1)):
                        layers.append(_dw_layer(1, *hw, cin, 1, kernel, stride, pad))
    for cin, ch_mult in ((1, 2), (1, 8), (1, 9), (1, 16), (3, 2), (8, 4), (16, 2), (16, 4)):
        for kernel in ((3, 3), (1, 1)):
            for hw in ((8, 8), (7, 9)):
                layers.append(_dw_layer(1, *hw, cin, ch_mult, kernel, (1, 1), (1, 1)))
    for cin in (1, 4, 16, 64):  # batch 2: the opt, planar and channelwise paths compute one batch
        for kernel in ((3, 3), (1, 1)):
            layers.append(_dw_layer(2, 8, 8, cin, 1, kernel, (1, 1), (1, 1)))
    for dilation in ((2, 2), (1, 2), (2, 1)):
        for cin in (1, 16, 64):
            layers.append(_dw_layer(1, 16, 16, cin, 1, (3, 3), (1, 1), (1, 1), dilation))
    for pad in ((2, 2), (0, 2), (2, 0)):
        layers.append(_dw_layer(1, 8, 8, 16, 1, (5, 5), (1, 1), pad))
    # The 3x3 entries' gate: rows of 3 and widths at 4096, output rows at DW3_NB (3), output area at 16.
    for w in (4096, 4097):
        layers.append(_dw_layer(1, 3, w, 16, 1, (3, 3), (1, 1), (1, 1)))
        layers.append(_dw_layer(1, w, 3, 16, 1, (3, 3), (1, 1), (1, 1)))
    for h, w in ((4, 8), (5, 8), (4, 4), (6, 6), (3, 6), (2, 16)):
        layers.append(_dw_layer(1, h, w, 64, 1, (3, 3), (1, 1), (0, 0)))
        layers.append(_dw_layer(1, h, w, 64, 1, (3, 3), (1, 1), (1, 1)))
    # uint16_t channel and tap counts, and a tensor past int32_t elements.
    for cin in (65535, 65536):
        layers.append(_dw_layer(1, 1, 1, cin, 1, (1, 1)))
    for kernel in ((255, 257), (256, 256)):
        layers.append(_dw_layer(1, *kernel, 1, 1, kernel))
    layers.append(_dw_layer(1, 46341, 46341, 1, 1, (1, 1)))
    return [layer for layer in layers if layer is not None]


def fully_connected_layers() -> list[dict]:
    """filter_dims is (accumulation depth, 1, 1, output depth), as the planner takes it."""
    layers = []
    for acc in (1, 3, 4, 15, 16, 17, 64, 1024, 65536):
        for out in (1, 3, 4, 16, 17, 64, 1000):
            for n in (1, 2):
                layers.append({"input_dims": [n, 1, 1, acc], "filter_dims": [acc, 1, 1, out],
                               "output_dims": [n, 1, 1, out]})
    layers.append({"input_dims": [1, 2, 2, 4], "filter_dims": [16, 1, 1, 16], "output_dims": [1, 1, 1, 16]})
    for out in (32767, 32768):  # weights at and past int32_t elements
        layers.append({"input_dims": [1, 1, 1, 65536], "filter_dims": [65536, 1, 1, out],
                       "output_dims": [1, 1, 1, out]})
    return layers


def pool_layers() -> list[dict]:
    layers = []
    for hw in ((1, 1), (3, 3), (8, 8), (7, 9), (16, 16)):
        for c in (1, 3, 4, 16, 17):
            for kernel in ((1, 1), (2, 2), (3, 3), (3, 1)):
                for stride in ((1, 1), (2, 2)):
                    for pad in ((0, 0), (1, 1)):
                        oh = _out(hw[0], kernel[0], stride[0], pad[0], 1)
                        ow = _out(hw[1], kernel[1], stride[1], pad[1], 1)
                        if oh >= 1 and ow >= 1:
                            layers.append({"input_dims": [1, *hw, c], "kernel_hw": list(kernel),
                                           "output_dims": [1, oh, ow, c], "stride": list(stride),
                                           "padding": list(pad)})
    # The average pool's window limit, 255 x 65537 input elements, and a batch of 2.
    for kernel in ((255, 65537), (256, 65537)):
        layers.append({"input_dims": [1, *kernel, 1], "kernel_hw": list(kernel), "output_dims": [1, 1, 1, 1],
                       "stride": [1, 1], "padding": [0, 0]})
    layers.append({"input_dims": [2, 8, 8, 16], "kernel_hw": [2, 2], "output_dims": [2, 4, 4, 16],
                   "stride": [2, 2], "padding": [0, 0]})
    return layers


def _int8s(seed: int, count: int) -> list[int]:
    """Deterministic int8 values (a 32-bit LCG), the same on every host and Python."""
    out, state = [], seed & 0xFFFFFFFF
    for _ in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out.append((state >> 24) - 128)
    return out


def _quant(out: int, variant: str) -> dict:
    """Per-channel requantization: right shifts only (what the packed kernel takes), one left shift, or one zero
    multiplier with a left shift (which the gate still treats as right shifts only)."""
    multipliers, shifts = [1 << 30] * out, [-1 - (i % 7) for i in range(out)]
    if variant == "left_shift":
        shifts[-1] = 1
    elif variant == "zero_multiplier":
        multipliers[-1], shifts[-1] = 0, 2
    return {"multipliers": multipliers, "shifts": shifts}


def build_corpus(old_manifest: Mapping[str, Any]) -> list[dict]:
    """The queries, each ``{"id", "call", "targeted", "args"}``. Implementation ids and buffers come from the previous
    release's manifest, since the promise is about what that release could plan."""
    impls = old_manifest["implementations"]
    by_op: dict[str, list[dict]] = {}
    for impl in impls:
        by_op.setdefault(impl["op"], []).append(impl)
    corpus: list[dict] = []
    seen: set[str] = set()

    def add(call: str, args: dict, targeted: bool = True, label: Optional[str] = None) -> None:
        query_id = call + (label or json.dumps(args, sort_keys=True, separators=(",", ":")))
        if query_id not in seen:  # a size query reads a few operands, so many layers ask it the same thing
            seen.add(query_id)
            corpus.append({"id": query_id, "call": call, "targeted": targeted, "args": args})

    def buffer_queries(op: str, layer: dict) -> None:
        for impl in by_op.get(op, []):
            for buffer in impl["buffers"]:
                if buffer["size_query"] is None:
                    continue
                operands = {}
                for ref in buffer["size_query"]["args"].values():
                    root = ref.split(".", 1)[0]
                    operands[root] = ({key: layer[key] for key in ("ch_mult", "stride", "padding", "dilation")}
                                      if root == "dw_conv_params" else layer[root])
                add("buffer_bytes", {"implementation": impl["id"], "buffer": buffer["name"], "operands": operands})

    dw_entries = [impl["id"] for impl in by_op.get("depthwise_conv", [])]
    for layer in depthwise_layers():
        add("depthwise_conv_wrapper_s8", layer)
        for ctx_size in (0, 4096, 1 << 20):
            add("depthwise_conv_s8_opt", {**layer, "ctx_size": ctx_size})
        for impl in dw_entries:
            add("depthwise_conv_s8_entry", {**layer, "implementation": impl})
        buffer_queries("depthwise_conv", layer)
    fc_entries = [impl["id"] for impl in by_op.get("fully_connected", [])]
    for layer in fully_connected_layers():
        for per_channel in (False, True):
            add("fully_connected_wrapper_s8", {**layer, "per_channel": per_channel})
        for impl in fc_entries:
            add("fully_connected_s8_entry", {**layer, "implementation": impl})
        buffer_queries("fully_connected", layer)
    for acc in (1, 4, 16, 17, 64, 1024):
        for out in (1, 4, 16, 17):
            for offset in (0, 1):
                for variant in ("right_shift", "left_shift", "zero_multiplier"):
                    add("fully_connected_per_channel_packed_s8",
                        {"filter_dims": [acc, 1, 1, out], "filter_offset": offset, **_quant(out, variant)},
                        label=f"[filter_dims=({acc},1,1,{out}) filter_offset={offset} quant={variant}]")
    for out in (32767, 32768):
        add("fully_connected_per_channel_packed_s8",
            {"filter_dims": [65536, 1, 1, out], "filter_offset": 0, **_quant(out, "right_shift")},
            label=f"[filter_dims=(65536,1,1,{out}) filter_offset=0 quant=right_shift]")
    for layer in pool_layers():
        for max_pool in (False, True):
            add("pool_s8", {**layer, "max_pool": max_pool})
        buffer_queries("avg_pool", layer)
        buffer_queries("max_pool", layer)
    for acc in (1, 3, 4, 16, 17, 33):
        for out in (1, 4, 5, 16):
            seed = acc * 1000 + out
            add("pack_fully_connected_per_channel_packed_s8",
                {"filter_data": _int8s(seed, acc * out), "filter_dims": [acc, 1, 1, out],
                 "kernel_sums": [v * 37 for v in _int8s(seed + 1, out)], **_quant(out, "right_shift")},
                targeted=False, label=f"[filter_dims=({acc},1,1,{out}) data_seed={seed}]")
    for cols in (1, 3, 16, 17):
        for rows in (1, 4, 5):
            for lhs_offset in (0, 128, -127):
                for rhs_offset in (0, -3):
                    for with_bias in (False, True):
                        seed = cols * 100 + rows
                        add("vector_sum_s8",
                            {"data": _int8s(seed, cols * rows), "cols": cols, "rows": rows, "lhs_offset": lhs_offset,
                             "rhs_offset": rhs_offset,
                             "bias": [v * 1000 for v in _int8s(seed + 7, rows)] if with_bias else None},
                            targeted=False,
                            label=f"[cols={cols} rows={rows} lhs_offset={lhs_offset} rhs_offset={rhs_offset} "
                                  f"bias={with_bias} data_seed={seed}]")
    return corpus


# --- Answering a corpus (runs in a child process, against either side's package) ---------------------------------


def _ask(planner, Target, query: dict, target: Optional[dict]) -> dict:
    a = dict(query["args"])
    call = query["call"]
    t = Target(**target) if target is not None else None
    if call == "buffer_bytes":
        return {"bytes": planner.buffer_bytes(t, a["implementation"], a["buffer"], **a["operands"])}
    if call == "pack_fully_connected_per_channel_packed_s8":
        return {"output": planner.pack_fully_connected_per_channel_packed_s8(a.pop("filter_data"), **a).hex()}
    if call == "vector_sum_s8":
        return {"output": planner.vector_sum_s8(a.pop("data"), **a)}
    if call in ("depthwise_conv_s8_entry", "fully_connected_s8_entry"):
        plan = getattr(planner, call)(t, a.pop("implementation"), **a)
    else:
        plan = getattr(planner, call)(t, **a)
    return {"plan": {"kernel": plan.kernel, "route": plan.route, "ctx_role": plan.ctx_role,
                     "ctx_bytes": plan.ctx_bytes, "prepared_bytes": plan.prepared_bytes}}


def answer_corpus(side: str, toolchain: str, corpus_path: Path, out_path: Path, package_dir: Path,
                  root: Optional[Path]) -> None:
    """Answer every query for every target with one side's own package, and write the answers as JSON."""
    sys.path.insert(0, str(package_dir))
    import ns_cmsis_nn_contracts as contracts

    if not Path(contracts.__file__).resolve().is_relative_to(package_dir.resolve()):
        raise SystemExit(f"{side}: imported {contracts.__file__}, not the package under {package_dir}")
    planner = (contracts.open_planner(root=root, toolchain=toolchain) if root is not None
               else contracts.open_planner(toolchain=toolchain))
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    answers: dict[str, list] = {}
    for target in [None, *targets()]:
        name = NO_TARGET if target is None else target_name(target)
        row = answers.setdefault(name, [])
        for query in corpus:
            if query["targeted"] != (target is not None):
                row.append(None)
                continue
            try:
                row.append(_ask(planner, contracts.Target, query, target))
            except contracts.PlanRefused as refused:
                row.append({"refused": refused.status})
            except (contracts.ContractError, contracts.PlannerError, ValueError) as error:
                row.append({"error": f"{type(error).__name__}: {error}"})
    version = planner.implementations.library_version if planner.implementations is not None else None
    out_path.write_text(json.dumps({"side": side, "toolchain": toolchain, "library_version": version,
                                    "answers": answers}), encoding="utf-8")


# --- Comparing answers -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    kind: str
    toolchain: str
    target: str
    query: str
    old: str
    new: str


@dataclass
class Report:
    violations: list[Finding] = field(default_factory=list)
    allowed: list[tuple[Finding, dict]] = field(default_factory=list)
    improvements: list[Finding] = field(default_factory=list)
    unused_allowlist: list[dict] = field(default_factory=list)


def describe(answer: Optional[Mapping[str, Any]]) -> str:
    if answer is None:
        return "no answer"
    if "refused" in answer:
        return f"refused ({answer['refused']})"
    if "error" in answer:
        return f"error ({answer['error']})"
    if "bytes" in answer:
        return f"{answer['bytes']} bytes"
    if "output" in answer:
        output = answer["output"]
        return f"output {output if len(str(output)) <= 64 else str(output)[:61] + '...'}"
    plan = answer["plan"]
    route = f" via {plan['route']}" if plan["route"] else ""
    return (f"{plan['kernel']}{route}, ctx {plan['ctx_role']} {plan['ctx_bytes']} B, "
            f"prepared {plan['prepared_bytes']} B")


def accepted(answer: Optional[Mapping[str, Any]]) -> bool:
    return answer is not None and "refused" not in answer and "error" not in answer


def compare_answer(old: Optional[Mapping[str, Any]], new: Optional[Mapping[str, Any]],
                   layout: bool = False) -> tuple[list[str], list[str]]:
    """(violations, improvements) between two answers to one query, as kinds. ``layout`` marks a size query of a
    packed buffer, whose size is its layout: any change to it breaks the promise."""
    if not accepted(old):
        return [], (["newly accepted"] if accepted(new) else [])
    if not accepted(new):
        return ["refused"], []
    violations, improvements = [], []
    if "plan" in old:
        o, n = old["plan"], new["plan"]
        if (o["kernel"], o["route"]) != (n["kernel"], n["route"]):
            violations.append("kernel changed")
        if o["ctx_role"] != n["ctx_role"] and n["ctx_role"] != "none":
            violations.append("ctx role changed")
        if n["ctx_bytes"] > o["ctx_bytes"]:
            violations.append("ctx bytes grew")
        elif n["ctx_bytes"] < o["ctx_bytes"]:
            improvements.append("ctx bytes shrank")
        if n["prepared_bytes"] != o["prepared_bytes"]:
            violations.append("prepared bytes changed")
    elif "bytes" in old:
        if layout and new["bytes"] != old["bytes"]:
            violations.append("packed size changed")
        elif new["bytes"] > old["bytes"]:
            violations.append("buffer bytes grew")
        elif new["bytes"] < old["bytes"]:
            improvements.append("buffer bytes shrank")
    elif old != new:
        violations.append("output changed")
    return violations, improvements


def packed_buffers(manifest: Mapping[str, Any]) -> set[tuple[str, str]]:
    """(implementation, buffer) of every buffer with a packed format."""
    return {(impl["id"], buffer["name"]) for impl in manifest["implementations"] for buffer in impl["buffers"]
            if buffer["format"] is not None}


def compare_answers(corpus: Sequence[dict], toolchain: str, old: Mapping[str, list], new: Mapping[str, list],
                    packed: set[tuple[str, str]], report: Report) -> None:
    for target, old_row in old.items():
        new_row = new.get(target, [None] * len(old_row))
        for query, old_answer, new_answer in zip(corpus, old_row, new_row):
            if old_answer is None and new_answer is None:
                continue
            args = query["args"]
            layout = query["call"] == "buffer_bytes" and (args["implementation"], args["buffer"]) in packed
            violations, improvements = compare_answer(old_answer, new_answer, layout)
            for kind in violations:
                report.violations.append(Finding(kind, toolchain, target, query["id"], describe(old_answer),
                                                 describe(new_answer)))
            for kind in improvements:
                report.improvements.append(Finding(kind, toolchain, target, query["id"], describe(old_answer),
                                                   describe(new_answer)))


def compare_manifests(old: Mapping[str, Any], new: Mapping[str, Any], report: Report) -> None:
    """The manifest's promises: entries, routes, and each buffer's alignment, lifetime, optionality and format."""
    new_by_id = {impl["id"]: impl for impl in new["implementations"]}
    old_ids = set()
    for o in old["implementations"]:
        old_ids.add(o["id"])
        where = f"manifest[{o['id']}]"

        def flag(kind: str, before: Any, after: Any) -> None:
            report.violations.append(Finding(kind, NO_TARGET, NO_TARGET, where, str(before), str(after)))

        n = new_by_id.get(o["id"])
        if n is None:
            flag("implementation removed", o["entry"], "absent")
            continue
        if n["entry"] != o["entry"]:
            flag("entry changed", o["entry"], n["entry"])
        old_route = None if o["routed_by"] == "direct" else (o["routed_by"]["wrapper"], o["routed_by"]["route"])
        new_route = None if n["routed_by"] == "direct" else (n["routed_by"]["wrapper"], n["routed_by"]["route"])
        if old_route != new_route:
            flag("route changed", old_route or "direct", new_route or "direct")
        old_buffers = {b["name"]: b for b in o["buffers"]}
        for b in n["buffers"]:
            ob = old_buffers.get(b["name"])
            if ob is None:
                if not b["optional"]:
                    flag("required buffer added", "absent", b["name"])
                continue
            label = f"{b['name']}."
            if b["align"] > ob["align"]:
                flag("buffer alignment grew", f"{label}align={ob['align']}", f"{label}align={b['align']}")
            if b["lifetime"] != ob["lifetime"]:
                flag("buffer lifetime changed", f"{label}lifetime={ob['lifetime']}", f"{label}lifetime={b['lifetime']}")
            if ob["optional"] and not b["optional"]:
                flag("buffer became required", f"{label}optional", f"{label}required")
            if b["format"] != ob["format"]:
                flag("buffer format changed", f"{label}format={ob['format']}", f"{label}format={b['format']}")
            if b["param"] != ob["param"]:
                flag("buffer parameter changed", f"{label}param={ob['param']}", f"{label}param={b['param']}")
            old_query = (ob["size_query"] or {}).get("symbol")
            if (b["size_query"] or {}).get("symbol") != old_query and old_query is not None:
                flag("size query changed", old_query, (b["size_query"] or {}).get("symbol"))
    for impl_id in sorted(set(new_by_id) - old_ids):
        report.improvements.append(Finding("new implementation", NO_TARGET, NO_TARGET, f"manifest[{impl_id}]",
                                           "absent", new_by_id[impl_id]["entry"]))


# --- The allowlist -----------------------------------------------------------------------------------------------

ALLOWLIST_ENTRY_KEYS = {"query", "toolchain", "target", "reason", "reference"}


def load_allowlist(path: Path) -> list[dict]:
    """Reviewed refusals: each entry names a query (and optionally a toolchain and target), why the old answer never
    matched the reference, and the issue or PR that shows it."""
    document = json.loads(path.read_text(encoding="utf-8"))
    entries = document.get("entries") if isinstance(document, dict) else None
    if not isinstance(entries, list):
        raise ValueError(f"{path}: needs an 'entries' list")
    for index, entry in enumerate(entries):
        where = f"{path}: entries[{index}]"
        if not isinstance(entry, dict) or not {"query", "reason", "reference"} <= set(entry) <= ALLOWLIST_ENTRY_KEYS:
            raise ValueError(f"{where}: needs query, reason and reference (toolchain and target are optional)")
        if not isinstance(entry["reason"], str) or len(entry["reason"].strip()) < 10:
            raise ValueError(f"{where}: reason must say why the old answer never matched the reference")
        if not isinstance(entry["reference"], str) or not REFERENCE_RE.match(entry["reference"]):
            raise ValueError(f"{where}: reference must be '#<number>' or a GitHub issue or pull request URL")
        if entry.get("toolchain") not in (None, *TOOLCHAINS):
            raise ValueError(f"{where}: toolchain must be one of {TOOLCHAINS}")
        if entry.get("target") not in (None, *(target_name(t) for t in targets())):
            raise ValueError(f"{where}: target {entry.get('target')!r} is not a target name such as mve/av0/sr0")
    return entries


def apply_allowlist(report: Report, entries: Sequence[dict]) -> None:
    """Move refusals an entry covers out of the violations. Only refusals: the exception is for a call that never
    matched the reference becoming refused, not for a size or a kernel change."""
    used = [False] * len(entries)
    remaining = []
    for finding in report.violations:
        match = None
        if finding.kind == "refused":
            for index, entry in enumerate(entries):
                if (entry["query"] == finding.query and entry.get("toolchain", finding.toolchain) == finding.toolchain
                        and entry.get("target", finding.target) == finding.target):
                    match = index
                    break
        if match is None:
            remaining.append(finding)
        else:
            used[match] = True
            report.allowed.append((finding, entries[match]))
    report.violations = remaining
    report.unused_allowlist = [entry for entry, hit in zip(entries, used) if not hit]


# --- Fetching the previous release -------------------------------------------------------------------------------


def fetch_wheel(version: Version, dest: Path) -> Path:
    """Download this host's contracts wheel of ``version`` from PyPI and unpack it; return the unpacked directory."""
    download = dest / "download"
    subprocess.run([sys.executable, "-m", "pip", "download", "--quiet", "--no-deps", "--only-binary=:all:",
                    "--dest", str(download), f"{DISTRIBUTION}=={show(version)}"], check=True)
    wheels = sorted(download.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"pip downloaded {[w.name for w in wheels]}, expected one wheel")
    return unpack_wheel(wheels[0], dest / "wheel")


def fetch_previous(candidates: Sequence[Version], work: Path) -> tuple[Version, Path]:
    """The newest of ``candidates`` whose wheel PyPI serves, trying two: a release just tagged may not be uploaded
    yet, and the release before it is bound by the same promise."""
    for index, version in enumerate(candidates[:2]):
        try:
            return version, fetch_wheel(version, work / show(version))
        except subprocess.CalledProcessError:
            if index + 1 < min(2, len(candidates)):
                print(f"warning: no {DISTRIBUTION} {show(version)} wheel on PyPI for this host; comparing against "
                      f"{show(candidates[index + 1])} instead", file=sys.stderr)
    raise SystemExit(f"error: cannot download a {DISTRIBUTION} wheel of {show(candidates[0])} from PyPI "
                     "(network, or a release not published); pass --previous-wheel")


def unpack_wheel(wheel: Path, dest: Path) -> Path:
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.namelist():
            if member.startswith("/") or ".." in Path(member).parts:
                raise RuntimeError(f"{wheel.name}: refusing member {member!r}")
        archive.extractall(dest)
    for library in (dest / BUNDLE_RELPATH / "Planner" / "lib").glob("*"):
        library.chmod(0o755)
    return dest


# --- Driver ------------------------------------------------------------------------------------------------------


def run_side(side: str, toolchain: str, corpus_path: Path, work: Path, package_dir: Path,
             root: Optional[Path]) -> dict:
    out = work / f"answers-{side}-{toolchain}.json"
    command = [sys.executable, "-I", str(Path(__file__).resolve()), "_answer", "--side", side, "--toolchain",
               toolchain, "--corpus", str(corpus_path), "--out", str(out), "--package-dir", str(package_dir)]
    if root is not None:
        command += ["--root", str(root)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"answering the corpus with the {side} {toolchain} planner failed:\n"
                           f"{result.stdout}{result.stderr}")
    return json.loads(out.read_text(encoding="utf-8"))


def print_findings(title: str, findings: Sequence[Finding], limit: int) -> None:
    by_kind: dict[str, list[Finding]] = {}
    for finding in findings:
        by_kind.setdefault(finding.kind, []).append(finding)
    print(f"\n{title} ({len(findings)}):")
    for kind, group in sorted(by_kind.items()):
        print(f"  {kind}: {len(group)}")
        for finding in group[:limit]:
            print(f"    [{finding.toolchain} {finding.target}] {finding.query}\n"
                  f"        previous release: {finding.old}\n        this tree:        {finding.new}")
        if len(group) > limit:
            print(f"    ... {len(group) - limit} more (--list-limit, or --json-report for all)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command")
    child = sub.add_parser("_answer", help=argparse.SUPPRESS)
    child.add_argument("--side", required=True)
    child.add_argument("--toolchain", required=True, choices=TOOLCHAINS)
    child.add_argument("--corpus", type=Path, required=True)
    child.add_argument("--out", type=Path, required=True)
    child.add_argument("--package-dir", type=Path, required=True)
    child.add_argument("--root", type=Path)
    parser.add_argument("--previous", help="the release to compare against (default: the newest tag at or below "
                                           "--current that has a contracts wheel)")
    parser.add_argument("--current", help="this tree's version (default: .release-please-manifest.json)")
    parser.add_argument("--previous-wheel", type=Path, help="a downloaded wheel of the previous release, instead "
                                                            "of fetching it from PyPI")
    parser.add_argument("--pending-message", action="append", default=[],
                        help="a commit or PR message not yet in the history (the PR title and body); a breaking "
                             "marker in it skips the check like a breaking commit does")
    parser.add_argument("--allowlist", type=Path, default=ALLOWLIST)
    parser.add_argument("--toolchain", action="append", choices=TOOLCHAINS, dest="toolchains")
    parser.add_argument("--list-limit", type=int, default=25, help="findings listed per kind (default 25)")
    parser.add_argument("--json-report", type=Path, help="write every finding to this JSON file")
    args = parser.parse_args(argv)
    if args.command == "_answer":
        answer_corpus(args.side, args.toolchain, args.corpus, args.out, args.package_dir, args.root)
        return 0

    current = parse_version(args.current) if args.current else manifest_version(REPO)
    candidates = [parse_version(args.previous)] if args.previous else previous_releases(current, release_tags(REPO))
    if not candidates:
        print(f"error: no release tag between {show(FIRST_RELEASE)} and {show(current)}; fetch the tags "
              "(actions/checkout with fetch-depth: 0) or pass --previous", file=sys.stderr)
        return 2

    def skipped(previous: Version) -> Optional[str]:
        try:
            history = commit_messages_since(REPO, previous)
        except subprocess.CalledProcessError as error:
            raise SystemExit(f"error: cannot read the history since v{show(previous)} ({error.stderr.strip()}); "
                             "fetch the tags and history (actions/checkout with fetch-depth: 0)") from None
        return skip_reason(current, previous, breaking_changes([*history, *args.pending_message]))

    reason = skipped(candidates[0])
    if reason:
        print(f"Planner compatibility check skipped: {reason}.")
        return 0
    allowlist = load_allowlist(args.allowlist)
    toolchains = args.toolchains or list(TOOLCHAINS)

    with tempfile.TemporaryDirectory(prefix="planner-compat-") as tmp:
        work = Path(tmp)
        if args.previous_wheel:
            previous, old_dir = candidates[0], unpack_wheel(args.previous_wheel, work / "wheel")
        else:
            previous, old_dir = fetch_previous(candidates if not args.previous else candidates[:1], work)
            if previous != candidates[0]:
                reason = skipped(previous)
                if reason:
                    print(f"Planner compatibility check skipped: {reason}.")
                    return 0
        old_manifest = json.loads((old_dir / BUNDLE_RELPATH / MANIFEST_RELPATH).read_text(encoding="utf-8"))
        if parse_version(old_manifest["library_version"]) != previous:
            print(f"error: the previous wheel carries {old_manifest['library_version']}, not {show(previous)}",
                  file=sys.stderr)
            return 2
        new_manifest = json.loads((REPO / MANIFEST_RELPATH).read_text(encoding="utf-8"))
        corpus = build_corpus(old_manifest)
        corpus_path = work / "corpus.json"
        corpus_path.write_text(json.dumps(corpus), encoding="utf-8")
        jobs = [(side, toolchain) for toolchain in toolchains for side in ("old", "new")]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = {job: pool.submit(run_side, job[0], job[1], corpus_path, work,
                                        old_dir if job[0] == "old" else REPO / "python",
                                        None if job[0] == "old" else REPO) for job in jobs}
            try:
                results = {job: future.result() for job, future in futures.items()}
            except RuntimeError as error:
                print(f"error: {error}", file=sys.stderr)
                return 2

    report = Report()
    compare_manifests(old_manifest, new_manifest, report)
    packed = packed_buffers(old_manifest)
    for toolchain in toolchains:
        compare_answers(corpus, toolchain, results[("old", toolchain)]["answers"],
                        results[("new", toolchain)]["answers"], packed, report)
    apply_allowlist(report, allowlist)

    old_answers = [a for (side, _), r in results.items() if side == "old" for row in r["answers"].values()
                   for a in row if a is not None]
    print(f"Planner compatibility: ns-cmsis-nn {show(previous)} ({DISTRIBUTION} wheel) against this tree "
          f"({show(current)} in .release-please-manifest.json)")
    print(f"Corpus: {len(corpus)} queries over {len(targets())} targets and {', '.join(toolchains)}: "
          f"{len(old_answers)} answers from each planner, {sum(map(accepted, old_answers))} of them accepted by "
          f"{show(previous)}.")
    print_findings("Violations of the compatibility promise", report.violations, args.list_limit)
    if report.allowed:
        print(f"\nRefusals allowed by {args.allowlist.name} ({len(report.allowed)}):")
        for finding, entry in report.allowed[:args.list_limit]:
            print(f"    [{finding.toolchain} {finding.target}] {finding.query}: {entry['reference']} "
                  f"({entry['reason']})")
    for entry in report.unused_allowlist:
        print(f"warning: {args.allowlist.name} entry for {entry['query']!r} ({entry['reference']}) matched nothing; "
              "remove it once the previous release refuses the call too")
    print_findings("Allowed changes (not violations)", report.improvements, args.list_limit)
    if args.json_report:
        args.json_report.write_text(json.dumps({
            "previous": show(previous), "current": show(current),
            "violations": [finding.__dict__ for finding in report.violations],
            "allowed": [{**finding.__dict__, "entry": entry} for finding, entry in report.allowed],
            "improvements": [finding.__dict__ for finding in report.improvements]}, indent=2) + "\n",
            encoding="utf-8")
    if report.violations:
        allowlist_name = (args.allowlist.resolve().relative_to(REPO) if args.allowlist.resolve().is_relative_to(REPO)
                          else args.allowlist)
        print(f"\nFAIL: {len(report.violations)} answer(s) of {show(previous)}'s planner changed in a way "
              "docs/guides/releases.md (Compatibility within a major version) forbids within a major version. Fix "
              "the change, mark it breaking (feat!: or fix!:), or, for a call whose output never matched the "
              f"reference, add a reviewed entry to {allowlist_name}.")
        return 1
    print(f"\nOK: every answer of {show(previous)}'s planner holds on this tree.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
