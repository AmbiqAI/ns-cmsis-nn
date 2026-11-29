#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Ambiq <opensource@ambiq.com>
# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""Compile a consumer of every inline header a capability macro advertises, against each heliaCORE component's
declared files alone.

A capability macro of a public header (Include/*.h), `#define ARM_NN_HAS_<name>`, whose documentation comment names
an `Internal/<header>.h` tells a consumer that it may include that header once the macro is defined. For each heliaCORE
component of the pdsc, the files it declares as headers are copied into an empty tree at their pack paths, and for
each advertised header a translation unit that includes the macro's public header and then, under
`#if defined(<macro>)`, the advertised one is compiled with only that tree on the include path: the pack root and the
directories of the declared headers, the paths a CMSIS-Pack build adds. A component advertises the macros of the
public headers it declares. A header the component does not declare, or
one its includes reach that the component does not declare, fails the compile.

The macros drive the check: a macro added with a header in its comment is covered without an edit here. A tree with
no such macro, or a macro that names a header the repository does not have, is a failure, so the check cannot pass
by finding nothing.

check_pdsc.py's header closure (its check 11) follows the #include lines of declared files; a header that only a
macro's comment names is outside its reach, which is why this check compiles the consumer.

Usage: check_pdsc_capability_headers.py [--cc CC] [--root DIR]
Exit status: 0 every component compiles its consumer; 1 a component fails, or the tree has nothing to check; 2 usage.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_CAPABILITY = re.compile(r"/\*\*((?:(?!\*/).)*)\*/\s*#\s*define\s+(ARM_NN_HAS_\w+)\b", re.S)
_INTERNAL_HEADER = re.compile(r"\bInternal/[A-Za-z0-9_]+\.h\b")

# The float configuration the consumer is compiled in: the advertised bodies are float32.
DEFINES = ("-DARM_NN_ENABLE_F32=1", "-DARM_NN_ENABLE_F16=0")


def capability_headers(root: Path) -> list[tuple[str, str, list[str]]]:
    """(public header, macro, headers named) for every capability macro of Include/*.h whose comment names an
    Internal/ header, in file and source order. Header names are relative to Include/."""
    found = []
    for public in sorted((root / "Include").glob("*.h")):
        text = public.read_text(encoding="utf-8")
        for match in _CAPABILITY.finditer(text):
            named = list(dict.fromkeys(_INTERNAL_HEADER.findall(match.group(1))))
            if named:
                found.append((f"Include/{public.name}", match.group(2), named))
    return found


def heliacore_components(root: Path) -> list[tuple[str, list[tuple[str, str]]]]:
    """(Cvariant, [(category, name)]) for every heliaCORE component of the repository's one pdsc."""
    pdscs = sorted(root.glob("*.pdsc"))
    if len(pdscs) != 1:
        raise ValueError(f"expected one .pdsc at {root}, found {len(pdscs)}")
    components = []
    for comp in ET.parse(pdscs[0]).getroot().iter("component"):
        if comp.get("Csub") != "heliaCORE":
            continue
        entries = [(f.get("category", ""), f.get("name", "")) for f in comp.iter("file")]
        components.append((comp.get("Cvariant", "?"), entries))
    return components


def consumers(declared: set[str], capabilities: list[tuple[str, str, list[str]]]) -> list[tuple[str, str, str]]:
    """(macro, header, source) of one consumer per advertised header of a component that declares `declared`: the
    macro's public header, then the advertised one under `#if defined(<macro>)`. Macros of a public header the
    component does not declare are not advertised by it."""
    units = []
    for public, macro, named in capabilities:
        if public not in declared:
            continue
        for header in named:
            source = (
                f'#include "{Path(public).name}"\n'
                f"#if defined({macro})\n"
                f'#include "{header}"\n'
                "#endif\n"
                "int arm_nn_capability_consumer(void);\n"
                "int arm_nn_capability_consumer(void) { return 0; }\n"
            )
            units.append((macro, header, source))
    return units


def check_component(
    root: Path, cc: str, variant: str, entries: list[tuple[str, str]], capabilities: list[tuple[str, str, list[str]]]
) -> tuple[bool, list[str]]:
    """Copies the component's declared headers into an empty tree and compiles each of its consumers there."""
    declared = {name for category, name in entries if category == "header"}
    units = consumers(declared, capabilities)
    if not units:
        return True, [f"component Cvariant='{variant}' declares no public header with a capability macro"]
    failures = []
    with tempfile.TemporaryDirectory(prefix="pdsc-capability-") as tmp:
        tree = Path(tmp) / "pack"
        tree.mkdir()
        include_dirs = []
        for category, name in entries:
            if category == "include":
                include_dirs.append(tree / name)
            elif category == "header":
                target = tree / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / name, target)
                include_dirs.append(target.parent)
        flags = [f"-I{d}" for d in dict.fromkeys(include_dirs)]
        for macro, header, source in units:
            unit = Path(tmp) / "consumer.c"
            unit.write_text(source, encoding="utf-8")
            command = [cc, "-x", "c", "-std=c11", "-fsyntax-only", *DEFINES, *flags, str(unit)]
            try:
                result = subprocess.run(command, capture_output=True, text=True, check=False)
            except OSError as exc:
                return False, [f"component Cvariant='{variant}': cannot run {cc}: {exc}"]
            if result.returncode != 0:
                detail = (result.stderr or result.stdout).strip().replace(f"{tmp}/pack/", "").replace(f"{tmp}/", "")
                failures.append(
                    f"component Cvariant='{variant}' defines {macro}, which advertises {header}, and a consumer that "
                    f"includes it does not compile against the files the component declares:\n{detail}"
                )
    if failures:
        return False, failures
    return True, [f"component Cvariant='{variant}': a consumer of each of its {len(units)} advertised inline headers "
                  "compiles"]


def run(root: Path, cc: str) -> int:
    capabilities = capability_headers(root)
    if not capabilities:
        print("FAIL: no capability macro in Include/*.h names an Internal/ header; nothing was checked")
        return 1
    status = 0
    for _, macro, named in capabilities:
        for header in named:
            if not (root / "Include" / header).is_file():
                print(f"FAIL: {macro} names {header}, which is not in Include/")
                status = 1
    components = heliacore_components(root)
    if not components:
        print("FAIL: the pdsc has no heliaCORE component")
        return 1
    for variant, entries in components:
        ok, messages = check_component(root, cc, variant, entries, capabilities)
        for message in messages:
            print(("OK: " if ok else "FAIL: ") + message)
        status |= 0 if ok else 1
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cc", default=os.environ.get("CC", "cc"), help="the C compiler (default: $CC, else cc)")
    parser.add_argument("--root", type=Path, default=ROOT, help="the repository root (default: this script's)")
    args = parser.parse_args(argv)
    return run(args.root.resolve(), args.cc)


if __name__ == "__main__":
    sys.exit(main())
