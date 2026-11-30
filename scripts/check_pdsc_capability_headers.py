#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Ambiq <opensource@ambiq.com>
# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""Compile a consumer of every inline header a public header advertises, against each heliaCORE component's declared
files alone.

A public header (Include/*.h) advertises an inline header when one of its comments names a header that exists under
Include/Internal/: by its path (`Internal/<name>.h`, with or without a leading `Include/`, subdirectories included) or
by its bare file name, in any comment style (`/** */`, `/* */`, `//`), anywhere in the file. The header is checked
whether or not the comment sits above a macro. When it does sit above a capability macro, `#define ARM_NN_HAS_<name>`
(blank lines, comments and conditional directives between the two allowed), the macro is the one the message names
and the one the consumer guards on. A comment that names an `Internal/...h` path the repository does not have is a
failure. Names in code and in string literals, an `#include` line among them, are not comments and do not count.

For each heliaCORE component of the pdsc, the files it declares as headers are copied into an empty tree at their pack
paths, and for each inline header advertised by a public header the component declares, a translation unit that
includes that public header, fails with `#error` unless each macro the header's comments sit above is defined, and
then includes the advertised header, is compiled with only that tree on the include path: the pack root and the
directories of the declared headers, the paths a CMSIS-Pack build adds. A header the component does not declare, one
its includes reach that the component does not declare, or a macro that is not defined in the configuration compiled
(DEFINES, and the compiler's own macros) fails the compile, so a macro under a condition the check does not meet is
reported, not counted as checked.

The comments drive the check: a comment that names an inline header is covered without an edit here, however it is
spelt. A tree in which no comment names an inline header is a failure, so the check cannot pass by finding nothing.

check_pdsc.py's header closure (its check 11) follows the #include lines of declared files; a header that only a
comment names is outside its reach, which is why this check compiles the consumer.

Usage: check_pdsc_capability_headers.py [--cc CC] [--root DIR]
Exit status: 0 every component compiles its consumers; 1 a component fails, a comment names a missing Internal/
header, or the tree has nothing to check; 2 usage.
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
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]

# A comment, or a string or character literal to step over (so that a quote holding `/*` or a path is not read).
_LEXEME = re.compile(r"/\*.*?\*/|//[^\n]*|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'", re.S)
# A header name in a comment: a path or a bare file name ending in .h.
_HEADER_NAME = re.compile(r"(?<![\w./-])[\w./-]*\.h(?![\w-])")
# What may stand between a comment and the macro it sits above.
_BETWEEN = re.compile(r"(?:\s+|/\*.*?\*/|//[^\n]*|#[ \t]*(?:if|ifdef|ifndef|elif|else|endif)\b[^\n]*)", re.S)
_CAPABILITY = re.compile(r"#[ \t]*define[ \t]+(ARM_NN_HAS_\w+)\b")

# The float configuration the consumer is compiled in: the advertised bodies are float32.
DEFINES = ("-DARM_NN_ENABLE_F32=1", "-DARM_NN_ENABLE_F16=0")


class Mention(NamedTuple):
    """A comment of a public header naming a header under Include/Internal/."""

    public: str  # the public header, relative to the root (Include/<name>.h)
    line: int  # the line of the name
    header: str  # the header named, relative to Include/ (Internal/...)
    macro: str | None  # the capability macro the comment sits above, if any
    exists: bool  # whether the header is in Include/


def _internal_path(name: str) -> str | None:
    """The Internal/... path a header name in a comment spells, or None when it spells no such path."""
    name = name.removeprefix("./")
    if name.startswith("Internal/"):
        return name
    index = name.find("Include/Internal/")
    return name[index + len("Include/") :] if index >= 0 else None


def _macro_after(text: str, end: int) -> str | None:
    """The capability macro defined after position `end`, past blank lines, comments and conditional directives."""
    pos = end
    while True:
        step = _BETWEEN.match(text, pos)
        if not step or step.end() == pos:
            break
        pos = step.end()
    match = _CAPABILITY.match(text, pos)
    return match.group(1) if match else None


def mentions(root: Path) -> list[Mention]:
    """Every comment of Include/*.h that names a header under Include/Internal/, by path or bare file name, in file
    and source order, one per (public header, header named), with the first macro such a comment sits above."""
    internal = root / "Include" / "Internal"
    by_name: dict[str, list[str]] = {}
    for path in sorted(internal.rglob("*.h")) if internal.is_dir() else []:
        by_name.setdefault(path.name, []).append(path.relative_to(root / "Include").as_posix())
    found: dict[tuple[str, str], Mention] = {}
    for public in sorted((root / "Include").glob("*.h")):
        text = public.read_text(encoding="utf-8")
        rel = f"Include/{public.name}"
        for lexeme in _LEXEME.finditer(text):
            if lexeme.group().startswith(("'", '"')):
                continue
            named = []
            for name in _HEADER_NAME.finditer(lexeme.group()):
                path = _internal_path(name.group())
                if path is not None:
                    headers = [path]
                elif "/" not in name.group():
                    headers = by_name.get(name.group(), [])
                else:
                    headers = []
                line = text.count("\n", 0, lexeme.start() + name.start()) + 1
                named.extend((line, header) for header in headers)
            if not named:
                continue
            macro = _macro_after(text, lexeme.end())
            for line, header in named:
                earlier = found.get((rel, header))
                if earlier is None:
                    found[(rel, header)] = Mention(rel, line, header, macro, (root / "Include" / header).is_file())
                elif earlier.macro is None and macro is not None:
                    found[(rel, header)] = Mention(rel, earlier.line, header, macro, earlier.exists)
    return list(found.values())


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


def _advertiser(variant: str, mention: Mention) -> str:
    if mention.macro:
        return f"component Cvariant='{variant}' defines {mention.macro}, which advertises {mention.header}"
    return (
        f"component Cvariant='{variant}' declares {mention.public}, whose comment at line {mention.line} names "
        f"{mention.header}"
    )


def consumers(declared: set[str], found: list[Mention]) -> list[tuple[Mention, str]]:
    """(mention, source) of one consumer per inline header advertised by a public header in `declared`: the public
    header, an #error unless the macro the comment sits above is defined, then the advertised header. Mentions of a
    public header the component does not declare are not advertised by it."""
    units = []
    for mention in found:
        if mention.public not in declared or not mention.exists:
            continue
        guard = ""
        if mention.macro:
            guard = (
                f"#ifndef {mention.macro}\n"
                f'#error "{mention.macro} is not defined in the configuration compiled, so {mention.header} is not '
                'checked"\n'
                "#endif\n"
            )
        source = (
            f'#include "{Path(mention.public).name}"\n'
            f"{guard}"
            f'#include "{mention.header}"\n'
            "int arm_nn_capability_consumer(void);\n"
            "int arm_nn_capability_consumer(void) { return 0; }\n"
        )
        units.append((mention, source))
    return units


def check_component(
    root: Path, cc: str, variant: str, entries: list[tuple[str, str]], found: list[Mention]
) -> tuple[bool, list[str]]:
    """Copies the component's declared headers into an empty tree and compiles each of its consumers there."""
    declared = {name for category, name in entries if category == "header"}
    units = consumers(declared, found)
    if not units:
        return True, [f"component Cvariant='{variant}' declares no public header that advertises an inline header"]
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
        for mention, source in units:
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
                    f"{_advertiser(variant, mention)}, and a consumer that includes it does not compile against the "
                    f"files the component declares:\n{detail}"
                )
    if failures:
        return False, failures
    headers = len({mention.header for mention, _ in units})
    return True, [
        f"component Cvariant='{variant}': compiled {len(units)} consumer{'s' if len(units) != 1 else ''} of its "
        f"{headers} advertised inline header{'s' if headers != 1 else ''} ("
        + ", ".join(sorted({mention.header for mention, _ in units}))
        + ")"
    ]


def run(root: Path, cc: str) -> int:
    found = mentions(root)
    status = 0
    for mention in found:
        if not mention.exists:
            who = mention.macro or f"a comment of {mention.public}"
            print(f"FAIL: {who} names {mention.header}, which is not in Include/ ({mention.public}:{mention.line})")
            status = 1
    if not any(mention.exists for mention in found):
        print("FAIL: no comment of Include/*.h names a header of Include/Internal/; nothing was checked")
        return 1
    for mention in found:
        if mention.exists:
            macro = f" above {mention.macro}" if mention.macro else ""
            print(f"advertised: {mention.header} by {mention.public}:{mention.line}{macro}")
    components = heliacore_components(root)
    if not components:
        print("FAIL: the pdsc has no heliaCORE component")
        return 1
    for variant, entries in components:
        ok, messages = check_component(root, cc, variant, entries, found)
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
