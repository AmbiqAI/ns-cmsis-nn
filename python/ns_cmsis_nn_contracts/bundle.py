# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""The release data a wheel carries, so a consumer needs no checkout and no host compiler.

A release wheel's ``_bundle`` is a minimal checkout: ``Include/``, the signature export, the implementation manifest,
the planner libraries prebuilt for every toolchain under ``Planner/lib`` and the license files. Every loader reads it like a checkout.
"""

from __future__ import annotations

import json
import shutil
from importlib import metadata
from pathlib import Path
from typing import Optional, Sequence

from . import implementations, signatures
from .errors import PlannerError
from .planner import ABI_VERSION, TOOLCHAINS, Planner, compile_planner, library_suffix

DISTRIBUTION = "ns-cmsis-nn-contracts"
BUNDLE = Path(__file__).resolve().parent / "_bundle"
LIBRARY_DIR = Path("Planner") / "lib"
INDEX = "bundle.json"
LICENSES = ("LICENSE", "NOTICE", "LICENSES")
# The version suffix of a build that is not a release (setup.py): its bundle and manifest name the last release.
DEV_SUFFIX = ".post0.dev0"


def library_name(toolchain: str) -> str:
    if toolchain not in TOOLCHAINS:
        raise ValueError(f"toolchain {toolchain!r} is not one of {sorted(TOOLCHAINS)}")
    return f"libns_cmsis_nn_plan_{toolchain}{library_suffix()}"


def bundled_root() -> Optional[Path]:
    """The installed release's data, or None for an install that carries none (from a checkout or a git URL)."""
    return BUNDLE if BUNDLE.is_dir() else None


def _index(root: Path) -> dict:
    path = root / INDEX
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PlannerError(f"{path}: cannot be read ({error}); reinstall the wheel") from None
    if not isinstance(index, dict) or set(index) != {"library_version", "planner_abi", "toolchains"}:
        raise PlannerError(f"{path}: is not a bundle index; reinstall the wheel")
    return index


def bundled_planner(toolchain: str) -> Path:
    """The prebuilt planner library for ``toolchain``; refuses an install without one or with a damaged bundle."""
    name = library_name(toolchain)
    root = bundled_root()
    if root is None:
        raise PlannerError("this install carries no prebuilt planner (it is not a release wheel); pass the root of an "
                           "ns-cmsis-nn checkout")
    index = _index(root)
    if toolchain not in index["toolchains"]:
        raise PlannerError(f"{root / INDEX}: has no planner for {toolchain}; reinstall the wheel")
    library = root / LIBRARY_DIR / name
    if not library.is_file():
        raise PlannerError(f"{library}: missing; reinstall the wheel")
    return library


def check_version(root: Path, library_version: str) -> None:
    """Refuse a bundle that is not the release this distribution was built from."""
    index = _index(root)
    try:
        installed = metadata.version(DISTRIBUTION)
    except metadata.PackageNotFoundError:
        raise PlannerError(f"{root}: a bundle outside an installed {DISTRIBUTION}; reinstall the wheel") from None
    if not (index["library_version"] == library_version and installed in (library_version,
                                                                         library_version + DEV_SUFFIX)):
        raise PlannerError(f"{root}: bundle {index['library_version']}, manifest {library_version}, installed "
                           f"{DISTRIBUTION} {installed}; reinstall the wheel")
    if index["planner_abi"] != ABI_VERSION:
        raise PlannerError(f"{root}: bundle planner ABI {index['planner_abi']}, this package reads {ABI_VERSION}")


def write_bundle(root: Path, dest: Path, extra_flags: Sequence[str] = ()) -> Path:
    """Write the bundle of the checkout ``root`` to ``dest`` (the wheel build): copy the headers and both exports,
    compile the planner for every toolchain, and load each library against the copied manifest before returning."""
    root, dest = Path(root).resolve(), Path(dest)
    if dest.exists():
        raise PlannerError(f"{dest}: exists; a bundle is written once into an empty build tree")
    missing = [str(part) for part in ("Include", *LICENSES, signatures.RELPATH, implementations.RELPATH)
               if not (root / part).exists()]
    if missing:
        raise PlannerError(f"{root}: is not a checkout to bundle; it lacks {missing}")
    shutil.copytree(root / "Include", dest / "Include")
    for notice in LICENSES:
        copy = shutil.copytree if (root / notice).is_dir() else shutil.copy2
        copy(root / notice, dest / notice)
    for export in (signatures.RELPATH, implementations.RELPATH):
        (dest / export).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / export, dest / export)
    manifest = implementations.load_implementations(dest, signatures.load_signatures(dest))
    for toolchain in TOOLCHAINS:
        library = compile_planner(root, toolchain, dest / LIBRARY_DIR / library_name(toolchain),
                                  extra_flags=extra_flags)
        Planner(library, toolchain, manifest)
    index = {"library_version": manifest.library_version, "planner_abi": ABI_VERSION, "toolchains": sorted(TOOLCHAINS)}
    (dest / INDEX).write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dest
