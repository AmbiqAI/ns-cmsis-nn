# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""ns-cmsis-nn's kernel contracts for consumers (helia-core-tester, heliaAOT): one reader of the signature export, the
implementation manifest and the host planner of an ns-cmsis-nn checkout or of the release a wheel carries
(RFC #829)."""

from pathlib import Path
from typing import Optional

from .build_target import BuildTarget, probe_compiler, render_requirements, stamp_name, unmet
from . import bundle
from .bundle import bundled_planner, bundled_root, check_version
from .errors import BuildTargetError, ContractError, ContractSchemaError, PlannerError, PlanRefused
from .implementations import Buffer, Implementation, ImplementationSet, PrepareStep, load_implementations
from .planner import Plan, Planner, Target, build_planner, route_enums
from .signatures import FunctionDecl, ParamDecl, SignatureSet, load_signatures

__all__ = [
    "Buffer", "BuildTarget", "BuildTargetError", "ContractError", "ContractSchemaError", "FunctionDecl",
    "Implementation", "ImplementationSet", "ParamDecl", "Plan", "PlanRefused", "Planner", "PlannerError",
    "PrepareStep", "SignatureSet", "Target", "build_planner", "bundled_planner", "bundled_root",
    "load_implementations", "load_signatures", "open_planner", "probe_compiler", "render_requirements", "route_enums",
    "stamp_name", "unmet",
]


def open_planner(root: Optional[Path] = None, toolchain: str = "gcc", cc: Optional[str] = None,
                 cache_dir: Optional[Path] = None) -> Planner:
    """The planner for ``toolchain``, bound to the manifest and signature export beside it.

    Without ``root`` it is the release the installed wheel carries, prebuilt; with ``root`` it is that checkout's,
    built with the host C compiler (``cc``) and cached (``cache_dir``).
    """
    if root is None:
        if cc is not None or cache_dir is not None:
            raise ValueError("cc and cache_dir apply to a checkout root; the wheel's planner is prebuilt")
        library = bundled_planner(toolchain)
        root = bundled_root()
        implementations = load_implementations(root, load_signatures(root))
        check_version(root, implementations.library_version)
        return Planner(library, toolchain, implementations)
    signatures = load_signatures(Path(root))
    implementations = load_implementations(Path(root), signatures)
    return Planner(build_planner(root, toolchain, cc=cc, cache_dir=cache_dir), toolchain, implementations)
