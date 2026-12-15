# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""The build features an implementation requires (RFC #829).

``unmet`` says which ``requires`` tokens of an implementation a build with given features lacks, and
``render_requirements`` writes the C block that stops a firmware build lacking one, through the ARM_NN_BUILD_HAS_*
macros of ``Include/arm_nn_build_target.h``.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from . import vocabulary as voc
from .errors import ContractError
from .implementations import Implementation


def _tokens(implementation: Implementation) -> frozenset[str]:
    routed = implementation.record.get("routed_by")
    route_requires = routed.get("requires", []) if isinstance(routed, dict) else []
    tokens = frozenset(implementation.requires) | frozenset(route_requires)
    unknown = sorted(t for t in tokens if t.lstrip("!") not in voc.BASE_FEATURES)
    if unknown:
        raise ContractError(f"{implementation.id}: unknown feature token(s) {unknown}")
    return tokens


def unmet(implementation: Implementation, features: Iterable[str]) -> tuple[str, ...]:
    """The tokens of the implementation's ``requires`` and its route's ``requires`` that a build with ``features``
    (positive tokens of ``vocabulary.BASE_FEATURES``) does not satisfy, sorted; empty when the build can run it."""
    features = frozenset(features)
    unknown = sorted(features - set(voc.BASE_FEATURES))
    if unknown:
        raise ValueError(f"features {unknown} are not manifest feature tokens")
    return tuple(sorted(t for t in _tokens(implementation) if (t.lstrip("!") in features) == t.startswith("!")))


def render_requirements(implementations: Sequence[Implementation]) -> str:
    """C for generated code that stops a build lacking a ``requires`` token of ``implementations``: the include of
    arm_nn_build_target.h, then per implementation (sorted by id) and token, its own and its route's, an #if on the
    token's ARM_NN_BUILD_HAS_* macro with a named #error. A ``!`` token needs the feature off.

    Raises ContractError when an implementation names a token the manifest vocabulary does not define.
    """
    if isinstance(implementations, Implementation) or not all(isinstance(i, Implementation) for i in implementations):
        raise TypeError("implementations must be a sequence of Implementation")
    lines = [
        "/* ns-cmsis-nn kernel requirements (ns_cmsis_nn_contracts.render_requirements) */",
        '#include "arm_nn_build_target.h"',
    ]
    for impl in sorted({i.id: i for i in implementations}.values(), key=lambda i: i.id):
        for token in sorted(_tokens(impl)):
            macro = f"ARM_NN_BUILD_HAS_{token.lstrip('!').upper()}"
            lines += [f"#if {macro}" if token.startswith("!") else f"#if !{macro}",
                      f'    #error "ns-cmsis-nn build check: {impl.id} requires {token}"', "#endif"]
    return "\n".join(lines) + "\n"
