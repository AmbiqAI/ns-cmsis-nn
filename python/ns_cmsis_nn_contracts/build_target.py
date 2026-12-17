# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""The build features an implementation requires (RFC #829).

``unmet`` says which ``requires`` tokens of an implementation a build with given features lacks.
``Include/arm_nn_build_target.h`` derives the same features in C, one ARM_NN_BUILD_HAS_* macro per token.
"""

from __future__ import annotations

from typing import Iterable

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
