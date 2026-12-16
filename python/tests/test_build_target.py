# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""unmet on the host: the requires evaluation over the real manifest. scripts/tests/test_build_target_cross.py holds
Include/arm_nn_build_target.h to the same tokens with the cross compiler."""

import dataclasses
import itertools

import pytest

from conftest import ROOT
from ns_cmsis_nn_contracts import ContractError, load_implementations, load_signatures, unmet
from ns_cmsis_nn_contracts import vocabulary as voc


@pytest.fixture(scope="module")
def implementations():
    return load_implementations(ROOT, load_signatures(ROOT))


MVE = frozenset({"mvei", "dsp", "mvef", "mve_f16"})


@pytest.mark.parametrize("impl_id, features, expected", [
    ("depthwise_conv_s8_opt_3x3", MVE, ()),
    ("depthwise_conv_s8_opt_3x3", {"dsp"}, ("mvei",)),
    ("depthwise_conv_s8_opt_3x3", MVE | {"autovectorize"}, ("!autovectorize",)),
    ("depthwise_conv_3x3_s8", MVE, ("!mvei",)),
    ("depthwise_conv_3x3_s8", {"dsp"}, ()),
    ("fully_connected_per_channel_packed_s8", MVE | {"single_rounding"}, ("!single_rounding",)),
    ("fully_connected_per_channel_packed_s8", {"autovectorize", "single_rounding"},
     ("!autovectorize", "!single_rounding", "mvei")),
    ("depthwise_conv_s8", frozenset(), ()),
])
def test_unmet(implementations, impl_id, features, expected):
    assert unmet(implementations.require(impl_id), features) == expected


def test_unmet_is_consistent_over_every_record_and_build(implementations):
    for impl in implementations.implementations.values():
        tokens = set(impl.requires) | set(impl.record["routed_by"]["requires"] if impl.wrapper else [])
        for size in range(len(voc.BASE_FEATURES) + 1):
            for features in itertools.combinations(voc.BASE_FEATURES, size):
                result = unmet(impl, features)
                assert list(result) == sorted(result) and set(result) <= tokens
                assert all((t.lstrip("!") in features) == t.startswith("!") for t in result)
                assert all((t.lstrip("!") in features) != t.startswith("!") for t in tokens - set(result))


def test_unmet_refuses_unknown_tokens(implementations):
    impl = implementations.require("depthwise_conv_s8_opt_3x3")
    with pytest.raises(ValueError, match=r"\['quantum'\] are not manifest feature tokens"):
        unmet(impl, {"mvei", "quantum"})
    with pytest.raises(ValueError, match="are not manifest feature tokens"):
        unmet(impl, {"!mvei"})
    corrupt = dataclasses.replace(impl, requires=frozenset({"mvei", "quantum"}))
    with pytest.raises(ContractError, match="unknown feature token"):
        unmet(corrupt, MVE)


def test_unknown_implementation_id_is_refused(implementations):
    with pytest.raises(ContractError, match="no such implementation"):
        implementations.require("depthwise_conv_s8_opt_9x9")
