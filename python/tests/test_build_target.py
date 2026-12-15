# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""unmet and render_requirements on the host: the requires evaluation over the real manifest, and the requirement
checks' text and host compile. The cross compiler is exercised by scripts/tests/test_build_target_cross.py."""

import dataclasses
import itertools
import os
import shutil
import subprocess

import pytest

from conftest import ROOT
from ns_cmsis_nn_contracts import ContractError, load_implementations, load_signatures, render_requirements, unmet
from ns_cmsis_nn_contracts import vocabulary as voc

HOST_CC = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")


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


REQUIREMENTS_PACKED_FC = """\
/* ns-cmsis-nn kernel requirements (ns_cmsis_nn_contracts.render_requirements) */
#include "arm_nn_build_target.h"
#if ARM_NN_BUILD_HAS_AUTOVECTORIZE
    #error "ns-cmsis-nn build check: fully_connected_per_channel_packed_s8 requires !autovectorize"
#endif
#if ARM_NN_BUILD_HAS_SINGLE_ROUNDING
    #error "ns-cmsis-nn build check: fully_connected_per_channel_packed_s8 requires !single_rounding"
#endif
#if !ARM_NN_BUILD_HAS_MVEI
    #error "ns-cmsis-nn build check: fully_connected_per_channel_packed_s8 requires mvei"
#endif
"""


def test_render_requirements_text(implementations):
    assert render_requirements([implementations.require("fully_connected_per_channel_packed_s8")]) == \
        REQUIREMENTS_PACKED_FC


def test_render_requirements_checks_route_requirements(implementations):
    # depthwise_conv_3x3_s8 requires nothing itself; its wrapper route requires !mvei.
    assert render_requirements([implementations.require("depthwise_conv_3x3_s8")]).splitlines()[2:] == [
        "#if ARM_NN_BUILD_HAS_MVEI",
        '    #error "ns-cmsis-nn build check: depthwise_conv_3x3_s8 requires !mvei"', "#endif"]


def test_render_requirements_without_implementations():
    assert render_requirements([]).splitlines() == [
        "/* ns-cmsis-nn kernel requirements (ns_cmsis_nn_contracts.render_requirements) */",
        '#include "arm_nn_build_target.h"']


def test_render_requirements_is_deterministic(implementations):
    picked = [implementations.require(i) for i in ("fully_connected_per_channel_packed_s8", "depthwise_conv_s8_opt_3x3",
                                                   "depthwise_conv_s8")]
    first = render_requirements(picked)
    assert render_requirements(list(reversed(picked)) + picked) == first
    assert first.count("#error") == 5
    assert first.index("depthwise_conv_s8_opt_3x3") < first.index("fully_connected_per_channel_packed_s8")


def test_render_requirements_refuses_an_unknown_token(implementations):
    impl = implementations.require("depthwise_conv_s8_opt_3x3")
    corrupt = dataclasses.replace(impl, requires=frozenset({"mvei", "quantum"}))
    with pytest.raises(ContractError, match=r"depthwise_conv_s8_opt_3x3: unknown feature token\(s\) \['quantum'\]"):
        render_requirements([corrupt])


def test_render_requirements_validates_its_argument(implementations):
    impl = implementations.require("depthwise_conv_s8")
    with pytest.raises(TypeError, match="sequence of Implementation"):
        render_requirements(impl)
    with pytest.raises(TypeError, match="sequence of Implementation"):
        render_requirements(["depthwise_conv_s8"])


@pytest.mark.skipif(HOST_CC is None, reason="host C compiler required")
def test_render_requirements_compiles_on_the_host(tmp_path, implementations):
    # The host builds scalar: the !mvei route of depthwise_conv_3x3_s8 holds, the packed kernel's mvei does not.
    def compile_with(impl_id):
        source = tmp_path / f"{impl_id}.c"
        source.write_text(render_requirements([implementations.require(impl_id)]) + "int model_init(void);\n")
        return subprocess.run([HOST_CC, f"-I{ROOT / 'Include'}", "-fsyntax-only", str(source)], capture_output=True,
                              text=True, check=False)

    met = compile_with("depthwise_conv_3x3_s8")
    assert met.returncode == 0, met.stderr
    lacking = compile_with("fully_connected_per_channel_packed_s8")
    assert lacking.returncode != 0
    assert "ns-cmsis-nn build check: fully_connected_per_channel_packed_s8 requires mvei" in lacking.stderr


def test_unknown_implementation_id_is_refused(implementations):
    with pytest.raises(ContractError, match="no such implementation"):
        implementations.require("depthwise_conv_s8_opt_9x9")
