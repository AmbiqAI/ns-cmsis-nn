# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""An installed release wheel plans with no checkout and no host compiler (the wheel build's test step, on every
platform). NS_CMSIS_NN_REQUIRE_BUNDLE=1 turns the skip of an install without a bundle into a failure."""

import os
from importlib import metadata

import pytest

from ns_cmsis_nn_contracts import Target, bundled_root, open_planner
from ns_cmsis_nn_contracts.bundle import DEV_SUFFIX, DISTRIBUTION

from conftest import licence_files

REQUIRED = os.environ.get("NS_CMSIS_NN_REQUIRE_BUNDLE") == "1"
# Set by the wheel build: only a release build carries the release version. Unset, open_planner()'s own version
# check is the only one.
RELEASE = os.environ.get("NS_CMSIS_NN_CONTRACTS_RELEASE")
pytestmark = pytest.mark.skipif(bundled_root() is None and not REQUIRED, reason="not a release wheel install")


@pytest.mark.parametrize("toolchain", ["gcc", "armclang"])
def test_installed_wheel_plans_without_a_compiler(toolchain, monkeypatch):
    assert bundled_root() is not None, "NS_CMSIS_NN_REQUIRE_BUNDLE=1 but the installed package carries no bundle"
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("CC", "/nonexistent/cc")
    planner = open_planner(toolchain=toolchain)
    release = planner.implementations.library_version
    if RELEASE is not None:
        assert metadata.version(DISTRIBUTION) == (release if RELEASE == "1" else release + DEV_SUFFIX)
    for target in (Target("scalar"), Target("dsp"), Target("mve"), Target("mve", single_rounding=True)):
        plan = planner.depthwise_conv_wrapper_s8(target, input_dims=(1, 7, 9, 13), filter_dims=(1, 3, 3, 13),
                                                 output_dims=(1, 7, 9, 13), ch_mult=1, padding=(1, 1))
        assert plan.implementation is not None and plan.route_name
    packed = planner.fully_connected_wrapper_s8(Target("mve"), input_dims=(1, 1, 1, 24), filter_dims=(24, 1, 1, 5),
                                                output_dims=(1, 1, 1, 5), per_channel=True)
    assert packed.implementation is not None


def test_installed_wheel_carries_the_licence_files():
    shipped = {str(path) for path in metadata.files(DISTRIBUTION) or [] if ".dist-info/licenses/" in str(path)}
    for name in licence_files(bundled_root()):
        assert any(path.endswith(f".dist-info/licenses/{name}") for path in shipped), (name, sorted(shipped))
