# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""Include/arm_nn_build_target.h against a real cross compiler (arm-none-eabi-gcc): the ARM_NN_BUILD_* values the
header derives per CPU and flag set, one ARM_NN_BUILD_HAS_* per manifest feature token.

Set ARM_NONE_EABI_GCC to pick the compiler; with NS_CMSIS_NN_REQUIRE_CROSS=1 (CI) a missing compiler fails the run
instead of skipping it.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
try:
    import ns_cmsis_nn_contracts  # noqa: F401  (the installed package, in CI)
except ImportError:
    sys.path.insert(0, str(ROOT / "python"))
from ns_cmsis_nn_contracts import vocabulary as voc

GCC = os.environ.get("ARM_NONE_EABI_GCC") or shutil.which("arm-none-eabi-gcc")

M0 = ["-mcpu=cortex-m0"]
M4 = ["-mcpu=cortex-m4", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard"]
M55 = ["-mcpu=cortex-m55", "-mfloat-abi=hard"]
MVE = {"mvei", "dsp", "mvef", "mve_f16"}

# Per flag set: ARM_NN_BUILD_ISA (0 scalar, 1 dsp, 2 mve) and the tokens whose ARM_NN_BUILD_HAS_* is 1.
BUILDS = {
    "m0": (M0, 0, set()),
    "m4": (M4, 1, {"dsp"}),
    "m55-soft": (["-mcpu=cortex-m55"], 1, {"dsp"}),  # soft float ABI: GCC turns MVE off
    "m55-nomve": (["-mcpu=cortex-m55+nomve", "-mfloat-abi=hard"], 1, {"dsp"}),
    "m55-nomve.fp": (["-mcpu=cortex-m55+nomve.fp", "-mfloat-abi=hard"], 2, {"mvei", "dsp"}),
    "m55": (M55, 2, MVE),
    "m55-av": (M55 + ["-DARM_MATH_AUTOVECTORIZE"], 2, {"mvei", "dsp", "autovectorize"}),
    "m55-sr": (M55 + ["-DCMSIS_NN_USE_SINGLE_ROUNDING"], 2, MVE | {"single_rounding"}),
    "m4-sr": (M4 + ["-DCMSIS_NN_USE_SINGLE_ROUNDING"], 1, {"dsp", "single_rounding"}),
    "m4-f32": (M4 + ["-DARM_NN_ENABLE_F32=1"], 1, {"dsp", "f32_api"}),
    "m55-f16": (M55 + ["-DARM_NN_ENABLE_F16"], 2, MVE | {"f16_api"}),
    "m55-f32-f16": (M55 + ["-DARM_NN_ENABLE_F32=1", "-DARM_NN_ENABLE_F16=1"], 2, MVE | {"f32_api", "f16_api"}),
    "m55-f16-only": (M55 + ["-DARM_NN_ENABLE_F32=0", "-DARM_NN_ENABLE_F16=1"], 2, MVE | {"f16_api"}),
}


@pytest.fixture(scope="module")
def gcc():
    if GCC is None:
        if os.environ.get("NS_CMSIS_NN_REQUIRE_CROSS") == "1":
            pytest.fail("NS_CMSIS_NN_REQUIRE_CROSS=1 but arm-none-eabi-gcc is not on PATH (set ARM_NONE_EABI_GCC)")
        pytest.skip("arm-none-eabi-gcc not on PATH")
    return GCC


def derived(gcc, tmp_path, flags) -> dict[str, str]:
    """The ARM_NN_BUILD_ISA, _TOOLCHAIN and _HAS_* values arm_nn_build_target.h gives for ``flags``."""
    macros = {"isa": "ARM_NN_BUILD_ISA", "toolchain": "ARM_NN_BUILD_TOOLCHAIN",
              **{token: f"ARM_NN_BUILD_HAS_{token.upper()}" for token in voc.BASE_FEATURES}}
    source = tmp_path / "probe.c"
    source.write_text('#include "arm_nn_build_target.h"\n' +
                      "".join(f"arm_nn_probe {name} {macro}\n" for name, macro in macros.items()))
    result = subprocess.run([gcc, *flags, f"-I{ROOT / 'Include'}", "-E", "-P", str(source)], capture_output=True,
                            text=True, check=True)
    values = dict(line.split()[1:3] for line in result.stdout.splitlines() if line.startswith("arm_nn_probe "))
    assert set(values) == set(macros), result.stdout
    return values


@pytest.mark.parametrize("build", sorted(BUILDS))
def test_header_derives_the_build(gcc, tmp_path, build):
    flags, isa, features = BUILDS[build]
    values = derived(gcc, tmp_path, flags)
    assert values.pop("isa") == str(isa)
    assert values.pop("toolchain") == "0"  # ARM_NN_TOOLCHAIN_ID_GCC
    assert set(values.values()) <= {"0", "1"}
    assert {token for token, value in values.items() if value == "1"} == features
