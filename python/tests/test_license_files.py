# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""The licence files the wheel's dist-info carries are the repository's own, and the SPDX-named copy of the Ambiq
licence is the LICENSE the packs ship (#483 changed one and not the other)."""

import pytest

from conftest import PYTHON, ROOT

# Every file pyproject.toml's license-files packages, so a new LICENSES/*.txt is compared too.
FILES = ["LICENSE", "NOTICE"] + sorted(f"LICENSES/{path.name}" for path in (ROOT / "LICENSES").glob("*.txt"))


@pytest.mark.parametrize("name", FILES)
def test_package_licence_file_is_the_repository_copy(name):
    assert (PYTHON / name).read_bytes() == (ROOT / name).read_bytes(), f"copy {ROOT / name} to {PYTHON / name}"


def test_package_carries_every_repository_licence():
    def names(root):
        return sorted(path.name for path in (root / "LICENSES").glob("*.txt"))
    assert names(PYTHON) == names(ROOT)


def test_spdx_licence_text_is_the_root_licence():
    assert (ROOT / "LICENSES" / "LicenseRef-Ambiq-Apollo-SDK.txt").read_bytes() == (ROOT / "LICENSE").read_bytes()
