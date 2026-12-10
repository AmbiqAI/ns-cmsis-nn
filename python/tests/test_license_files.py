# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""The licence files the wheel's dist-info carries are the repository's own, and the SPDX-named copy of the Ambiq
licence is the LICENSE the packs ship (#483 changed one and not the other)."""

import pytest

from conftest import PYTHON, ROOT, licence_files


def test_package_carries_every_repository_licence():
    assert licence_files(PYTHON) == licence_files(ROOT)


@pytest.mark.parametrize("name", licence_files(ROOT))
def test_package_licence_file_is_the_repository_copy(name):
    assert (PYTHON / name).read_bytes() == (ROOT / name).read_bytes(), f"copy {ROOT / name} to {PYTHON / name}"


def test_spdx_licence_text_is_the_root_licence():
    assert (ROOT / "LICENSES" / "LicenseRef-Ambiq-Apollo-SDK.txt").read_bytes() == (ROOT / "LICENSE").read_bytes()
