# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
import shutil
import sys
from pathlib import Path

import pytest

PYTHON = Path(__file__).resolve().parents[1]
ROOT = PYTHON.parent
try:
    import ns_cmsis_nn_contracts  # noqa: F401  (the installed package, in CI)
except ImportError:
    sys.path.insert(0, str(PYTHON))


def licence_files(root: Path) -> list:
    """The files under root that bundle.LICENSES names (and pyproject.toml's license-files), as POSIX paths."""
    from ns_cmsis_nn_contracts.bundle import LICENSES
    paths = [root / name for name in LICENSES if (root / name).is_file()]
    paths += [path for name in LICENSES if (root / name).is_dir() for path in (root / name).glob("*.txt")]
    return sorted(path.relative_to(root).as_posix() for path in paths)


@pytest.fixture
def tree(tmp_path):
    """A copy of the checkout's contracts, headers and planner sources that a test may corrupt."""
    root = tmp_path / "tree"
    for part in ("Include", "Planner", "Tests/KernelContracts"):
        shutil.copytree(ROOT / part, root / part, ignore=shutil.ignore_patterns("*.yaml"))
    for line in (ROOT / "Planner" / "sources.txt").read_text().splitlines():
        if line.startswith("Source/"):
            (root / line).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / line, root / line)
    return root
