# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""The package version is the ns-cmsis-nn release (the manifest's ``library_version``). With
``NS_CMSIS_NN_CONTRACTS_BUNDLE=1`` (the release wheels) the build also writes the release data and the prebuilt
planner libraries into the package and tags the wheel for the platform; without it the package stays pure Python and
plans from a checkout. Only a release build (``NS_CMSIS_NN_CONTRACTS_RELEASE=1``, bundled) carries the release version;
any other build is ``<release>.post0.dev0``, after the release its manifest names and before the next."""

import json
import os
import re
import shlex
import shutil
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = ROOT / "Tests" / "KernelContracts" / "kernel_implementations.json"
BUNDLE_ENV = "NS_CMSIS_NN_CONTRACTS_BUNDLE"
RELEASE_ENV = "NS_CMSIS_NN_CONTRACTS_RELEASE"
sys.path.insert(0, str(HERE))
from ns_cmsis_nn_contracts.bundle import DEV_SUFFIX  # noqa: E402


def _flag(name: str) -> bool:
    value = os.environ.get(name, "")
    if value not in ("", "0", "1"):
        raise SystemExit(f"{name}={value!r}; expected 0 or 1")
    return value == "1"


def _bundling() -> bool:
    return _flag(BUNDLE_ENV)


def _releasing() -> bool:
    releasing, bundling = _flag(RELEASE_ENV), _bundling()
    if releasing and not bundling:
        raise SystemExit(f"{RELEASE_ENV}=1 needs {BUNDLE_ENV}=1: a release wheel carries the bundle")
    return releasing


def _version() -> str:
    if MANIFEST.is_file():
        version = json.loads(MANIFEST.read_text(encoding="utf-8")).get("library_version")
        source = MANIFEST
    else:
        pkg_info = HERE / "PKG-INFO"
        if not pkg_info.is_file():
            raise SystemExit(f"{MANIFEST} is missing: build from an ns-cmsis-nn checkout")
        match = re.search(r"^Version: (\S+)$", pkg_info.read_text(encoding="utf-8"), re.M)
        version, source = match and match.group(1), pkg_info
        if version and version.endswith(DEV_SUFFIX):  # an sdist of a build that was not a release
            version = version[: -len(DEV_SUFFIX)]
    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise SystemExit(f"{source}: version {version!r} is not MAJOR.MINOR.PATCH")
    return version if _releasing() else version + DEV_SUFFIX


class BuildPy(build_py):
    def run(self):
        super().run()
        if not _bundling():
            return
        if not MANIFEST.is_file():
            raise SystemExit(f"{BUNDLE_ENV}=1 needs the ns-cmsis-nn checkout around {HERE}")
        from ns_cmsis_nn_contracts.bundle import write_bundle

        # cibuildwheel's macOS cross and universal2 builds name their architectures in ARCHFLAGS.
        extra = shlex.split(os.environ.get("ARCHFLAGS", "")) if sys.platform == "darwin" else []
        dest = Path(self.build_lib) / "ns_cmsis_nn_contracts" / "_bundle"
        # build_lib survives between builds, and a failed build leaves a partial bundle: always write it afresh.
        shutil.rmtree(dest, ignore_errors=True)
        write_bundle(ROOT, dest, extra_flags=extra)


class BundledDistribution(Distribution):
    def has_ext_modules(self):
        return _bundling()


class BdistWheel(bdist_wheel):
    """A bundled wheel holds native libraries that any CPython 3 loads through ctypes: py3-none-<platform>."""

    def get_tag(self):
        python, abi, platform = super().get_tag()
        return ("py3", "none", platform) if _bundling() else (python, abi, platform)


_releasing()  # an invalid setting fails every command, not only the ones that read it
setup(version=_version(), distclass=BundledDistribution, cmdclass={"build_py": BuildPy, "bdist_wheel": BdistWheel})
