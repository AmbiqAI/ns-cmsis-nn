# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
"""The release bundle a wheel carries (open_planner without a checkout), every way a damaged or mismatched bundle is
refused, the package version, and -Werror applying only where NS_CMSIS_NN_PLAN_WERROR=1."""

import json
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

from conftest import PYTHON, ROOT
from ns_cmsis_nn_contracts import (PlannerError, Planner, Target, build_planner, bundle, bundled_planner,
                                   bundled_root, load_implementations, load_signatures, open_planner)
from ns_cmsis_nn_contracts.planner import TOOLCHAINS, WERROR_ENV

needs_cc = pytest.mark.skipif(not (os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")),
                              reason="host C compiler required")
VERSION = json.loads((ROOT / "Tests" / "KernelContracts" / "kernel_implementations.json").read_text())[
    "library_version"]
LAYER = dict(input_dims=(1, 7, 9, 13), filter_dims=(1, 3, 3, 13), output_dims=(1, 7, 9, 13), ch_mult=1,
             padding=(1, 1))


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    return bundle.write_bundle(ROOT, tmp_path_factory.mktemp("wheel") / "_bundle")


@pytest.fixture
def installed(written, tmp_path, monkeypatch):
    """A copy of the written bundle as the installed wheel's, at the manifest's version."""
    copy = shutil.copytree(written, tmp_path / "_bundle")
    monkeypatch.setattr(bundle, "BUNDLE", copy)
    monkeypatch.setattr(bundle.metadata, "version", lambda name: VERSION)
    return copy


def rewrite_index(root, **changes):
    path = root / bundle.INDEX
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


@needs_cc
def test_written_bundle_is_a_minimal_checkout(written):
    assert json.loads((written / bundle.INDEX).read_text()) == {
        "library_version": VERSION, "planner_abi": 1, "toolchains": sorted(TOOLCHAINS)}
    for part in ("Include/arm_nnfunctions.h", "Include/Internal/arm_nn_dispatch.h", "Include/arm_nn_build_target.h",
                 "Tests/KernelContracts/kernel_contracts.json", "Tests/KernelContracts/kernel_implementations.json",
                 "LICENSE", "NOTICE", "LICENSES/LicenseRef-Ambiq-Apollo-SDK.txt", "LICENSES/Apache-2.0.txt"):
        assert (written / part).is_file(), part
    assert not (written / "Planner" / "sources.txt").exists()
    assert not (written / "Source").exists()


@needs_cc
@pytest.mark.parametrize("toolchain", sorted(TOOLCHAINS))
def test_bundle_plans_like_the_checkout(installed, toolchain, tmp_path):
    from_wheel = open_planner(toolchain=toolchain)
    from_checkout = open_planner(ROOT, toolchain, cache_dir=tmp_path / "cache")
    for target in (Target("scalar"), Target("dsp"), Target("mve"), Target("mve", autovectorize=True)):
        a = from_wheel.depthwise_conv_wrapper_s8(target, **LAYER)
        b = from_checkout.depthwise_conv_wrapper_s8(target, **LAYER)
        assert (a.implementation.id, a.ctx_bytes, a.route_name) == (b.implementation.id, b.ctx_bytes, b.route_name)
    assert from_wheel.implementations.library_version == VERSION


@needs_cc
def test_explicit_root_still_builds_from_the_checkout(installed, tmp_path):
    planner = open_planner(ROOT, "gcc", cache_dir=tmp_path / "cache")
    assert planner.implementations.path.is_relative_to(ROOT)


def test_no_bundle_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(bundle, "BUNDLE", tmp_path / "absent")
    assert bundled_root() is None
    with pytest.raises(PlannerError, match="carries no prebuilt planner"):
        open_planner()


@needs_cc
def test_compiler_options_are_refused_without_a_root(installed, tmp_path):
    with pytest.raises(ValueError, match="cc and cache_dir"):
        open_planner(cc="cc")
    with pytest.raises(ValueError, match="cc and cache_dir"):
        open_planner(cache_dir=tmp_path)


def test_unknown_toolchain_is_refused():
    with pytest.raises(ValueError, match="toolchain"):
        bundle.library_name("iar")


@needs_cc
def test_missing_library_is_refused(installed):
    (installed / bundle.LIBRARY_DIR / bundle.library_name("armclang")).unlink()
    open_planner(toolchain="gcc")
    with pytest.raises(PlannerError, match="missing; reinstall"):
        open_planner(toolchain="armclang")


@needs_cc
def test_toolchain_absent_from_the_index_is_refused(installed):
    rewrite_index(installed, toolchains=["gcc"])
    with pytest.raises(PlannerError, match="no planner for armclang"):
        bundled_planner("armclang")


@needs_cc
@pytest.mark.parametrize("damage", ["", "not json", "[]", '{"library_version": "1.0.0"}'])
def test_damaged_index_is_refused(installed, damage):
    (installed / bundle.INDEX).write_text(damage)
    with pytest.raises(PlannerError, match="reinstall the wheel"):
        open_planner()


@needs_cc
def test_missing_index_is_refused(installed):
    (installed / bundle.INDEX).unlink()
    with pytest.raises(PlannerError, match="cannot be read"):
        open_planner()


@needs_cc
def test_installed_version_mismatch_is_refused(installed, monkeypatch):
    monkeypatch.setattr(bundle.metadata, "version", lambda name: "0.0.1")
    with pytest.raises(PlannerError, match="installed ns-cmsis-nn-contracts 0.0.1"):
        open_planner()


@needs_cc
def test_dev_build_of_the_bundled_release_is_accepted(installed, monkeypatch):
    monkeypatch.setattr(bundle.metadata, "version", lambda name: VERSION + bundle.DEV_SUFFIX)
    assert open_planner().implementations.library_version == VERSION


@needs_cc
def test_index_version_mismatch_is_refused(installed):
    rewrite_index(installed, library_version="0.0.1")
    with pytest.raises(PlannerError, match="bundle 0.0.1"):
        open_planner()


@needs_cc
def test_bundle_outside_an_installed_distribution_is_refused(installed, monkeypatch):
    def absent(name):
        raise bundle.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(bundle.metadata, "version", absent)
    with pytest.raises(PlannerError, match="outside an installed"):
        open_planner()


@needs_cc
def test_index_abi_mismatch_is_refused(installed):
    rewrite_index(installed, planner_abi=2)
    with pytest.raises(PlannerError, match="planner ABI 2"):
        open_planner()


@needs_cc
def test_library_of_the_other_toolchain_is_refused(installed):
    lib = installed / bundle.LIBRARY_DIR
    shutil.copy2(lib / bundle.library_name("armclang"), lib / bundle.library_name("gcc"))
    with pytest.raises(PlannerError, match="built for toolchain 1, asked for gcc"):
        open_planner(toolchain="gcc")


def test_write_bundle_refuses_an_existing_destination(tmp_path):
    (tmp_path / "_bundle").mkdir()
    with pytest.raises(PlannerError, match="exists"):
        bundle.write_bundle(ROOT, tmp_path / "_bundle")


def with_licenses(tree):
    for notice in bundle.LICENSES:
        copy = shutil.copytree if (ROOT / notice).is_dir() else shutil.copy2
        copy(ROOT / notice, tree / notice)
    return tree


@pytest.mark.parametrize("part", ["LICENSES", "NOTICE", "Tests/KernelContracts/kernel_implementations.json"])
def test_write_bundle_refuses_an_incomplete_checkout(tree, tmp_path, part):
    with_licenses(tree)
    target = tree / part
    shutil.rmtree(target) if target.is_dir() else target.unlink()
    with pytest.raises(PlannerError, match="is not a checkout to bundle"):
        bundle.write_bundle(tree, tmp_path / "_bundle")
    assert not (tmp_path / "_bundle").exists()


@needs_cc
def test_write_bundle_fails_on_a_broken_planner(tree, tmp_path):
    with_licenses(tree)
    (tree / "Planner" / "src" / "arm_nn_plan.c").write_text("#error broken on purpose\n")
    with pytest.raises(PlannerError, match="broken on purpose"):
        bundle.write_bundle(tree, tmp_path / "_bundle")
    assert not (tmp_path / "_bundle" / bundle.INDEX).exists()


def recording_cc(tmp_path):
    """A compiler that records each invocation's arguments and fails the build."""
    record = tmp_path / "argv.jsonl"
    script = tmp_path / "recording_cc"
    script.write_text(f"#!{sys.executable}\n" + textwrap.dedent(f"""
        import json, sys
        open({str(record)!r}, "a").write(json.dumps(sys.argv[1:]) + "\\n")
        if sys.argv[1:] == ["--version"]:
            print("recording cc 1.0")
            sys.exit(0)
        sys.exit(1)
    """))
    script.chmod(0o755)
    return script, record


def compile_flags(record):
    calls = [json.loads(line) for line in record.read_text().splitlines()]
    return [argv for argv in calls if argv != ["--version"]][-1]


@pytest.mark.skipif(os.name != "posix", reason="the recording compiler is a script")
@pytest.mark.parametrize("value, werror", [(None, False), ("0", False), ("", False), ("1", True)])
def test_werror_only_where_asked(tree, tmp_path, monkeypatch, value, werror):
    if value is None:
        monkeypatch.delenv(WERROR_ENV, raising=False)
    else:
        monkeypatch.setenv(WERROR_ENV, value)
    cc, record = recording_cc(tmp_path)
    with pytest.raises(PlannerError, match="building the planner failed"):
        build_planner(tree, "gcc", cc=str(cc), cache_dir=tmp_path / "cache")
    assert ("-Werror" in compile_flags(record)) is werror


@pytest.mark.parametrize("value", ["yes", "true", "2", " 1"])
def test_werror_setting_is_validated(tree, tmp_path, monkeypatch, value):
    monkeypatch.setenv(WERROR_ENV, value)
    with pytest.raises(PlannerError, match=WERROR_ENV):
        build_planner(tree, "gcc", cache_dir=tmp_path / "cache")


def setup_py(*args, env=None):
    pytest.importorskip("setuptools.command.bdist_wheel", reason="setuptools >= 77 required")
    return subprocess.run([sys.executable, "setup.py", *args], cwd=PYTHON, capture_output=True, text=True,
                          env={**os.environ, **(env or {})})


@pytest.mark.parametrize("env, version", [
    ({}, VERSION + bundle.DEV_SUFFIX),
    ({"NS_CMSIS_NN_CONTRACTS_BUNDLE": "1"}, VERSION + bundle.DEV_SUFFIX),
    ({"NS_CMSIS_NN_CONTRACTS_BUNDLE": "1", "NS_CMSIS_NN_CONTRACTS_RELEASE": "0"}, VERSION + bundle.DEV_SUFFIX),
    ({"NS_CMSIS_NN_CONTRACTS_BUNDLE": "1", "NS_CMSIS_NN_CONTRACTS_RELEASE": "1"}, VERSION),
])
def test_only_a_release_build_carries_the_release_version(env, version):
    result = setup_py("--version", env={"NS_CMSIS_NN_CONTRACTS_BUNDLE": "", "NS_CMSIS_NN_CONTRACTS_RELEASE": "",
                                        **env})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == version


def test_release_build_needs_the_bundle():
    result = setup_py("--version", env={"NS_CMSIS_NN_CONTRACTS_BUNDLE": "", "NS_CMSIS_NN_CONTRACTS_RELEASE": "1"})
    assert result.returncode != 0
    assert "NS_CMSIS_NN_CONTRACTS_RELEASE=1 needs NS_CMSIS_NN_CONTRACTS_BUNDLE=1" in result.stderr


@pytest.mark.parametrize("name", ["NS_CMSIS_NN_CONTRACTS_BUNDLE", "NS_CMSIS_NN_CONTRACTS_RELEASE"])
@pytest.mark.parametrize("value", ["yes", "2"])
def test_build_settings_are_validated(name, value):
    result = setup_py("--version", env={name: value})
    assert result.returncode != 0
    assert name in result.stderr


@needs_cc
def test_loaders_read_the_bundle(written):
    implementations = load_implementations(written, load_signatures(written))
    Planner(written / bundle.LIBRARY_DIR / bundle.library_name("gcc"), "gcc", implementations)


@needs_cc
def test_bundled_build_can_be_repeated(tmp_path):
    out = tmp_path / "build_lib"
    stale = out / "ns_cmsis_nn_contracts" / "_bundle" / "stale"
    stale.parent.mkdir(parents=True)
    stale.write_text("left by an earlier, failed build")
    for _ in range(2):
        result = setup_py("build_py", "--build-lib", str(out), env={"NS_CMSIS_NN_CONTRACTS_BUNDLE": "1"})
        assert result.returncode == 0, result.stderr
    assert not stale.exists()
    assert json.loads((stale.parent / bundle.INDEX).read_text())["library_version"] == VERSION
