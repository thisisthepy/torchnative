"""The free-threaded wheel variant (issue #51): `cp315-cp315t`, beside the abi3 one.

`scripts/wheel/build.py --abi ft` builds a second wheel for CPython 3.15t. The
abi3 wheel cannot load there (a free-threaded interpreter has no stable ABI),
so the extension is built without `abi3` and carries a version-pinned name and
tag. Everything version-shaped is read out of the target interpreter's
sysconfig (`Py_GIL_DISABLED`, `VERSION`, `SOABI`, `EXT_SUFFIX`), the same way
the abi3 path reads its platform tag out of a target CPython, so nothing is
hand-written.

What this suite checks, and what each check cannot see:

* **Derivation** (`scripts/wheel/ftabi.py`), from fake sysconfig dicts for
  Linux, macOS and Windows: tag, extension suffix and archive member. It cannot
  see whether a real 3.15t interpreter agrees; that is `test_freethreaded.py`'s
  subprocess, which needs a 3.15t install.
* **The refusals by name**: a GIL interpreter, a missing `Py_GIL_DISABLED`, an
  inconsistent suffix, and every target that has no 3.15t interpreter.
* **build.py wiring**: `--abi ft` reaches those refusals before any build.
* **The workflow**: the `build-ft` job exists, covers exactly the targets that
  can be derived, fetches the pinned python-build-standalone freethreaded
  archive, and `collect` names the ft wheels.

What none of it can see: that a built wheel loads on a device. iOS and Android
x86_64 are refused, so they are not even "builds". Android arm64 is derived from
python-multiplatform's 3.15t prefix and built locally only (#437); that it loads
is examples/android's run on a phone.
"""

import os
import pathlib
import re
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "_support"))
import _skip  # noqa: E402

REPO = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path.insert(0, str(REPO / "scripts" / "wheel"))

import ftabi  # noqa: E402

WORKFLOW = REPO / ".github/workflows/publish-pypi.yml"
BUILD_PY = REPO / "scripts/wheel/build.py"

LINUX = {"Py_GIL_DISABLED": 1, "VERSION": "3.15", "SOABI": "cpython-315t-x86_64-linux-gnu",
         "EXT_SUFFIX": ".cpython-315t-x86_64-linux-gnu.so"}
MACOS = {"Py_GIL_DISABLED": 1, "VERSION": "3.15", "SOABI": "cpython-315t-darwin",
         "EXT_SUFFIX": ".cpython-315t-darwin.so"}
WINDOWS = {"Py_GIL_DISABLED": 1, "VERSION": "3.15", "SOABI": "cp315t-win_amd64",
           "EXT_SUFFIX": ".cp315t-win_amd64.pyd"}


def _refusal(variables):
    try:
        ftabi.ft_identity(variables)
    except ftabi.FtRefusal as exc:
        return str(exc)
    raise AssertionError(f"{variables} was accepted")


# ----------------------------------------------------------- derivation

def test_linux_identity_comes_from_the_interpreters_sysconfig():
    ident = ftabi.ft_identity(LINUX)
    assert ident.python_tag == "cp315", ident
    assert ident.abi_tag == "cp315t", ident
    assert ident.tag_prefix == "cp315-cp315t", ident
    assert ident.ext_suffix == ".cpython-315t-x86_64-linux-gnu.so", ident
    assert ident.member == "torch/_C.cpython-315t-x86_64-linux-gnu.so", ident


def test_macos_member_is_the_darwin_suffix():
    assert ftabi.ft_identity(MACOS).member == "torch/_C.cpython-315t-darwin.so"


def test_windows_member_is_a_pyd():
    ident = ftabi.ft_identity(WINDOWS)
    assert ident.member == "torch/_C.cp315t-win_amd64.pyd", ident
    assert ident.tag_prefix == "cp315-cp315t", ident


def test_the_tag_follows_the_version_not_a_constant():
    """A 3.16t interpreter must produce cp316, not a hard-coded cp315."""
    v = {"Py_GIL_DISABLED": 1, "VERSION": "3.16", "SOABI": "cpython-316t-darwin",
         "EXT_SUFFIX": ".cpython-316t-darwin.so"}
    assert ftabi.ft_identity(v).tag_prefix == "cp316-cp316t"


def test_value_may_be_the_string_one():
    """`sysconfig.get_config_var` returns int on POSIX; a pickled dict may not."""
    assert ftabi.ft_identity({**LINUX, "Py_GIL_DISABLED": "1"}).abi_tag == "cp315t"


# ------------------------------------------------------------- refusals

def test_a_gil_interpreter_is_refused_by_name():
    msg = _refusal({**LINUX, "Py_GIL_DISABLED": 0,
                    "SOABI": "cpython-315-x86_64-linux-gnu",
                    "EXT_SUFFIX": ".cpython-315-x86_64-linux-gnu.so"})
    assert "not free-threaded" in msg and "Py_GIL_DISABLED" in msg, msg


def test_a_missing_py_gil_disabled_is_refused_not_assumed_false_or_true():
    v = dict(LINUX)
    del v["Py_GIL_DISABLED"]
    msg = _refusal(v)
    assert "Py_GIL_DISABLED" in msg, msg
    assert _refusal({**LINUX, "Py_GIL_DISABLED": None}), "None was accepted"


def test_a_suffix_that_disagrees_with_the_version_is_refused():
    msg = _refusal({**LINUX, "EXT_SUFFIX": ".cpython-314t-x86_64-linux-gnu.so"})
    assert "EXT_SUFFIX" in msg and "315t" in msg, msg


def test_a_soabi_that_disagrees_with_the_version_is_refused():
    msg = _refusal({**LINUX, "SOABI": "cpython-315-x86_64-linux-gnu"})
    assert "SOABI" in msg and "315t" in msg, msg


def test_an_abi3_suffix_is_refused():
    """`.abi3.so` would mean the abi3 build, which cannot load on 3.15t."""
    msg = _refusal({**LINUX, "EXT_SUFFIX": ".abi3.so"})
    assert "EXT_SUFFIX" in msg, msg


def test_every_target_is_either_derivable_or_refused_by_name():
    import build  # noqa: E402
    keys = {"host", *build.TARGETS}
    derivable, refused = set(ftabi.FT_TARGETS), set(ftabi.FT_REFUSALS)
    assert not derivable & refused, derivable & refused
    assert derivable | refused == keys, (
        f"unclassified: {sorted(keys - derivable - refused)}; "
        f"stale: {sorted((derivable | refused) - keys)}")
    for key, why in ftabi.FT_REFUSALS.items():
        assert why.strip() and "3.15t" in why, (key, why)


def test_android_x86_64_names_why_it_is_refused():
    assert "free-threaded" in ftabi.FT_REFUSALS["android-x86_64"]


def test_ios_device_is_derivable_and_links_the_framework():
    """examples/ios on an iPhone (#437). The four values are the ios-arm64 slice's own
    (`_sysconfigdata_t_ios_arm64-iphoneos.py`, the archive of `IOS_SIM_FT` below)."""
    assert "ios-arm64" in ftabi.FT_TARGETS
    ident = ftabi.ft_identity({"Py_GIL_DISABLED": 1, "VERSION": "3.15", "SOABI": "cpython-315t-iphoneos",
                               "EXT_SUFFIX": ".cpython-315t-iphoneos.so"})
    assert ident.tag_prefix == "cp315-cp315t", ident
    assert ident.member == "torch/_C.cpython-315t-iphoneos.so", ident
    assert "ios_ft_prefix.py --device" in ftabi.FT_PREFIX_HINTS["ios-arm64"]
    cmd = ftabi.FT_REBUILD_HINTS["ios-arm64"]
    assert "--target aarch64-apple-ios " in cmd and "TORCHNATIVE_PYTHON_FRAMEWORK_DIR=" in cmd, cmd


#: python-multiplatform's iOS 3.15t XCframework (release cpython-3.15.0t-mobile,
#: `python-3.15.0t-iOS-XCframework.tar.gz`, sha256 b8c0a4b3...e6b5), simulator slice,
#: measured 2026-11-27 from `lib-arm64/python3.15t/_sysconfigdata_t_ios_arm64-iphonesimulator.py`.
IOS_SIM_FT = {"Py_GIL_DISABLED": 1, "VERSION": "3.15",
              "SOABI": "cpython-315t-iphonesimulator",
              "EXT_SUFFIX": ".cpython-315t-iphonesimulator.so",
              "MULTIARCH": "arm64-iphonesimulator", "IPHONEOS_DEPLOYMENT_TARGET": "13.0"}


def test_ios_simulator_is_derivable_from_python_multiplatforms_xcframework():
    """The app runtime the toolchain plugin embeds on iOS is CPython 3.15t (toolchain,
    2026-11-27), so examples/ios needs a cp315t simulator wheel (#437)."""
    assert "ios-arm64-sim" in ftabi.FT_TARGETS
    assert "ios-arm64-sim" not in ftabi.FT_REFUSALS
    ident = ftabi.ft_identity(IOS_SIM_FT)
    assert ident.tag_prefix == "cp315-cp315t", ident
    assert ident.member == "torch/_C.cpython-315t-iphonesimulator.so", ident
    hint = ftabi.FT_PREFIX_HINTS["ios-arm64-sim"]
    assert "python-3.15.0t-iOS-XCframework.tar.gz" in hint and "b8c0a4b32d31738f" in hint, hint
    cmd = ftabi.FT_REBUILD_HINTS["ios-arm64-sim"]
    assert "--target aarch64-apple-ios-sim" in cmd and "--no-default-features" in cmd, cmd


#: python-multiplatform's Android 3.15t prefix (`python-3.15.0t-aarch64-linux-android.tar.gz`,
#: sha256 pinned in its `python-checksums.properties`), measured 2026-11-25: the four
#: variables `ft_identity` reads, plus the two the Android tag reads.
ANDROID_FT = {"Py_GIL_DISABLED": 1, "VERSION": "3.15",
              "SOABI": "cpython-315t-aarch64-linux-android",
              "EXT_SUFFIX": ".cpython-315t-aarch64-linux-android.so",
              "ANDROID_API_LEVEL": 24, "MULTIARCH": "aarch64-linux-android"}


def test_android_arm64_is_derivable_from_python_multiplatforms_prefix():
    """The app runtime of examples/android is CPython 3.15.0t only (toolchain's
    `PythonSdk.PUBLISHED`), so the abi3 Android wheel cannot load there (#437)."""
    assert "android-arm64-v8a" in ftabi.FT_TARGETS
    assert "android-arm64-v8a" not in ftabi.FT_REFUSALS
    ident = ftabi.ft_identity(ANDROID_FT)
    assert ident.tag_prefix == "cp315-cp315t", ident
    assert ident.member == "torch/_C.cpython-315t-aarch64-linux-android.so", ident
    assert ftabi.ft_wheel_name(
        "torchnative-0.1.0-cp313-abi3-android_24_arm64_v8a.whl", ident) == (
        "torchnative-0.1.0-cp315-cp315t-android_24_arm64_v8a.whl")
    hint = ftabi.FT_PREFIX_HINTS["android-arm64-v8a"]
    assert "python-3.15.0t-aarch64-linux-android.tar.gz" in hint, hint
    cmd = ftabi.FT_REBUILD_HINTS["android-arm64-v8a"]
    assert "cargo ndk" in cmd and "--no-default-features" in cmd and "--platform 24" in cmd, cmd


def test_android_ft_carries_the_executorch_runtime():
    """`.to(device.npu)` on Android runs in `executorch_rt` (#423, AGENTS.md
    section 20), and examples/android runs it from this wheel. Without the
    `executorch` feature `torch._C._et_*` is absent and npu refuses on the phone."""
    cmd = ftabi.FT_REBUILD_HINTS["android-arm64-v8a"]
    assert "--features executorch" in cmd, cmd


def test_android_ft_is_published_and_only_the_ios_wheels_stay_local():
    """#477: Gemstone (LogitAI/Gemstone#42) installs torchnative on Android through
    toolchain pip, whose runtime is CPython 3.15.0t; an abi3 wheel cannot load there.
    The iOS wheels stay local (AGENTS.md section 7)."""
    assert ftabi.FT_LOCAL_ONLY == ("ios-arm64-sim", "ios-arm64"), ftabi.FT_LOCAL_ONLY
    assert set(ftabi.FT_LOCAL_ONLY) <= set(ftabi.FT_TARGETS)


def _android_sha():
    m = re.search(r"sha256 ([0-9a-f]{64})", ftabi.FT_PREFIX_HINTS["android-arm64-v8a"])
    assert m, ftabi.FT_PREFIX_HINTS["android-arm64-v8a"]
    return m.group(1)


def test_the_android_ft_job_fetches_the_pinned_prefix_and_builds_with_executorch():
    """The workflow builds the same thing FT_PREFIX_HINTS and FT_REBUILD_HINTS name:
    python-multiplatform's 3.15t Android prefix, checked against its sha256, and
    `cargo ndk --platform 24 ... --no-default-features --features executorch`."""
    doc = _yaml()
    if doc is None:
        raise _skip.Skip("pyyaml is not installed in this interpreter")
    job = doc["jobs"]["build-ft"]
    rows = [e for e in job["strategy"]["matrix"]["include"] if e["target"] == "android-arm64-v8a"]
    assert len(rows) == 1 and rows[0]["triple"] == "aarch64-linux-android", rows
    steps = "\n".join(str(st.get("run", "")) for st in job["steps"])
    assert "cpython-3.15.0t-mobile/python-3.15.0t-aarch64-linux-android.tar.gz" in steps, steps
    assert _android_sha() in steps, "the prefix is not checked against its pinned sha256"
    assert "shasum -a 256 -c" in steps
    assert "aarch64-linux-android-freethreaded" in steps
    assert re.search(r"cargo ndk -t arm64-v8a --platform 24 build --release "
                     r"--no-default-features --features executorch", steps), steps
    assert "rustup target add aarch64-linux-android" in steps
    assert "cargo install cargo-ndk --locked" in steps


# --------------------------------------------------------------- naming

def test_wheel_filename_is_retagged_to_the_ft_tag():
    ident = ftabi.ft_identity(MACOS)
    got = ftabi.ft_wheel_name("torchnative-0.1.0-cp313-abi3-macosx_11_0_arm64.whl", ident)
    assert got == "torchnative-0.1.0-cp315-cp315t-macosx_11_0_arm64.whl", got


def test_wheel_file_tag_lines_are_rewritten_whole():
    ident = ftabi.ft_identity(LINUX)
    old = b"Wheel-Version: 1.0\nTag: cp313-abi3-manylinux_2_17_x86_64\nRoot-Is-Purelib: false\n"
    new = ftabi.ft_wheel_metadata(old, ident)
    assert b"Tag: cp315-cp315t-manylinux_2_17_x86_64\n" in new, new
    assert b"abi3" not in new and b"cp313" not in new, new
    assert b"Root-Is-Purelib: false\n" in new, new


def test_a_wheel_name_that_is_not_five_parts_is_refused():
    ident = ftabi.ft_identity(LINUX)
    try:
        ftabi.ft_wheel_name("torchnative-0.1.0-py3-none-any-extra-parts.whl", ident)
    except ftabi.FtRefusal:
        return
    raise AssertionError("a malformed wheel name was retagged")


# ---------------------------------------------------------- build.py CLI

def test_verify_finds_the_ft_member_for_a_cross_target():
    # Dry run 37287742911: both Linux ft wheels were built and then refused by
    # verify(), which looked for the abi3 member name on cross targets (target
    # not None) and only remapped `expected`. The host passed only because its
    # target is None and skips that lookup.
    import tempfile
    import zipfile
    import build
    ident = ftabi.ft_identity(LINUX)
    seen = []

    class Cross:
        extension_member = build.Target.extension_member
        global_deps_name = None

        def check_image(self, data, where):
            seen.append(where)

    with tempfile.TemporaryDirectory(dir=REPO / ".scratch") as d:
        whl = pathlib.Path(d) / "torchnative-0-cp315-cp315t-manylinux_2_17_x86_64.whl"
        with zipfile.ZipFile(whl, "w") as zf:
            zf.writestr(ident.member, b"\x7fELF")
        build.verify(whl, {build.Target.extension_member}, Cross(), {}, "torchnative-0.dist-info", ft=ident)
    assert seen and seen[0].endswith(ident.member), seen


# --------------------------------------------------------------- the iOS 3.15t prefix

def _fake_xcframework(root, with_sysconfig=True):
    """A tar.gz with the XCframework layout the helper reads, and nothing else."""
    import io
    import tarfile
    x = "./Python.xcframework"
    s = x + "/ios-arm64_x86_64-simulator"
    files = {x + "/lib/python3.15t/os.py": b"# stdlib\n",
             s + "/Python.framework/Python": b"\xcf\xfa\xed\xfe",
             s + "/Python.framework/Headers/Python.h": b"/* header */\n",
             s + "/bin/arm64-apple-ios-simulator-clang": b"#!/bin/sh\n",
             x + "/ios-arm64/Python.framework/Python": b"\xcf\xfa\xed\xfe device",
             x + "/ios-arm64/Python.framework/Headers/Python.h": b"/* header */\n",
             x + "/ios-arm64/bin/arm64-apple-ios-clang": b"#!/bin/sh\n",
             x + "/ios-arm64/lib-arm64/python3.15t/_sysconfigdata_t_ios_arm64-iphoneos.py": b"build_time_vars = {}\n"}
    if with_sysconfig:
        files[s + "/lib-arm64/python3.15t/_sysconfigdata_t_ios_arm64-iphonesimulator.py"] = b"build_time_vars = {}\n"
    path = root / "python-3.15.0t-iOS-XCframework.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def _sha256(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_ios_prefix_is_composed_from_the_xcframework_simulator_slice():
    """`ios_ft_prefix.compose` builds the layout build.py reads (#437): the shared stdlib plus
    the arm64 simulator sysconfig module in lib/python3.15t, the slice's Python.framework and
    bin, and its Headers as include/python3.15t."""
    import tempfile
    import ios_ft_prefix
    with tempfile.TemporaryDirectory(dir=REPO / ".scratch") as tmp:
        tmp = pathlib.Path(tmp)
        archive = _fake_xcframework(tmp)
        dest = tmp / "aarch64-apple-ios-sim-freethreaded"
        ios_ft_prefix.compose(archive, dest, sha256=_sha256(archive))
        for rel in ("lib/python3.15t/os.py",
                    "lib/python3.15t/_sysconfigdata_t_ios_arm64-iphonesimulator.py",
                    "Python.framework/Python", "include/python3.15t/Python.h",
                    "bin/arm64-apple-ios-simulator-clang"):
            assert (dest / rel).is_file(), rel


def test_the_ios_device_prefix_takes_the_device_slice_only():
    import tempfile
    import ios_ft_prefix
    with tempfile.TemporaryDirectory(dir=REPO / ".scratch") as tmp:
        tmp = pathlib.Path(tmp)
        archive = _fake_xcframework(tmp)
        dest = ios_ft_prefix.compose(archive, tmp / "device", sha256=_sha256(archive), target="ios-arm64")
        assert (dest / "Python.framework/Python").read_bytes().endswith(b"device")
        assert [p.name for p in (dest / "lib/python3.15t").glob("_sysconfigdata_*")] == [
            "_sysconfigdata_t_ios_arm64-iphoneos.py"]
        assert (dest / "bin/arm64-apple-ios-clang").is_file()


def test_the_ios_prefix_refuses_a_different_archive_by_name():
    import tempfile
    import ios_ft_prefix
    with tempfile.TemporaryDirectory(dir=REPO / ".scratch") as tmp:
        tmp = pathlib.Path(tmp)
        archive = _fake_xcframework(tmp)
        try:
            ios_ft_prefix.compose(archive, tmp / "out", sha256="0" * 64)
        except ios_ft_prefix.PrefixRefusal as err:
            assert "sha256" in str(err), err
        else:
            raise AssertionError("an archive with the wrong sha256 was accepted")
        assert not (tmp / "out").exists()


def test_the_ios_prefix_refuses_an_archive_without_the_simulator_sysconfig():
    import tempfile
    import ios_ft_prefix
    with tempfile.TemporaryDirectory(dir=REPO / ".scratch") as tmp:
        tmp = pathlib.Path(tmp)
        archive = _fake_xcframework(tmp, with_sysconfig=False)
        try:
            ios_ft_prefix.compose(archive, tmp / "out", sha256=_sha256(archive))
        except ios_ft_prefix.PrefixRefusal as err:
            assert "_sysconfigdata_t_ios_arm64-iphonesimulator" in str(err), err
        else:
            raise AssertionError("an archive without the simulator sysconfig was accepted")


def test_the_pinned_ios_archive_is_the_one_the_hint_names():
    import ios_ft_prefix
    for key in ios_ft_prefix.SLICES:
        assert ios_ft_prefix.ARCHIVE_SHA256 in ftabi.FT_PREFIX_HINTS[key], key
        assert ios_ft_prefix.ARCHIVE_NAME in ftabi.FT_PREFIX_HINTS[key], key


def _run_build(*args, env=None):
    return subprocess.run([sys.executable, str(BUILD_PY), *args], capture_output=True,
                          text=True, cwd=REPO, timeout=120, env=env)


def test_abi_ft_on_android_x86_64_refuses_by_name_before_building():
    r = _run_build("--abi", "ft", "--target", "android-x86_64")
    assert r.returncode != 0, r.stdout
    assert "android-x86_64" in (r.stdout + r.stderr), r.stderr


def test_abi_ft_with_a_gil_interpreter_refuses_by_name():
    r = _run_build("--abi", "ft", "--ft-python", sys.executable)
    assert r.returncode != 0, r.stdout
    assert "not free-threaded" in (r.stdout + r.stderr), r.stdout + r.stderr


def test_abi_ft_host_without_an_interpreter_refuses_by_name():
    env = {k: v for k, v in os.environ.items() if k != "PYO3_PYTHON"}
    r = _run_build("--abi", "ft", env=env)
    assert r.returncode != 0, r.stdout
    assert "--ft-python" in (r.stdout + r.stderr), r.stdout + r.stderr


def test_the_default_abi_is_still_abi3():
    text = BUILD_PY.read_text()
    assert re.search(r'add_argument\("--abi",[^)]*default="abi3"', text, re.S), (
        "build.py's --abi no longer defaults to abi3; the ft variant must sit "
        "beside the abi3 wheel, not replace it")


# -------------------------------------------------------------- workflow

def _yaml():
    try:
        import yaml
    except ImportError:
        return None
    return yaml.safe_load(WORKFLOW.read_text())


def test_the_workflow_has_a_build_ft_job_for_exactly_the_derivable_targets():
    doc = _yaml()
    if doc is None:
        raise _skip.Skip("pyyaml is not installed in this interpreter")
    job = doc["jobs"]["build-ft"]
    got = tuple(sorted(e["target"] for e in job["strategy"]["matrix"]["include"]))
    published = set(ftabi.FT_TARGETS) - set(ftabi.FT_LOCAL_ONLY)
    assert got == tuple(sorted(published)), got
    needs = job.get("needs") or []
    assert "preflight" in needs and "vendor" in needs, needs


def test_collect_needs_build_ft_and_names_the_ft_wheels():
    doc = _yaml()
    if doc is None:
        raise _skip.Skip("pyyaml is not installed in this interpreter")
    needs = doc["jobs"]["collect"]["needs"]
    assert "build-ft" in needs and "build" in needs and "gate" in needs, needs
    text = WORKFLOW.read_text()
    for plat in ("macosx_11_0_arm64", "manylinux_2_17_x86_64", "manylinux_2_17_aarch64",
                 "android_24_arm64_v8a"):
        assert f"cp315-cp315t-{plat}" in text, plat


def test_the_ft_interpreter_is_the_pinned_pbs_freethreaded_archive():
    text = WORKFLOW.read_text()
    # 3.15.0 final (2026-10), not a release candidate, from its own PBS release
    # so the cp313-abi3 interpreter pin (PBS_RELEASE/PBS_PYTHON) does not move.
    assert re.search(r'PBS_FT_PYTHON: "3\.15\.0"', text), "PBS_FT_PYTHON is not pinned to 3.15.0 final"
    assert re.search(r'PBS_FT_RELEASE: "20261013"', text), "PBS_FT_RELEASE is not the release that ships 3.15.0"
    assert "releases/download/${PBS_FT_RELEASE}/cpython-${PBS_FT_PYTHON}+${PBS_FT_RELEASE}-" in text, (
        "the ft archive is not fetched from PBS_FT_RELEASE")
    assert not re.search(r"3\.15\.0(rc|a|b)\d", text), "a 3.15 pre-release is still referenced"
    assert "freethreaded-install_only.tar.gz" in text, (
        "the ft interpreter is not the freethreaded install_only archive")
    assert "--no-default-features" in text, "the ft cargo build keeps abi3"


def test_ft_build_does_not_disable_its_own_assertions():
    doc = _yaml()
    if doc is None:
        raise _skip.Skip("pyyaml is not installed in this interpreter")
    job = doc["jobs"]["build-ft"]
    assert not job.get("continue-on-error")
    for step in job["steps"]:
        assert not step.get("continue-on-error"), step.get("name")
        for line in (step.get("run") or "").splitlines():
            s = line.strip()
            if s.startswith("#"):
                continue
            assert not s.endswith("|| true") and "set +e" not in s, (step.get("name"), s)


def test_ft_build_does_not_revendor_and_uses_its_own_cargo_dir():
    doc = _yaml()
    if doc is None:
        raise _skip.Skip("pyyaml is not installed in this interpreter")
    job = doc["jobs"]["build-ft"]
    assert "vendor_torch.sh" not in str(job["steps"])
    assert "TORCHNATIVE_FT_CARGO_TARGET_DIR" in str(job), (
        "the ft build must not share a cargo target dir with the abi3 host shim")


if __name__ == "__main__":
    raise SystemExit(_skip.run_tests(
        [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)],
        "release/test_ftwheel",
    ))
