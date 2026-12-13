#!/usr/bin/env python3
"""Build `PyQnnManagerAdaptor`, the Qualcomm back end's ahead-of-time extension, for Android (issue #21).

The Qualcomm partitioner and preprocess (Python, in the generated exir tree)
build QNN graphs and compile them into an HTP context through this pybind11
module. Upstream's CMake builds it for the host that exports a `.pte`;
torchnative lowers on the device (owner direction 2026-11-07), so it is built
for aarch64 Android, once per Python version, because pybind11 uses the full C
API and `torch._C` exports one symbol, so the extension carries its own copy of
the back end and of the runtime core (72 translation units, about 3.4 MB).

Inputs, none of them in the repository:

  the generated trees   torchnative/rust/vendor/{executorch,executorch_qnn,flatbuffers}
                        (scripts/vendor/fetch_upstream.py, and `--only qnn`)
  the QNN headers       `--qnn-headers`, what `fetch_upstream.py --only qnn` prints
  the Android NDK       `--ndk` or ANDROID_NDK_HOME
  the target Python     `--python-include` (the directory holding Python.h) and
                        `--python-lib` (the directory holding libpython3.X.so)
  pybind11              `--pybind11-include`, default: `pybind11.get_include()` of
                        the interpreter running this script (a build dependency;
                        `uv pip install pybind11`)

Output: `--out DIR/PyQnnManagerAdaptor.<EXT_SUFFIX>`, where the suffix is read
from the target's sysconfig data, e.g. `cpython-315t-aarch64-linux-android.so`.
`--out` defaults to `torchnative/python/torchnative/_qnn/`, the package the
generated exir tree imports it from (git-ignored there), so an Android wheel
built from the tree afterwards carries it. No Qualcomm library is linked: the
module loads `libQnnHtp.so` at run time.

    python scripts/vendor/build_qnn_adaptor.py --qnn-headers <dir> --ndk <ndk> \\
        --python-include <prefix>/include/python3.15t --python-lib <prefix>/lib
"""

import argparse
import concurrent.futures
import hashlib
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fetch_upstream as FU  # noqa: E402
import vendor_executorch as VE  # noqa: E402
import vendor_qnn as VQ  # noqa: E402

VENDOR = VE.VENDOR
API = 24
#: The runtime core's configuration (`executorch_rt/build.rs`, CORE_DEFINES) without the
#: event tracer, which only the shim of `torch._C` reads.
DEFINES = [
    "C10_USING_CUSTOM_GENERATED_MACROS", "FLATBUFFERS_MAX_ALIGNMENT=1024", "ET_ENABLE_PROGRAM_VERIFICATION=1",
    "ET_ENABLE_DEPRECATED_CONSTANT_BUFFER=0", "ET_LOG_ENABLED=1", "ET_MIN_LOG_LEVEL=Info", "NDEBUG",
]
#: pybind11 needs exceptions and RTTI; the core compiles with them as well as without.
FLAGS = ["-std=c++17", "-O2", "-fPIC", "-fvisibility=hidden", "-fexceptions", "-frtti",
         "-Wno-deprecated-declarations"]
#: PALs of other platforms: exactly one may be linked.
OTHER_PALS = ("runtime/platform/default/minimal.cpp", "runtime/platform/default/posix.cpp")


class Refusal(Exception):
    pass


def rows(manifest, groups):
    out = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            group, _digest, _size, rel, _upstream = line.split("\t")
            if group in groups:
                out.append(rel)
    return out


def compiler(ndk):
    host = {"Darwin": "darwin-x86_64", "Linux": "linux-x86_64"}.get(platform.system())
    if host is None:
        raise Refusal(f"build_qnn_adaptor: no NDK host directory is known for {platform.system()}")
    cxx = pathlib.Path(ndk) / "toolchains/llvm/prebuilt" / host / "bin" / f"aarch64-linux-android{API}-clang++"
    if not cxx.is_file():
        raise Refusal(f"build_qnn_adaptor: no compiler at {cxx}; pass --ndk or set ANDROID_NDK_HOME")
    return cxx


def target_python(include, lib):
    """(extension suffix, library name, free-threaded) of the target Python, from its own files."""
    if not (include / "Python.h").is_file():
        raise Refusal(f"build_qnn_adaptor: {include} has no Python.h")
    libs = sorted(p.name for p in lib.glob("libpython3.*.so"))
    if len(libs) != 1:
        raise Refusal(f"build_qnn_adaptor: {lib} holds {libs or 'no libpython3.X.so'}; exactly one is expected")
    version = re.fullmatch(r"libpython(3)\.(\d+)(t?)\.so", libs[0])
    if version is None:
        raise Refusal(f"build_qnn_adaptor: cannot read a version from {libs[0]}")
    major, minor, free = version.groups()
    suffix = f"cpython-{major}{minor}{free}-aarch64-linux-android.so"
    return suffix, libs[0][3:-3], bool(free)


def build(args):
    for tree in ("executorch", "flatbuffers"):
        if not (VENDOR / tree / VE.MANIFEST).is_file() or not any((VENDOR / tree).glob("*/")):
            raise Refusal(f"build_qnn_adaptor: {VENDOR / tree} is not generated; run scripts/vendor/fetch_upstream.py")
    bad = VQ.check()
    if bad:
        raise Refusal(f"build_qnn_adaptor: {VQ.DEST} does not match its manifest ({bad[0]}); run "
                      f"scripts/vendor/fetch_upstream.py --only qnn")
    headers = pathlib.Path(args.qnn_headers) / "include" / "QNN"
    if not (headers / "QnnInterface.h").is_file():
        raise Refusal(f"build_qnn_adaptor: {headers} has no QnnInterface.h; --qnn-headers is the directory "
                      f"`fetch_upstream.py --only qnn` prints")
    pybind = pathlib.Path(args.pybind11_include)
    if not (pybind / "pybind11" / "pybind11.h").is_file():
        raise Refusal(f"build_qnn_adaptor: {pybind} has no pybind11/pybind11.h")
    include, lib = pathlib.Path(args.python_include), pathlib.Path(args.python_lib)
    suffix, libpython, free = target_python(include, lib)
    cxx = compiler(args.ndk)

    core = [VENDOR / "executorch" / r for r in rows(VENDOR / "executorch" / VE.MANIFEST, {"core"})
            if r.endswith(".cpp") and r not in OTHER_PALS]
    qnn = [VQ.DEST / r for r in rows(VQ.DEST / VE.MANIFEST, {"qnn_backend", "qnn_adaptor"})]
    sources = core + qnn
    if not any(p.name == "PyQnnManagerAdaptor.cpp" for p in sources):
        raise Refusal("build_qnn_adaptor: the QNN tree's manifest lists no PyQnnManagerAdaptor.cpp")
    includes = [VQ.DEST, VENDOR, VENDOR / "executorch" / VE.C10_ROOT, VENDOR / "executorch/generated/include",
                VENDOR / "flatbuffers/include", VQ.DEST / "executorch/backends/qualcomm/runtime/pal/include",
                headers, pybind, include]
    defines = DEFINES + (["Py_GIL_DISABLED=1"] if free else [])
    common = [str(cxx), *FLAGS, *[f"-D{d}" for d in defines], *[f"-I{i}" for i in includes]]

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    objects = pathlib.Path(tempfile.mkdtemp(prefix="qnn-adaptor-obj-", dir=str(FU.caches())))

    def compile_one(src):
        obj = objects / (hashlib.sha256(str(src).encode()).hexdigest()[:16] + "-" + src.stem + ".o")
        done = subprocess.run([*common, "-c", str(src), "-o", str(obj)], capture_output=True, text=True)
        return src, obj, done

    built = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for src, obj, done in pool.map(compile_one, sources):
            if done.returncode != 0:
                raise Refusal(f"build_qnn_adaptor: {src} does not compile:\n{done.stderr[-3000:]}")
            built.append(obj)
    module = out / f"PyQnnManagerAdaptor.{suffix}"
    link = subprocess.run(
        [str(cxx), "-shared", "-o", str(module), *map(str, built), "-static-libstdc++", "-llog", "-ldl",
         f"-L{lib}", f"-l{libpython}", "-Wl,-z,max-page-size=16384", "-Wl,--no-undefined"],
        capture_output=True, text=True)
    if link.returncode != 0:
        raise Refusal(f"build_qnn_adaptor: the link failed:\n{link.stderr[-3000:]}")
    shutil.rmtree(objects)
    return module, len(sources)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--qnn-headers", required=True)
    ap.add_argument("--ndk", default=os.environ.get("ANDROID_NDK_HOME", ""))
    ap.add_argument("--python-include", required=True)
    ap.add_argument("--python-lib", required=True)
    ap.add_argument("--pybind11-include", default=None)
    ap.add_argument("--out", default=str(VE.REPO / "torchnative" / "python" / "torchnative" / "_qnn"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args(argv)
    try:
        if args.pybind11_include is None:
            try:
                import pybind11
            except ImportError as exc:
                raise Refusal("build_qnn_adaptor: pybind11 is not importable here and --pybind11-include "
                              "was not given (`uv pip install pybind11`)") from exc
            args.pybind11_include = pybind11.get_include()
        module, units = build(args)
    except Refusal as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"build_qnn_adaptor: {units} translation units -> {module} ({module.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
