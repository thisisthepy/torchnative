"""`scripts/wheel/compare_backends.py`: the setuptools and ppp wheels of one target match.

Issue #53's third criterion: "Built by both paths, the wheels match: same file list and
same `_C` symbols. Then setup.py and build.py are removed." These tests build small
wheels in a temporary directory and give the comparison a symbol reader, so nothing
here needs a compiler or a real `_C`.

Nullifications this file catches:
* the file-list comparison ignoring a file only one wheel has
  -> test_a_file_only_one_wheel_has_is_named
* the symbol comparison ignoring a missing export
  -> test_a_symbol_only_one_c_exports_is_named
* the comparison passing two different `_C` names (a `.so` against a `.pyd`)
  -> test_two_wheels_without_the_same_c_extension_refuse_by_name
* file contents being compared instead of names (RECORD hashes and the WHEEL generator
  line differ by design) -> test_identical_wheels_match_even_when_record_and_generator_differ
* the real reader returning nothing for a real `_C`
  -> test_the_real_reader_finds_pyinit_in_the_built_c
* a missing LLVM tool read as "no symbols" -> test_a_missing_llvm_tool_refuses_by_name
"""

import importlib.util
import os
import pathlib
import shutil
import sys
import tempfile
import zipfile

import _skip

REPO = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "compare_backends", REPO / "scripts" / "wheel" / "compare_backends.py")
compare_backends = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_backends)

BASE = {
    "torch/__init__.py": b"# torch\n",
    "torch/_C.abi3.so": b"SYMS:THPModule_init,PyInit__C\n",
    "torchnative/__init__.py": b"",
    "torchnative-0.1.0-py3-none-any.dist-info/METADATA": b"Name: torchnative\n",
    "torchnative-0.1.0-py3-none-any.dist-info/top_level.txt": b"torch\ntorchnative\n",
}


def _wheel(directory, name, files, generator, record_salt):
    path = pathlib.Path(directory) / name
    with zipfile.ZipFile(path, "w") as zf:
        for arcname, data in files.items():
            zf.writestr(arcname, data)
        info = "torchnative-0.1.0-py3-none-any.dist-info"
        zf.writestr(f"{info}/WHEEL", f"Wheel-Version: 1.0\nGenerator: {generator}\n")
        zf.writestr(f"{info}/RECORD", f"{record_salt}\n")
    return path


def _symbols(data):
    """The test reader: `_C` here is a text file that lists its exports."""
    text = data.decode()
    assert text.startswith("SYMS:"), text
    return set(text[5:].strip().split(","))


def _compare(files_a, files_b):
    with tempfile.TemporaryDirectory() as tmp:
        a = _wheel(tmp, "a.whl", files_a, "setuptools (80.0)", "hash-a")
        b = _wheel(tmp, "b.whl", files_b, "pypackpack (0.4.1)", "hash-b")
        return compare_backends.compare(a, b, symbols=_symbols)


def test_identical_wheels_match_even_when_record_and_generator_differ():
    problems = _compare(dict(BASE), dict(BASE))
    assert problems == [], problems


def test_a_file_only_one_wheel_has_is_named():
    extra = dict(BASE)
    extra["torch/lib/libtorch_global_deps.so"] = b""
    problems = _compare(dict(BASE), extra)
    assert any("torch/lib/libtorch_global_deps.so" in p and "only in" in p
               for p in problems), problems


def test_a_symbol_only_one_c_exports_is_named():
    fewer = dict(BASE)
    fewer["torch/_C.abi3.so"] = b"SYMS:PyInit__C\n"
    problems = _compare(dict(BASE), fewer)
    assert any("THPModule_init" in p for p in problems), problems
    assert not any("PyInit__C" in p for p in problems), problems


def test_two_wheels_without_the_same_c_extension_refuse_by_name():
    other = {k: v for k, v in BASE.items() if k != "torch/_C.abi3.so"}
    other["torch/_C.pyd"] = BASE["torch/_C.abi3.so"]
    problems = _compare(dict(BASE), other)
    # One line names both: the file-list lines name each alone, so they cannot pass it.
    assert any("_C.abi3.so" in p and "_C.pyd" in p for p in problems), problems


def _llvm_bin():
    """`$LLVM_BIN`, PATH, or Xcode's toolchain; None when no llvm-nm is found."""
    for base in (os.environ.get("LLVM_BIN"), None,
                 "/Applications/Xcode.app/Contents/Developer/Toolchains/"
                 "XcodeDefault.xctoolchain/usr/bin"):
        found = shutil.which("llvm-nm", path=base) if base else shutil.which("llvm-nm")
        if found:
            return str(pathlib.Path(found).parent)
    return None


def test_the_real_reader_finds_pyinit_in_the_built_c():
    built = sorted((REPO / "torchnative" / "python" / "torch").glob("_C*.so"))
    if not built:
        raise _skip.Skip("no built torch/_C in torchnative/python/torch (install_shim.sh not run)")
    tools = _llvm_bin()
    if tools is None:
        raise _skip.Skip("llvm-nm not found (PATH, $LLVM_BIN or Xcode)")
    saved = os.environ.get("LLVM_BIN")
    os.environ["LLVM_BIN"] = tools
    try:
        syms = compare_backends.real_symbols(built[0].read_bytes())
    finally:
        if saved is None:
            os.environ.pop("LLVM_BIN")
        else:
            os.environ["LLVM_BIN"] = saved
    # Mach-O prefixes an underscore, ELF does not.
    assert any(s.lstrip("_") == "PyInit__C" for s in syms), sorted(syms)[:20]


def test_a_missing_llvm_tool_refuses_by_name():
    saved = os.environ.get("LLVM_BIN")
    with tempfile.TemporaryDirectory() as empty:
        os.environ["LLVM_BIN"] = empty
        try:
            compare_backends.real_symbols(b"\x7fELF" + b"\0" * 60)
        except SystemExit as e:
            assert "llvm-nm not found" in str(e), e
        else:
            raise AssertionError("a missing llvm-nm did not refuse")
        finally:
            if saved is None:
                os.environ.pop("LLVM_BIN")
            else:
                os.environ["LLVM_BIN"] = saved


def _main():
    items = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failures = _skip.run_tests(items, suite="test_compare_backends")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
