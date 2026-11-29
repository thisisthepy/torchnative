#!/usr/bin/env python3
"""Compare the setuptools wheel and the ppp wheel of one target (issue #53).

Issue #53: "Built by both paths, the wheels match: same file list and same `_C`
symbols. Then setup.py and build.py are removed." This is that check:

  python scripts/wheel/compare_backends.py <setuptools.whl> <ppp.whl>

It compares:
  * the file list. RECORD hashes and the WHEEL `Generator:` line differ by design and
    are not compared; only names are.
  * the defined, exported symbols of `torch/_C` (whichever of `_C.abi3.so`,
    `_C.cpython-*.so`, `_C.pyd`, `_C.so` the wheel has). Both wheels must have the
    same one; anything else is a difference, named.

Symbols are read with `llvm-nm` (ELF, Mach-O, wasm) or `llvm-readobj --coff-exports`
(a Windows `.pyd`), from PATH or `$LLVM_BIN`. A missing tool refuses by name; it never
counts as "no symbols".

Exit status 0 when the wheels match, 1 with one line per difference otherwise.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Callable, Iterable

_C_NAME = re.compile(r"^torch/_C(\.abi3|\.cpython-[^/]*)?\.(so|pyd)$")


def _names(zf: zipfile.ZipFile) -> set[str]:
    return {n for n in zf.namelist() if not n.endswith("/")}


def _c_member(names: Iterable[str]) -> list[str]:
    return sorted(n for n in names if _C_NAME.match(n))


def _tool(name: str) -> str:
    base = os.environ.get("LLVM_BIN")
    found = shutil.which(name, path=base) if base else shutil.which(name)
    if found is None:
        raise SystemExit(f"compare_backends: {name} not found (PATH or $LLVM_BIN); "
                         "the _C symbols cannot be read, so the wheels cannot be compared")
    return found


def real_symbols(data: bytes) -> set[str]:
    """Defined, exported symbols of one binary, read by LLVM's tools."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "_C.bin"
        path.write_bytes(data)
        if data[:2] == b"MZ":
            out = subprocess.run([_tool("llvm-readobj"), "--coff-exports", str(path)],
                                 capture_output=True, text=True, check=True).stdout
            return set(re.findall(r"^\s*Name: (\S+)$", out, re.M))
        cmd = [_tool("llvm-nm"), "--defined-only", "--extern-only", "--just-symbol-name"]
        if data[:4] == b"\x7fELF":
            cmd.append("--dynamic")
        out = subprocess.run(cmd + [str(path)], capture_output=True, text=True,
                             check=True).stdout
        return {line.strip() for line in out.splitlines() if line.strip()}


def compare(a: Path, b: Path,
            symbols: Callable[[bytes], set[str]] = real_symbols) -> list[str]:
    """Every difference between wheels `a` and `b`, one line each; [] when they match."""
    problems: list[str] = []
    with zipfile.ZipFile(a) as za, zipfile.ZipFile(b) as zb:
        na, nb = _names(za), _names(zb)
        for name in sorted(na - nb):
            problems.append(f"only in {a.name}: {name}")
        for name in sorted(nb - na):
            problems.append(f"only in {b.name}: {name}")

        ca, cb = _c_member(na), _c_member(nb)
        if len(ca) != 1 or ca != cb:
            problems.append(f"torch/_C: {a.name} has {ca}, {b.name} has {cb}; "
                            "the symbols are compared only for one shared _C")
            return problems
        sa, sb = symbols(za.read(ca[0])), symbols(zb.read(cb[0]))
        for sym in sorted(sa - sb):
            problems.append(f"{ca[0]}: symbol only in {a.name}: {sym}")
        for sym in sorted(sb - sa):
            problems.append(f"{ca[0]}: symbol only in {b.name}: {sym}")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    a, b = Path(argv[0]), Path(argv[1])
    problems = compare(a, b)
    for line in problems:
        print(line)
    print(f"compare_backends: {a.name} vs {b.name}: "
          + ("match" if not problems else f"{len(problems)} difference(s)"))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
