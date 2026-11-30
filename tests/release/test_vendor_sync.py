"""vendor_torch.sh works where rsync does not exist (Git bash on Windows).

Fork run 46366208029 (build-cuda-wheel, windows-2022) stopped at
`scripts/vendor/vendor_torch.sh: line 60: rsync: command not found`. The script
now copies through `scripts/vendor/sync_tree.py` when rsync is absent. That
helper takes the same `-a --delete --exclude` arguments, so the exclude lists
stay in the script's text, where test_cipub reads them.

These tests check three things:
- the helper produces rsync's tree on a fixture that has every exclude form the
  script uses (anchored `/x/`, anchored file `/x.md` and `/a/b/x.py`, directory `x/` at any
  depth, `*.so` globs, and a plain name);
- excluded paths already in the destination survive `--delete`;
- vendor_torch.sh runs to the end with rsync hidden from PATH.

What this cannot find: rsync options the script does not use.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
HELPER = ROOT / "scripts" / "vendor" / "sync_tree.py"
SCRATCH = ROOT / ".scratch" / "test_vendor_sync"

EXCLUDES = ["/federated/", "/README.md", "/nn/modules/test_time.py", "/lib/", "__pycache__/", "*.so", "*.pyd", "RECORD"]


def _tree(root, files):
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def _snapshot(root):
    return {str(p.relative_to(root)): p.read_text() for p in sorted(root.rglob("*")) if p.is_file()}


def _fixture(tag):
    base = SCRATCH / tag
    shutil.rmtree(base, ignore_errors=True)
    src, dst = base / "src", base / "dst"
    _tree(src, {
        "a.py": "new a", "README.md": "upstream readme", "sub/README.md": "nested readme kept",
        "lib/libtorch.so": "x", "sub/lib/keep.py": "nested lib is not anchored",
        "federated/x.py": "upstream federated", "m/__pycache__/c.pyc": "c",
        "m/b.py": "b", "nn/modules/test_time.py": "upstream", "nn/modules/linear.py": "l", "m/ext.so": "so", "m/ext.pyd": "pyd", "RECORD": "r", "d/RECORD": "r2",
    })
    _tree(dst, {
        "a.py": "older a, a different size", "stale.py": "stale", "stale_dir/x.py": "stale",
        "README.md": "ours", "federated/hook.py": "ours", "nn/modules/test_time.py": "ours", "m/_C.abi3.so": "ours",
    })
    return src, dst


def _args(src, dst):
    return ["-a", "--delete", *[f"--exclude={e}" for e in EXCLUDES], f"{src}/", f"{dst}/"]


def test_the_helper_matches_rsync_on_every_exclude_form():
    if shutil.which("rsync") is None:
        print("SKIP test_the_helper_matches_rsync_on_every_exclude_form: no rsync to compare with")
        return
    src, want = _fixture("rsync")
    subprocess.run(["rsync", *_args(src, want)], check=True)
    src2, got = _fixture("helper")
    assert HELPER.is_file(), f"{HELPER} does not exist"
    subprocess.run([sys.executable, str(HELPER), *_args(src2, got)], check=True)
    assert _snapshot(got) == _snapshot(want), (sorted(_snapshot(got)), sorted(_snapshot(want)))


def test_excluded_destination_files_survive_delete():
    src, dst = _fixture("protect")
    assert HELPER.is_file(), f"{HELPER} does not exist"
    subprocess.run([sys.executable, str(HELPER), *_args(src, dst)], check=True)
    snap = _snapshot(dst)
    assert snap["README.md"] == "ours" and snap["federated/hook.py"] == "ours", snap
    assert snap["m/_C.abi3.so"] == "ours", snap
    assert snap["nn/modules/test_time.py"] == "ours" and snap["nn/modules/linear.py"] == "l", snap
    assert "stale.py" not in snap and "stale_dir/x.py" not in snap, snap
    assert snap["a.py"] == "new a" and snap["sub/README.md"] == "nested readme kept", snap


def test_vendor_torch_runs_without_rsync_on_path():
    if sys.platform == "win32":
        # Symlinks need privileges there; the windows CI job runs the real script without rsync.
        print("SKIP test_vendor_torch_runs_without_rsync_on_path: symlinked PATH needs privileges on Windows")
        return
    base = SCRATCH / "script"
    shutil.rmtree(base, ignore_errors=True)
    site = base / "site"
    _tree(site, {
        "torch/__init__.py": "", "torch/version.py": "__version__ = '9.9.9'\n",
        "torch/_C.cpython-313-darwin.so": "x", "torch/nn/m.py": "",
        "torchgen/__init__.py": "", "torch-9.9.9.dist-info/top_level.txt": "torch\ntorchgen\n",
        "torch-9.9.9.dist-info/METADATA": "Version: 9.9.9\n", "torch-9.9.9.dist-info/RECORD": "r",
    })
    bindir = base / "bin"
    bindir.mkdir(parents=True)
    # A PATH holding every tool the script needs except rsync.
    for tool in ("sh", "sed", "grep", "mkdir", "rm", "find", "wc", "tr", "date", "cat", "ls", "dirname", "env"):
        real = shutil.which(tool)
        if real:
            os.symlink(real, bindir / tool)
    os.symlink(sys.executable, bindir / "python3")
    env = {"PATH": str(bindir), "TORCHNATIVE_TORCH_SRC": str(site),
           "TORCHNATIVE_VENDOR_DIR": str(base / "out"), "HOME": str(base)}
    log = base / "log.txt"
    with open(log, "w") as fh:
        rc = subprocess.run([str(bindir / "sh"), str(ROOT / "scripts" / "vendor" / "vendor_torch.sh")],
                            env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    text = log.read_text()
    assert rc == 0, text
    out = base / "out"
    assert (out / "torch" / "nn" / "m.py").is_file(), text
    assert not (out / "torch" / "_C.cpython-313-darwin.so").exists(), "upstream _C was copied"
    assert (out / "torchgen" / "__init__.py").is_file(), text
    assert (out / "torch-9.9.9.dist-info" / "METADATA").is_file(), text
    assert not (out / "torch-9.9.9.dist-info" / "RECORD").exists(), text


def test_the_fallback_hands_excludes_past_msys_path_conversion():
    """Fork run 46418481578 (Git bash, windows-2022) stopped at
    `unanchored exclude 'C:/Program Files/Git/federated/'`: MSYS rewrote the
    separate argument `/federated/` into a Windows path. The wrapper must pass
    each exclude joined as `--exclude=/x` and name that prefix in
    MSYS2_ARG_CONV_EXCL, so excludes are left alone while SRC/ and DEST/ (real
    paths) are still converted. This records what the wrapper hands Python; it
    cannot run MSYS itself, the windows CI job does."""
    if sys.platform == "win32":
        print("SKIP test_the_fallback_hands_excludes_past_msys_path_conversion: needs a POSIX recorder")
        return
    import re
    text = (ROOT / "scripts" / "vendor" / "vendor_torch.sh").read_text()
    body = re.search(r"^sync_tree\(\) \{\n.*?^\}\n", text, re.S | re.M).group(0)
    base = SCRATCH / "msys"
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True)
    rec = base / "rec.sh"
    rec.write_text('#!/bin/sh\necho "CONV_EXCL=$MSYS2_ARG_CONV_EXCL" > "$REC_OUT"\nshift\nfor a in "$@"; do echo "ARG=$a" >> "$REC_OUT"; done\n')
    rec.chmod(0o755)
    script = base / "call.sh"
    script.write_text("repo=x\n" + body + "sync_tree -a --delete --exclude '/federated/' --exclude '*.so' /s/ /d/\n")
    out = base / "out.txt"
    env = {"PATH": "/nonexistent", "PYTHON": str(rec), "REC_OUT": str(out)}
    rc = subprocess.run([shutil.which("sh"), str(script)], env=env).returncode
    assert rc == 0, rc
    lines = out.read_text().splitlines()
    args = [l[4:] for l in lines if l.startswith("ARG=")]
    assert "--exclude=/federated/" in args and "--exclude=*.so" in args, args
    assert "/federated/" not in args, f"an exclude is still a separate, convertible argument: {args}"
    assert args[-2:] == ["/s/", "/d/"], args
    excl = [l for l in lines if l.startswith("CONV_EXCL=")][0][len("CONV_EXCL="):]
    assert "--exclude=" in excl.split(";"), excl


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(list(globals().items())):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"ok   {name}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {str(exc)[:600]}")
    shutil.rmtree(SCRATCH, ignore_errors=True)
    raise SystemExit(1 if failures else 0)
