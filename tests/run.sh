#!/bin/sh
# Build the host artefact, rename it to `_C.abi3.so`, and run the smoke tests
# against it. Renaming is not incidental: cargo emits `lib_C.dylib`, and Python
# only loads a file whose name ends in one of importlib's extension suffixes
# (RUST_CROSSBUILD.md §2).
#
# The suffix is `.abi3.so`, not a bare `.so`: ABI3.md §7 item 2. An untagged
# `_C.so` loads into *any* interpreter, which is precisely the silent failure
# the abi3 build exists to remove -- so the filename should say what it is.
set -eu

tests_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH='' cd -- "$tests_dir/.." && pwd)
crate_dir=$repo_root/torchnative/rust/torch_c
target_dir=${CARGO_TARGET_DIR:-$crate_dir/target}
# Per-checkout, not per-machine. The default used to be a single
# $TMPDIR/torch-c-stage shared by every worktree on the box, and this project
# runs several concurrently: two suites overlapping would stage into the same
# path and each would validate the other's artefact. It was caught by the
# documentation checker reporting ops=168 while compare.py in the same tree
# reported 166 -- a disagreement only possible if the two were reading
# different binaries. That is the false-green shape, and a suite that can
# silently check somebody else's build is worse than one that refuses.
#
# The hash is of the checkout path, so each worktree gets its own and reruns
# in the same worktree still reuse theirs.
stage=${TORCH_C_STAGE:-${TMPDIR:-/tmp}/torch-c-stage-$(printf '%s' "$repo_root" | cksum | cut -d' ' -f1)}

# Fail closed on the interpreter *before* building or running anything.
#
# `${PYTHON:-python3}` below picks whatever `python3` resolves to on $PATH if
# PYTHON is unset, and on this machine that is a bare framework interpreter
# with neither `numpy` nor `typing_extensions` -- running the suite against it
# produced 473 FAIL out of 1311 with nothing actually broken. The same trap
# in the other direction is silent: an interpreter that imports everything but
# is the wrong build, or a partial environment where only some suites fail and
# get misread as real regressions. Refusing before any suite runs turns both
# into one loud, named error instead of a pile of misleading FAILs.
#
# The package list is not guessed. It is every third-party (non-stdlib,
# non-local) top-level import actually reached by the suites under the *same*
# interpreter that runs them, derived by inspecting tests/**/*.py:
#
#   grep -hoE '^(import [A-Za-z0-9_.]+|from [A-Za-z0-9_.]+ import)' \
#       tests/**/test_*.py \
#       | sed -E 's/^(import|from) //; s/ import$//; s/\..*$//' | sort -u
#
# and then reading each non-stdlib hit in context to exclude the ones that are
# not actually required of $PYTHON:
#   - `_C`, `test_shim`, `agree_sweep`, `ggml_ref`, `test_collect2`: local
#     files on PYTHONPATH, not packages.
#   - `torchnative`: this repo's own package.
#   - `executorch` (test_qnn.py): imported only inside a script handed to a
#     *separate* interpreter, $TORCHNATIVE_QNN_PYTHON, by design (ExecuTorch
#     pulls its own torch and must not replace the oracle build).
#   - `vsbig` (test_voice4.py): imported only inside a subprocess script that
#     runs when TORCH_C_VOICE4_ASSETS is set; the test skips by name otherwise.
#   - `build` (test_wheelmatrix.py, `import build as _build`): shadowed by
#     `scripts/wheel/build.py` via an explicit `sys.path.insert(0, ...)` right
#     above the import -- it is this repo's script, not the PyPI `build`
#     package.
#   - `torch`, `torchgen`, `functorch`: this is the line the first version of
#     this guard got wrong. `torch` LOOKS like a third-party import every
#     suite needs, but it is not one thing -- it is either the oracle
#     (upstream, pip-installed, importable stand-alone) or *this repo's own
#     build product* (the vendored tree at torchnative/python/torch, laid
#     down by scripts/vendor/vendor_torch.sh and gitignored, absent in a fresh
#     worktree, on PYTHONPATH only because run.sh puts it there for the
#     capture/checkpoint/device/meta subprocess tests -- see the vendor_shim
#     staleness check above). A preflight that requires `import torch` to
#     succeed under a bare interpreter answers a question about the oracle
#     half by accident and is silent about the vendored half, and either way
#     it is checking a build *output* before the build has run -- the same
#     inversion the old manual publishing script's PUBLISH_PYTHON guard had
#     (main is now published only by release-sync,
#     .github/workflows/release-sync.yml), with "vendor" in place of "install". Its absence in a fresh
#     checkout is normal pre-build state, not a wrong interpreter, so it does
#     not belong here.
# What is left -- numpy, safetensors, transformers, typing_extensions -- is
# imported either at module scope or inside a script the suite hands to
# `sys.executable` (i.e. the *same* interpreter), unconditionally or on a
# path the gate always takes, and every one of the four is a package this
# repository consumes from the environment rather than one it produces, so
# all four are required of $PYTHON. `typing_extensions` is not imported by
# name anywhere in tests/ -- it is `transformers`' and (the oracle) torch's
# own hard runtime dependency (torch's METADATA lists `typing-extensions>=
# 4.10.0`; `import torch` with it hidden fails with exactly ModuleNotFoundError:
# typing_extensions, confirmed by hand), so a $PYTHON that has transformers
# but not typing_extensions still fails deep inside a suite's own `import
# transformers` in a way this preflight would otherwise miss.
#
# `env -u PYTHONPATH` on the check itself: a PYTHONPATH inherited from
# whoever invoked this script (a caller's shell, a wrapper, a test harness
# passing one through to isolate itself) can shadow or add to what the bare
# interpreter sees, making the preflight's verdict depend on the caller
# rather than on the interpreter named by $PYTHON. The suites' own PYTHONPATH
# is set explicitly, below, when they actually run; the preflight should see
# what $PYTHON gets on its own, not what happened to be lying around.
_run_py=${PYTHON:-python3}
_run_py_missing=$(env -u PYTHONPATH "$_run_py" - <<'PYEOF' 2>&1 || true
import importlib
missing = []
for mod in ("numpy", "safetensors", "transformers", "typing_extensions"):
    try:
        importlib.import_module(mod)
    except ImportError as exc:
        missing.append(mod + " (" + str(exc) + ")")
if missing:
    print("\n".join(missing))
PYEOF
)
if [ -n "$_run_py_missing" ]; then
    cat >&2 <<EOF
run.sh: refusing to start -- $_run_py cannot import what the suites need.

Interpreter: $_run_py
Could not import:
$_run_py_missing

This is not a test failure; it means the wrong interpreter is about to run
the gate. Nothing has been built or run yet.

Fix: set PYTHON to this repo's known-good interpreter and re-run:
    PYTHON=<repo>/.caches/spike-venv/bin/python $0
EOF
    exit 1
fi

# `cd` rather than `--manifest-path`: cargo discovers `.cargo/config.toml` from
# the *working directory*, not from the manifest. Building this crate from
# elsewhere silently drops `-undefined dynamic_lookup` and the link fails with
# a wall of undefined `_Py*` symbols. Same trap as the hardcoded iOS `-F` path,
# from the other side -- see build.rs.
#
# Cargo features: the same choice scripts/vendor/install_shim.sh makes (read
# its comment). On macOS arm64 the default is `executorch` (issue #315), so
# tests/export/test_et_runtime.py can fail there if the runtime is missing;
# `TORCHNATIVE_SHIM_FEATURES` overrides it (a list, or `none`). The two must
# agree, and the stale-shim comparison below refuses if they do not.
if [ -z "${TORCHNATIVE_SHIM_FEATURES+set}" ]; then
    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64) TORCHNATIVE_SHIM_FEATURES=executorch ;;
        *) TORCHNATIVE_SHIM_FEATURES=none ;;
    esac
fi
if [ "$TORCHNATIVE_SHIM_FEATURES" = none ] || [ -z "$TORCHNATIVE_SHIM_FEATURES" ]; then
    shim_features=""
else
    shim_features="--features $TORCHNATIVE_SHIM_FEATURES"
fi
echo "run.sh: cargo features: ${TORCHNATIVE_SHIM_FEATURES}"
cd -- "$crate_dir"

# Which CPU this gate ran on (issue #369). CI run 43724321106 died on Windows
# with "Illegal instruction" in the golden self-test, on a runner whose CPU the
# log did not name, so a host-dependent crash could not be told from a build
# defect. One line, never fatal: a failure to read the CPU is printed, not
# raised. The golden runs below use `python -X faulthandler` for the same
# reason: on a fatal signal it prints the Python stack, which names the case.
"${PYTHON:-python3}" - <<'CPUEOF' || printf 'GATE CPU: %s | %s | cores %s | %s\n' "$(uname -m 2>/dev/null || echo unknown)" "${PROCESSOR_IDENTIFIER:-unknown}" "${NUMBER_OF_PROCESSORS:-unknown}" unknown
import os, platform, subprocess, sys
def sysctl(key):
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""
def cpu():
    """(model, features); every probe that cannot be read says unknown."""
    try:
        if sys.platform.startswith("linux"):
            model, flags = None, None
            for line in open("/proc/cpuinfo", encoding="utf-8", errors="replace"):
                if model is None and line.startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                if flags is None and line.startswith(("flags", "Features")):
                    flags = set(line.split(":", 1)[1].split())
            want = ("avx", "avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl", "avx512_fp16", "avx512_bf16", "asimd", "asimdhp", "sve", "sve2")
            if flags is None:
                return model or platform.processor() or "unknown", "unknown"
            return model or platform.processor() or "unknown", " ".join(f for f in want if f in flags) or "none"
        if sys.platform == "darwin":
            if not sysctl("hw.ncpu"):
                return "unknown", "unknown"
            model = sysctl("machdep.cpu.brand_string") or "unknown"
            # hw.optional.<key> is "1" when the CPU has it; a key this Mac does not know prints nothing.
            keys = (("avx1_0", "avx"), ("avx2_0", "avx2"), ("avx512f", "avx512f"), ("fma", "fma"), ("sse4_2", "sse4_2"),
                    ("neon", "neon"), ("neon_fp16", "neon_fp16"), ("arm.FEAT_DotProd", "dotprod"),
                    ("arm.FEAT_I8MM", "i8mm"), ("arm.FEAT_BF16", "bf16"))
            return model, " ".join(label for key, label in keys if sysctl("hw.optional." + key) == "1") or "none"
        if sys.platform == "win32":
            import ctypes
            # winnt.h PF_* constants: 17 XSAVE, 39 AVX, 40 AVX2, 41 AVX512F, SSE family below.
            names = {6: "sse", 13: "sse3", 17: "xsave", 36: "ssse3", 37: "sse4_1", 38: "sse4_2", 39: "avx", 40: "avx2", 41: "avx512f"}
            k = ctypes.windll.kernel32
            model = os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or "unknown"
            return model, " ".join(n for i, n in sorted(names.items()) if k.IsProcessorFeaturePresent(i)) or "none"
    except Exception:  # noqa: BLE001
        pass
    return "unknown", "unknown"
model, feats = cpu()
print(f"GATE CPU: {platform.machine() or 'unknown'} | {model} | cores {os.cpu_count() or 'unknown'} | {feats}")
CPUEOF

# Which kernel tier upstream itself runs here (#442). ATen dispatches its
# vectorised kernels per CPU capability, and on aarch64 the SVE128 tier swaps
# `Vectorized<float>::exp_u20`/`fexp_u20` for FEXPA-based ones, so the oracle
# every agreement test compares against computes differently on an SVE server
# than on a Mac. The tier and the SVE vector length are printed so a parity
# failure can be read against them. Never fatal; upstream is imported without
# PYTHONPATH, so it is the oracle and not the shim.
env -u PYTHONPATH "${PYTHON:-python3}" - <<'ORACLEEOF' || echo "GATE ORACLE: unknown (upstream torch did not import)"
import ctypes, platform, sys
import torch
cap = getattr(getattr(torch.backends, "cpu", None), "get_cpu_capability", lambda: "unknown")()
vl = "n/a"
if sys.platform.startswith("linux") and platform.machine() == "aarch64":
    try:
        # prctl(PR_SVE_GET_VL = 51): the low 16 bits are the vector length in bytes.
        got = ctypes.CDLL(None, use_errno=True).prctl(51, 0, 0, 0, 0)
        vl = f"{(got & 0xffff) * 8} bits" if got >= 0 else "no SVE"
    except Exception:  # noqa: BLE001
        vl = "unknown"
print(f"GATE ORACLE: torch {torch.__version__} | cpu capability {cap} | sve vector length {vl}")
ORACLEEOF
# Which arithmetic upstream's kaiser_window uses here (#447): `1 - r*r` rounded
# twice (clang's build, the shim's model) or fused by gcc into one fma. The
# probe rebuilds upstream's windows under both and says which one matches.
env -u PYTHONPATH "${PYTHON:-python3}" "$repo_root/tests/_support/kaiser_probe.py" \
    || echo "GATE ORACLE kaiser: unknown (the probe failed)"

# Seconds per phase (issue #335): CI printed one number for the whole gate, so
# nobody could see that 93 to 110 of its minutes were after the suites.
gate_phase_t0=$(date +%s)
gate_phase() {
    gate_phase_now=$(date +%s)
    echo "GATE PHASE: $1 took $((gate_phase_now - gate_phase_t0)) s"
    gate_phase_t0=$gate_phase_now
}

# The candle forks are not in the tree (issue #498); cargo needs them on disk.
sh "$repo_root/scripts/vendor/vendor_candle.sh"
gate_phase "candle forks"

# Neither are the ExecuTorch runtime, XNNPACK and exir trees (issue #498): fetched
# at their pinned commits and generated here; a tree that matches its manifest is
# left alone. The gate checks all of them, so all are made.
"$PYTHON" "$repo_root/scripts/vendor/fetch_upstream.py"
gate_phase "upstream trees"

# Unquoted on purpose: empty, or the two words `--features <list>`.
cargo build --release $shim_features
gate_phase "cargo build"

# One gate per stage, and it says so rather than racing.
#
# `$stage` is per-checkout (above), which stops two *worktrees* from validating
# each other's artefact -- but two runs in the SAME worktree still share it, and
# on 2026-09-17 that produced the defect this project keeps finding, in the
# instrument: the second run's `rm -rf "$suite_logs"` deleted the first run's
# logs while it was still writing them. One run died on `cat: ... No such file
# or directory` at 944 ok / 0 FAIL -- a number shaped like a partial pass --
# and three others dropped test_bf16ane.py's whole section, 21 tests, from the
# aggregate **and still exited 0** (1669 reported against 1690 in the logs).
#
# `mkdir` is the lock because it is atomic on every filesystem this runs on:
# it either creates the directory or fails, with no window between the test and
# the take. The holder's pid goes inside so the refusal can name it, and so a
# lock left behind by a crashed run can be distinguished from a live one --
# refusing is honest, but refusing forever because a run was killed is just a
# wedged checkout. The trap releases it on any exit, including the `exec` at
# the end of this script (which replaces this process and would otherwise
# leave the lock held forever -- hence the explicit release before it).
stage_lock="$stage/lock"
mkdir -p "$stage"
if ! mkdir "$stage_lock" 2>/dev/null; then
    holder=$(cat "$stage_lock/pid" 2>/dev/null || echo "")
    if [ -n "$holder" ] && kill -0 "$holder" 2>/dev/null; then
        cat >&2 <<EOF
run.sh: refusing to run -- another gate already holds this stage.

Stage:  $stage
Holder: pid $holder (still running)

Two gates in one stage share \$stage/_C.abi3.so and the suite logs, and the
second one destroys the first one's: that is how a run came out 944 ok / 0 FAIL
mid-way, and how three others silently dropped a whole suite from the aggregate
while exiting 0. Refusing is the honest outcome; racing is not.

Fix: wait for pid $holder to finish, or run with a stage of your own:
    TORCH_C_STAGE=\$TMPDIR/my-gate $0
EOF
        exit 1
    fi
    # Nobody is behind it. Take it over rather than wedging the checkout.
    echo "run.sh: taking over a stale stage lock left by pid ${holder:-unknown}" >&2
    rm -rf "$stage_lock"
    mkdir "$stage_lock" || { echo "run.sh: cannot take $stage_lock" >&2; exit 1; }
fi
echo $$ > "$stage_lock/pid"
trap 'rm -rf "$stage_lock"' EXIT INT TERM HUP

rm -f "$stage/_C.so"
if [ -f "$target_dir/release/lib_C.dylib" ]; then
    cp "$target_dir/release/lib_C.dylib" "$stage/_C.abi3.so"
elif [ -f "$target_dir/release/lib_C.so" ]; then
    cp "$target_dir/release/lib_C.so" "$stage/_C.abi3.so"
elif [ -f "$target_dir/release/_C.dll" ]; then
    # A native MSVC build (issue #81). Windows' CPython imports `_C` from the
    # stage only as `_C.pyd`; `_C.abi3.so` is what this script compares and
    # what TORCH_C_ARTEFACT names.
    cp "$target_dir/release/_C.dll" "$stage/_C.abi3.so"
    rm -f "$stage/_C.pyd"
    cp "$target_dir/release/_C.dll" "$stage/_C.pyd"
else
    echo "no host artefact under $target_dir/release" >&2
    exit 1
fi

# Four tests in test_shim.py (capture/checkpoint/device/meta) do not import
# the artefact staged above -- they shell out to a subprocess that puts the
# vendored tree on PYTHONPATH, and that subprocess loads
# `$vendor_dir/torch/_C.abi3.so`. `scripts/vendor/install_shim.sh` is the only thing
# that writes that file; this script never has. So a source change that only
# this script rebuilds does not reach those four tests -- they would keep
# testing whatever `install_shim.sh` last installed, silently, with a green
# result (docs/graph/CAPTURE.md §8).
#
# Refuse by name rather than install it here: installing would make this
# script a build step for a *different* artefact (the one that ships inside
# the vendored tree) with its own failure modes (torch/bin/torch_shm_manager,
# TORCHNATIVE_VENDOR_DIR) that have nothing to do with "run the smoke tests".
# Comparing bytes rather than mtimes because this crate rebuilds
# byte-identical output when nothing relevant changed (measured: a `touch` +
# rebuild of dtype.rs reproduced the previous dylib exactly on this
# toolchain), so a byte compare does not nag on a no-op rebuild the way an
# mtime check would.
#
# `cmp` distinguishes three outcomes and this has to distinguish them too: 0 is
# same, 1 is differ, anything above 1 is "the comparison itself failed". Reading
# every non-zero as "stale" conflates the check with its own failure -- which
# happened: under memory pressure from a concurrent build the kernel killed
# `cmp` with SIGKILL, the guard read exit 137 as a difference, and the suite
# refused with a message telling the reader to reinstall a shim that was already
# current. That is the repeated defect of this repository wearing a new hat, so
# the two are separated and only one of them is a staleness claim.
vendor_dir=${TORCHNATIVE_VENDOR_DIR:-$repo_root/torchnative/python}
vendor_shim="$vendor_dir/torch/_C.abi3.so"
if [ -f "$vendor_shim" ]; then
    cmp -s "$stage/_C.abi3.so" "$vendor_shim" && cmp_status=0 || cmp_status=$?
else
    cmp_status=0
fi
if [ "$cmp_status" -gt 1 ]; then
    cat >&2 <<EOF
run.sh: refusing to run -- could not compare against $vendor_shim.

\`cmp\` exited $cmp_status, which is neither "same" (0) nor "different" (1), so
whether the vendored shim is current is unknown. This is not a staleness
report. A SIGKILL here has meant memory pressure from a concurrent build;
re-running once the machine is quieter has been enough.
EOF
    exit 1
fi
if [ "$cmp_status" -eq 1 ]; then
    cat >&2 <<EOF
run.sh: refusing to run -- $vendor_shim is stale.

It does not match what was just built from torchnative/rust/torch_c/src. The capture,
checkpoint, device, and meta tests read that file (not this script's
staged artefact) through a vendored-tree subprocess, so running them now
would silently re-test the old build instead of catching a change here.

Fix: run scripts/vendor/install_shim.sh, then re-run this script.
EOF
    exit 1
fi

# macOS SIP strips every `DYLD_*` variable from the environment when it execs
# a protected binary, and `/bin/sh` is one. So `DYLD_LIBRARY_PATH=... sh run.sh`
# arrives here with that variable already gone -- it was in the caller's shell
# and is not in this one. Nothing in this script can restore it, because
# nothing in this script ever saw it.
#
# docs/devices/VULKAN3.md §6.1 is what that cost: the four Vulkan tests skipped saying
# "no vulkan" while the loader was pointed at correctly, and the person who had
# just supplied the loader had no way to tell. A skip that gives a false reason
# is worse than a failure, because it is counted as a pass.
#
# `TORCH_C_DYLD_LIBRARY_PATH` is the way in. It is not a `DYLD_*` name, so it
# survives the exec, and it is re-exported below for the two Python
# invocations that need it -- exporting it here rather than at the top so it is
# obvious that its only purpose is to reach the loader.
if [ -n "${TORCH_C_DYLD_LIBRARY_PATH:-}" ]; then
    DYLD_LIBRARY_PATH="$TORCH_C_DYLD_LIBRARY_PATH${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
    export DYLD_LIBRARY_PATH
fi

# The trap leaves no trace of itself -- a stripped variable is simply absent --
# but it does leave a signature, and this is it. `VK_DRIVER_FILES` is not a
# `DYLD_*` name, so SIP does not strip it; a caller who set one and not the
# other set both and lost one on the way in. Said here as well as in the skip
# line, because this is where a reader is looking when they wonder why.
if [ -n "${VK_DRIVER_FILES:-}" ] && [ -z "${DYLD_LIBRARY_PATH:-}" ]; then
    cat >&2 <<EOF
run.sh: VK_DRIVER_FILES is set but DYLD_LIBRARY_PATH is not.

macOS SIP strips DYLD_* when exec'ing /bin/sh, so if you passed
DYLD_LIBRARY_PATH on this command line it did not reach this script and will
not reach Python. The Vulkan tests will skip -- truthfully, but for a reason
that is about this process and not about your machine.

Pass it as TORCH_C_DYLD_LIBRARY_PATH instead; this script re-exports it.
(docs/devices/VULKAN3.md §6.1)
EOF
fi

# The crate's own unit tests, before the Python suite.
#
# There are 30 of them and **nothing ran them until docs/training/TRAIN2.md noticed**.
# One had been red for an unknown length of time -- `RULE_OPS` was not sorted,
# and its own `assert_eq!(sorted, RULE_OPS)` said so to nobody. A test that
# nothing invokes is not a gate, which is the same finding this repository
# already recorded for the golden self-test and the documentation checker, both
# of which are invoked from this script for exactly that reason.
#
# They cost about a second: the crate is already built by the line above, and
# these are pure-Rust assertions over constant tables with no Python involved.
#
# On macOS the test binary needs the interpreter's libpython in the process
# (issue #302). The crate links with `-undefined dynamic_lookup` and no
# libpython, which is right for an extension module, but the test binary is a
# plain executable. CPython functions bind lazily, so the pure-Rust tests never
# touch them; a CPython *data* symbol (`PyBytes_Type`) is bound when the image
# loads. Without libpython the binary launches only while the linker happens to
# dead-strip every such reference, and it stopped doing so twice: with rustc
# 1.100.0 (#266) and with the code of #239 on the pinned 1.99.1, both as
# `dyld: symbol not found in flat namespace '_PyBytes_Type'`. Inserting the
# gate interpreter's own libpython image makes the symbols resolve whatever the
# linker kept. `dladdr` finds that image, so framework, shared and venv
# interpreters all answer with the real file.
_run_libpython=""
if [ "$(uname -s)" = "Darwin" ]; then
    _run_libpython=$(env -u PYTHONPATH "$_run_py" - <<'PYEOF' || true
import ctypes, os, sys

class Dl_info(ctypes.Structure):
    _fields_ = [("dli_fname", ctypes.c_char_p), ("dli_fbase", ctypes.c_void_p),
                ("dli_sname", ctypes.c_char_p), ("dli_saddr", ctypes.c_void_p)]

info = Dl_info()
libc = ctypes.CDLL(None)
libc.dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(Dl_info)]
addr = ctypes.cast(ctypes.pythonapi.Py_IsInitialized, ctypes.c_void_p).value
if libc.dladdr(addr, ctypes.byref(info)) and info.dli_fname:
    image = os.path.realpath(os.fsdecode(info.dli_fname))
    # A static interpreter is its own image; an executable cannot be inserted.
    if image != os.path.realpath(sys.executable):
        print(image)
PYEOF
)
    if [ -z "$_run_libpython" ]; then
        echo "run.sh: $_run_py has no separate libpython image; the crate unit" \
             "tests run without it and launch only if no CPython data symbol" \
             "survived linking (issue #302)" >&2
    fi
fi
# `TORCHNATIVE_GATE_NO_CRATE_TESTS=1` (leader decision 2026-11-15): the macOS
# gate is three shard jobs of one run (`.github/workflows/test.yml`), and the
# crate unit tests run in shard 1 only; the other two set this. Unset, as on the
# Mac, they run exactly as before.
if [ "${TORCHNATIVE_GATE_NO_CRATE_TESTS:-}" = 1 ]; then
    echo "run.sh: TORCHNATIVE_GATE_NO_CRATE_TESTS=1, crate unit tests run in another shard"
elif [ -n "$_run_libpython" ]; then
    # The insertion goes through cargo's test RUNNER, so only the test binary
    # gets it. Exported for `cargo test` itself it reaches the linker too: `cc`
    # and `xcrun` are arm64e system binaries, the framework's libpython is not
    # arm64e, and dyld aborted them (gate 43574154065: "linking with `cc`
    # failed: signal: 6", "need 'arm64e'"). cargo splits a runner on spaces, so
    # a path with whitespace is refused by name instead of half-applied.
    case "$_run_libpython" in
        *[[:space:]]*)
            echo "run.sh: libpython path '$_run_libpython' contains whitespace;" \
                 "cargo's runner setting cannot carry it (issue #302)" >&2
            exit 1 ;;
    esac
    _run_host=$(rustc -vV | sed -n 's/^host: //p')
    if [ -z "$_run_host" ]; then
        echo "run.sh: rustc -vV named no host triple; cannot set the test runner (issue #302)" >&2
        exit 1
    fi
    _run_runner_var="CARGO_TARGET_$(printf '%s' "$_run_host" | tr 'a-z-' 'A-Z_')_RUNNER"
    echo "run.sh: crate unit tests with $_run_libpython inserted through $_run_runner_var (issue #302)"
    env "$_run_runner_var=/usr/bin/env DYLD_INSERT_LIBRARIES=$_run_libpython" \
        cargo test --release --quiet || exit $?
elif [ "$(uname -s)" = "Linux" ]; then
    # On Linux the references are checked when the binary is linked (#442).
    # pyo3's `extension-module` leaves libpython out of the link, GNU ld
    # refuses the test binary's CPython references (the aarch64 runner: 1100
    # `undefined reference` lines), and the x86_64 runner linked only because
    # rustc links that target with rust-lld by default since 1.90. So the test
    # binary links the gate interpreter's own libpython, with its directory on
    # the rpath. The flags go in through CARGO_TARGET_<host>_RUSTFLAGS, which
    # replaces only `[target.<host>] rustflags` (`.cargo/config.toml` has none
    # for Linux) and is itself ignored when RUSTFLAGS is set, so that refuses.
    if [ -n "${RUSTFLAGS:-}${CARGO_ENCODED_RUSTFLAGS:-}" ]; then
        echo "run.sh: RUSTFLAGS is set, so cargo would ignore the libpython link flags" \
             "the crate unit tests need on Linux (#442); unset it" >&2
        exit 1
    fi
    _run_link=$(env -u PYTHONPATH "$_run_py" "$repo_root/tests/_support/libpython_link.py") || exit 1
    _run_host=$(rustc -vV | sed -n 's/^host: //p')
    if [ -z "$_run_host" ]; then
        echo "run.sh: rustc -vV named no host triple; cannot set the test link flags (#442)" >&2
        exit 1
    fi
    _run_flags_var="CARGO_TARGET_$(printf '%s' "$_run_host" | tr 'a-z-' 'A-Z_')_RUSTFLAGS"
    echo "run.sh: crate unit tests link the interpreter's libpython: $_run_flags_var=$_run_link (#442)"
    env "$_run_flags_var=$_run_link" cargo test --release --quiet || exit $?
else
    cargo test --release --quiet || exit $?
fi
# The reader of the plan file (#710): a crate of its own, without CPython and without dependencies.
if [ "${TORCHNATIVE_GATE_NO_CRATE_TESTS:-}" != 1 ]; then
    cargo test --offline --quiet --manifest-path "$repo_root/torchnative/rust/plan/Cargo.toml" || exit $?
fi
# The CPU kernels without Python (#710), for `export/test_native_kernels.py`, which is in this shard too. From its own
# folder, so that it does not take `torch_c`'s link arguments.
if [ "${TORCHNATIVE_GATE_NO_CRATE_TESTS:-}" != 1 ]; then
    (cd "$repo_root/torchnative/rust/native" && cargo build --release --quiet --locked) || exit $?
    TORCHNATIVE_NATIVE_KERNELS=${CARGO_TARGET_DIR:-$repo_root/torchnative/rust/native/target}/release/tn-kernels
    export TORCHNATIVE_NATIVE_KERNELS
fi
gate_phase "crate unit tests"

# Every `test_*.py` under `tests/` (function subfolders: ops/, bindings/, devices/...),
# not just `test_shim.py`.
#
# One file was the whole suite for a long time, and the cost showed up in
# merges rather than in tests: several rounds land in parallel, all of them
# append before `if __name__ == "__main__"`, and git resolves that as one
# conflict hunk spanning thousands of lines. Reconstructing it by hand has
# twice silently dropped tests that the branch had added -- once seven of
# them, caught only because DOCWATCH markers named them.
#
# Splitting by topic makes those merges disjoint. The files share helpers by
# importing `test_shim`, which is why `tests/_support/` is on PYTHONPATH; each one's
# `__main__` guard keeps that import from running anything.
# `TORCHNATIVE_VULKAN_DYLD`: an opt-in way to let the vulkan tests actually run.
#
# docs/devices/VULKAN3.md §6.1 recorded the trap and left it: macOS SIP **strips
# `DYLD_*` from the environment when a protected binary is exec'd**, and
# `/bin/sh` is one. So `DYLD_LIBRARY_PATH=... sh run.sh` sets a variable that
# this script can still see and the interpreter it launches cannot -- the
# vulkan tests skip saying "no loader", on a machine where the caller supplied
# one. That is the closest thing to a false green this device has produced.
#
# Re-exporting it here, immediately before the interpreter is launched, is the
# fix that document proposed. Under a *different* name, so that a caller who
# exports `DYLD_LIBRARY_PATH` and watches it vanish is not told twice that it
# worked; and opt-in, so a run that does not set it behaves exactly as before
# and the tests skip by name as they always did.
vk_env=""
if [ -n "${TORCHNATIVE_VULKAN_DYLD:-}" ]; then
    vk_env="DYLD_LIBRARY_PATH=$TORCHNATIVE_VULKAN_DYLD"
    echo "vulkan: re-exporting DYLD_LIBRARY_PATH=$TORCHNATIVE_VULKAN_DYLD (SIP strips it through /bin/sh)"
fi

# Each suite's output is also kept, so the Vulkan tally below can be read from
# it. docs/devices/VULKAN5.md §2 is why: on a machine with no Vulkan loader
# every Vulkan test printed "(skipped ...)" and then `ok`, and this gate came
# out 0 FAIL having executed none of them. Suites now print `SKIP` for those
# and a `VULKAN:` tally line; `vulkan_coverage.py` adds the tallies up and says
# UNVERIFIED when nothing ran. With TORCHNATIVE_REQUIRE_VULKAN=1 a skip fails
# the gate -- the only form of this run that is evidence for a Vulkan kernel.
#
# The loop itself now lives in `suite_ledger.py`, and the logs go in a
# PID-suffixed directory rather than one shared `$stage/suite-logs` that the
# next run began by deleting. The shell version could not notice what it lost:
# `cat` was the only reader, a missing section was simply absent, and no count
# was ever compared with anything. The ledger accounts for every `test_*.py`
# file, re-reads each log from disk after the loop, and fails naming the suite
# if what it printed and what is on disk disagree -- see its docstring, and
# `test_gatelock.py` for the collision staged deliberately.
#
# Finished runs' directories are left behind on purpose (~390 KB each,
# in $TMPDIR, which the OS purges). Reaping them would mean deleting a
# directory this run does not own, which is the move that caused the
# defect above; the storage is not worth reintroducing it.
#
# `TORCHNATIVE_GATE_RUNNER`: set only by `.github/workflows/test.yml` (issue
# #24). It names a hosted runner in `.github/scripts/gate_suites.py`, and the ledger
# then does not execute the suites that runner cannot run -- printing a SKIP
# line for each, by name and with the reason -- and refuses to start if a
# suite is in neither the CI list nor the local-only list. Unset, as it is on
# the Mac, every suite runs exactly as before. Never set it locally to make a
# gate shorter: the shortened run would read as the full gate.
#
# `TORCHNATIVE_GATE_JOBS` (issue #335), read by the ledger: how many
# parallel-safe suites run side by side. Unset here, so the Mac runs every
# suite alone as before (AGENTS 14.3: load turns CoreML answers silent);
# `.github/workflows/test.yml` sets it to the runner's core count. The suites
# and the ledger numbers are the same either way.
if [ -n "${TORCHNATIVE_GATE_RUNNER:-}" ]; then
    echo "gate: CI runner '$TORCHNATIVE_GATE_RUNNER' -- suites it cannot run are skipped by name (.github/scripts/gate_suites.py)"
fi
suite_failed=0
# Windows' CPython splits PYTHONPATH on `;` and reads `C:\...` paths, so under
# Git Bash on the Windows gate runner (issue #81) the two entries are written
# that way rather than left to MSYS's argument conversion.
suite_pythonpath="$stage:$tests_dir/_support"
case $(uname -s) in
    MINGW*|MSYS*|CYGWIN*)
        suite_pythonpath="$(cygpath -w "$stage");$(cygpath -w "$tests_dir/_support")" ;;
esac
suite_logs="$stage/suite-logs.$$"
rm -rf "$suite_logs"
mkdir -p "$suite_logs"
# `TORCHNATIVE_GATE_SHARD=K/N` (leader decision 2026-11-15): the ledger runs only
# the suites of shard K and prints one SHARD line for each of the others
# (`.github/scripts/gate_suites.py shard()`). Like TORCHNATIVE_GATE_RUNNER it is
# set only by test.yml; never set it locally, a shard reads as the full gate.
if [ -n "${TORCHNATIVE_GATE_SHARD:-}" ]; then
    echo "gate: shard '$TORCHNATIVE_GATE_SHARD' -- the suites of the other shards are not run here"
fi
"${PYTHON:-python3}" "$tests_dir/suite_ledger.py" \
    --logs "$suite_logs" --pytests "$tests_dir" \
    --python "${PYTHON:-python3}" \
    ${TORCHNATIVE_GATE_SHARD:+--shard "$TORCHNATIVE_GATE_SHARD"} \
    --suite-env "PYTHONPATH=$suite_pythonpath" \
    ${vk_env:+--suite-env "$vk_env"} \
    ${TORCHNATIVE_GATE_RUNNER:+--runner "$TORCHNATIVE_GATE_RUNNER"} \
    -- $(find "$tests_dir" -name 'test_*.py' -not -path '*/__pycache__/*' | sort) || suite_failed=1
"${PYTHON:-python3}" "$tests_dir/_support/vulkan_coverage.py" "$suite_logs"/*.log || suite_failed=1
gate_phase "suites"
[ "$suite_failed" -eq 0 ] || exit 1
# `TORCHNATIVE_GATE_SUITES_ONLY=1` (leader decision 2026-11-15): stop here, with
# the suites' own status. The golden self-test and DOCWATCH read no suite log
# (DOCWATCH runs its own probes), so one shard job runs them and the others
# set this.
if [ "${TORCHNATIVE_GATE_SUITES_ONLY:-}" = 1 ]; then
    echo "run.sh: TORCHNATIVE_GATE_SUITES_ONLY=1, the golden self-test and DOCWATCH run in another shard"
    exit 0
fi

# The golden harness has its own self-test -- it injects a fault shaped like a
# plausible misimplementation at each comparator and checks the comparator
# rejects it. Nothing invoked it, so the gate existed without ever being pulled;
# it caught that the previous injection reached exactly one case out of 1781.
# It builds nothing, so it costs a few seconds here.
#
# TORCH_C_ARTEFACT points it at the artefact this script just staged, since
# tests/golden/loader.py otherwise falls back to a fixed cache path that may
# hold an entirely different build.
TORCH_C_ARTEFACT="$stage/_C.abi3.so" \
    "${PYTHON:-python3}" -X faulthandler "$repo_root/tests/golden/compare.py" --self-test || exit $?
gate_phase "golden self-test"

# The documentation checker, for the same reason the golden self-test is here:
# a gate nobody pulls is not a gate. An audit found false claims spread across
# six of eleven load-bearing documents, and every one arrived the same way --
# a later commit closed a gap and nobody returned to the document that had
# named it. The markers assert only what has a single ground truth (an op in
# `_aten_implemented()`, a key in a table, a count read from a suite's own
# summary line), so this cannot cry wolf on prose; docs/verification/DOCWATCH.md says what
# it structurally cannot see.
#
# README.md is passed explicitly. With no arguments the checker scans `docs/*.md`
# only -- so the fifteen markers on the README, which hold down every number a
# reader of the front page sees, were outside the gate while every number in
# `docs/` was inside it. The claims most likely to be read were the ones least
# likely to be checked.
# `find`, not `"$repo_root"/docs/*.md`. A shell glob does not recurse, and the
# documents now live in `docs/<folder>/` (docs/README.md is the index). With the
# glob, the moment a document moved into a subfolder it left DOCWATCH silently:
# the gate stays green and the marker count gets *smaller*, which is the
# "verification that cannot fail" shape AGENTS.md §17.5 records. The count is the
# proof -- it went 1070 -> 1070 across the move, not down.
# `test_docrefs.py` fails if this glob comes back, here or in check_docs.py.
doc_files=$(find "$repo_root/docs" -name '*.md' | sort)
# `$vk_env` too: the `vulkan_tests_ok` count re-runs test_vulkan4.py, and
# without it a machine that selected its loader through TORCHNATIVE_VULKAN_DYLD
# would report that marker SKIPPED while the suites above had run on the GPU.
# `exec` replaces this process, so the EXIT trap never fires: release the lock
# by hand here or every run would leave its stage locked for the next one.
rm -rf "$stage_lock"
trap - EXIT INT TERM HUP
exec env $vk_env TORCH_C_ARTEFACT="$stage/_C.abi3.so" \
    "${PYTHON:-python3}" "$repo_root/tests/docwatch/check_docs.py" \
        $doc_files "$repo_root/README.md"
