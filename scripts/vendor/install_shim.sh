#!/bin/sh
# Build `torchnative/rust/torch_c` for the host and drop it into the hole that
# `vendor_torch.sh` left in the vendored tree.
#
# The filename is `_C.abi3.so` (ABI3.md §7 item 2). Upstream ships
# `_C.cpython-313-darwin.so`; both are in importlib's EXTENSION_SUFFIXES, and
# the abi3 tag is the honest one for a Limited-API build.
#
# `cd` into the crate rather than using `--manifest-path`: cargo discovers
# `.cargo/config.toml` from the working directory, and without it the host link
# loses `-undefined dynamic_lookup` (docs/design/TORCH_C.md §3).
set -eu

repo=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
dest=${TORCHNATIVE_VENDOR_DIR:-$repo/torchnative/python}
crate=$repo/torchnative/rust/torch_c
target_dir=${CARGO_TARGET_DIR:-$crate/target}

if [ ! -d "$dest/torch" ]; then
    echo "no vendored tree at $dest/torch -- run scripts/vendor/vendor_torch.sh first" >&2
    exit 1
fi

# Cargo features for the host shim. On macOS arm64 the default is
# `executorch` (the ExecuTorch runtime, issue #315, step R1: leader decision
# 2026-11-14, "the macOS host gate builds with the feature by default"); every
# other host builds exactly as before. `TORCHNATIVE_SHIM_FEATURES` overrides
# it: a feature list, or `none`. tests/run.sh makes the same choice, and must:
# it refuses to run when its build and this one differ (the stale-shim check).
# publish-pypi.yml sets `none`, so no wheel changes.
if [ -z "${TORCHNATIVE_SHIM_FEATURES+set}" ]; then
    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64) TORCHNATIVE_SHIM_FEATURES=executorch ;;
        *) TORCHNATIVE_SHIM_FEATURES=none ;;
    esac
fi
if [ "$TORCHNATIVE_SHIM_FEATURES" = none ] || [ -z "$TORCHNATIVE_SHIM_FEATURES" ]; then
    set --
else
    set -- --features "$TORCHNATIVE_SHIM_FEATURES"
fi
echo "install_shim: cargo features: ${TORCHNATIVE_SHIM_FEATURES}"

# The candle forks are not in the tree (issue #498); cargo needs them on disk.
sh "$(dirname -- "$0")/vendor_candle.sh"

# Neither are the ExecuTorch trees (issue #498): fetched at their pinned commits
# and generated here. Every build carries exir's passes (Python); only a build
# with the `executorch` feature compiles the runtime trees.
case " $(printf '%s' "$TORCHNATIVE_SHIM_FEATURES" | tr ',' ' ') " in
    *" executorch "*) "${PYTHON:-python3}" "$(dirname -- "$0")/fetch_upstream.py" ;;
    *) "${PYTHON:-python3}" "$(dirname -- "$0")/fetch_upstream.py" --only exir ;;
esac

cd -- "$crate"
cargo build --release "$@"

if [ -f "$target_dir/release/lib_C.dylib" ]; then
    artefact=$target_dir/release/lib_C.dylib
elif [ -f "$target_dir/release/lib_C.so" ]; then
    artefact=$target_dir/release/lib_C.so
elif [ -f "$target_dir/release/_C.dll" ]; then
    # A native MSVC build (the Windows gate job, issue #81).
    artefact=$target_dir/release/_C.dll
else
    echo "no host artefact under $target_dir/release" >&2
    exit 1
fi

rm -f "$dest/torch/_C.abi3.so"
cp "$artefact" "$dest/torch/_C.abi3.so"
echo "installed $(basename "$artefact") -> $dest/torch/_C.abi3.so"
# Windows' CPython loads extension modules only as `.pyd`, so the same bytes
# go in under that name too. `_C.abi3.so` stays: the gate compares against it
# and the suites test for it by that name.
case $artefact in
    *.dll)
        rm -f "$dest/torch/_C.pyd"
        cp "$artefact" "$dest/torch/_C.pyd"
        echo "installed $(basename "$artefact") -> $dest/torch/_C.pyd" ;;
esac

# `torch/__init__.py:2179 _manager_path()` refuses to import unless
# `torch/bin/torch_shm_manager` exists on disk -- unconditionally, on every
# non-Windows platform. It is the helper process for sharing tensor storages
# between OS processes; on a phone there is nothing to share with, and we are
# never going to ship it.
#
# Only *existence* is checked here; the path is handed to `_initExtension` and
# is not executed until someone actually uses `torch.multiprocessing`. So a
# zero-byte marker is enough, and it is left as a marker rather than quietly
# fixed up so that the requirement stays visible. Recorded as wall 4 in
# docs/platform/VENDOR.md.
mkdir -p "$dest/torch/bin"
: > "$dest/torch/bin/torch_shm_manager"
echo "placed empty torch/bin/torch_shm_manager (wall 4 -- see docs/platform/VENDOR.md)"
