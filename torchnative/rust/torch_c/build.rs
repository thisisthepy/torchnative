//! Per-target link wiring that cannot live in `.cargo/config.toml`.
//!
//! RUST_CROSSBUILD.md §0.5 records that iOS is the one target whose link line
//! needs a *path* -- `-F <dir containing Python.framework>` -- and that this
//! path was hardcoded to one machine in the committed `.cargo/config.toml`.
//! Cargo does no environment expansion inside `rustflags`, so the fix cannot be
//! a variable in that file; it has to be a build script, which is also what the
//! same document calls "`Cargo.kt` 가 주입해야 할 값".
//!
//! The contract is therefore:
//!
//! | variable | who sets it | when |
//! |---|---|---|
//! | `TORCHNATIVE_PYTHON_FRAMEWORK_DIR` | the build driver (`Cargo.kt`, or the dev shell) | iOS targets only |
//! | `PYO3_CONFIG_FILE` | same, with `suppress_build_script_link_lines=true` | iOS targets only |
//!
//! Both are needed together and neither is sufficient alone -- PyO3 hardcodes
//! iOS as "links libpython" regardless of the `extension-module` feature, so it
//! keeps emitting `-lpython3.13` for a library that does not exist in the iOS
//! distribution until it is suppressed. §0.5 measured both halves.
//!
//! Missing wiring fails here with a message rather than at link time with
//! `library 'python3.13' not found`, which is what the hardcoded path produced
//! on any machine that was not this one.

use std::path::Path;

const FRAMEWORK_DIR_VAR: &str = "TORCHNATIVE_PYTHON_FRAMEWORK_DIR";

fn main() {
    let target = std::env::var("TARGET").unwrap_or_default();
    println!("cargo::rustc-env=TORCH_C_TARGET={target}");
    println!("cargo::rerun-if-env-changed={FRAMEWORK_DIR_VAR}");

    // `torch_c_cuda` is the cfg key `Cargo.toml`'s CUDA entry is gated on, and
    // `device.rs` reads it too. Declaring it here is what keeps `#[cfg(...)]`
    // in the source from tripping rustc's `unexpected_cfgs` lint -- Cargo
    // auto-declares the keys it knows (features, targets) and cannot know a
    // custom one used inside a `[target.'cfg(...)']` table.
    //
    // `torch_c_no_accelerate` leaves Accelerate out (`Cargo.toml`), and
    // `quant.rs` calls it only where it is linked.
    println!("cargo::rustc-check-cfg=cfg(torch_c_cuda)");
    // Set by `torchnative/rust/native`, which compiles some of these files without Python (issue #710).
    println!("cargo::rustc-check-cfg=cfg(tn_native)");
    println!("cargo::rustc-check-cfg=cfg(torch_c_no_accelerate)");

    // The compute capability the CUDA kernels were compiled for, read at *this*
    // crate's compile time and baked in so `device.rs` can compare a running
    // GPU against it (`option_env!("CUDA_COMPUTE_CAP")`).
    //
    // It is not this crate's variable: `candle-kernels`'s build script requires
    // it on any machine without a GPU, because its own detection is
    // `nvidia-smi --query-gpu=compute_cap` and there is nothing to ask. So on a
    // CUDA build it is always set, and reading it costs nothing; on every other
    // build it is absent and the comparison is skipped rather than guessed.
    println!("cargo::rerun-if-env-changed=CUDA_COMPUTE_CAP");

    // `torch_c_executorch`: the ExecuTorch runtime is linked (issue #315,
    // step R1; Android: issue #350, step R3). The feature alone is not
    // enough: `executorch_rt` is a dependency only on macOS arm64 and Android
    // arm64 (`Cargo.toml`'s target table, which must name the same
    // condition), so on every other target the feature compiles nothing and
    // `src/et.rs` registers only `_et_runtime_info()`, which says so.
    println!("cargo::rustc-check-cfg=cfg(torch_c_executorch)");
    if std::env::var_os("CARGO_FEATURE_EXECUTORCH").is_some() {
        let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
        if (os == "macos" || os == "android") && arch == "aarch64" {
            println!("cargo::rustc-cfg=torch_c_executorch");
        } else {
            println!(
                "cargo::warning=torch_c: feature `executorch` has no effect on {target} \
                 (issues #315, #350); torch._C._et_runtime_info() reports the runtime unavailable"
            );
        }
    }

    // 16 KB pages on Android arm64, with or without the ExecuTorch runtime
    // (leader decision 2026-11-15, issue #352). Android 15 devices may run a
    // 16 KB page kernel, where a library whose LOAD segments are aligned to
    // 4 KB does not load; a 16 KB aligned one still loads on a 4 KB kernel,
    // so older devices are unaffected. NDK r27's lld defaults to 4 KB, so the
    // cdylib link asks for 16 KB explicitly. This is the published wheel's
    // link line too; the dev CI's `android-build` job checks the alignment of
    // every LOAD segment of both builds.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("android")
        && std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
    {
        println!("cargo::rustc-cdylib-link-arg=-Wl,-z,max-page-size=16384");
    }

    if is_ios_device(&target) {
        link_ios_python_framework(&target);
    }
}

/// Physical iOS only. The simulator resolves CPython symbols the way macOS does
/// (`-undefined dynamic_lookup`, in `.cargo/config.toml`), and Mac Catalyst is a
/// third case that has not been tried at all -- so neither is claimed here.
fn is_ios_device(target: &str) -> bool {
    target.contains("-apple-ios") && !target.ends_with("-sim") && !target.contains("macabi")
}

fn link_ios_python_framework(target: &str) {
    let dir = match std::env::var(FRAMEWORK_DIR_VAR) {
        Ok(dir) if !dir.trim().is_empty() => dir,
        _ => panic!(
            "{FRAMEWORK_DIR_VAR} is not set, and target {target} has no linkable \
             libpython -- only Python.framework. Set it to the directory that \
             *contains* Python.framework (for the python-build-standalone iOS \
             distribution, that is the `arm64-iphoneos` directory), and set \
             PYO3_CONFIG_FILE with suppress_build_script_link_lines=true \
             alongside it. See docs/platform/RUST_CROSSBUILD.md §0.5 and docs/design/TORCH_C.md."
        ),
    };

    // Catch the wrong-directory mistake here rather than in the linker, where it
    // reappears as the same "library 'python3.13' not found" this whole path
    // exists to avoid.
    let framework = Path::new(&dir).join("Python.framework");
    if !framework.is_dir() {
        panic!(
            "{FRAMEWORK_DIR_VAR}={dir} does not contain Python.framework. It must \
             point at the directory holding the framework, not at the framework \
             itself and not at the distribution's `lib`."
        );
    }

    // `-L framework=<dir>` is rustc's spelling of clang's `-F <dir>`.
    println!("cargo::rustc-link-search=framework={dir}");
    println!("cargo::rustc-link-lib=framework=Python");
}
