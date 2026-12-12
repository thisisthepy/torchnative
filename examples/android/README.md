# torchnative on Android

The common task of [`examples/`](../README.md) on an Android phone: SmolLM2-135M in float32, greedy,
32 new tokens after "On-device inference is", streamed, on the phone's CPU. The token ids are
checked against upstream torch's, recorded on a host in
`src/commonMain/python/src/main/tn_example/reference.json`. Then the same model with
`.to(device.npu)` through ExecuTorch (#423).

Status: `partial`. The app and the common task are written, and the task agrees with upstream on a
host (below). torchnative's cp315t Android wheel builds and computes on the phone (below). The APK
is not built yet: `pip { jit }` is not wired in the toolchain plugin, the four recipes in
`recipes/` come from the toolchain team, and python-multiplatform 3.15.0 and the toolchain plugin
1.0.0 come from mavenLocal only, since nothing is published to Maven Central (owner, 2026-12-11;
#437).

## Hardware

- Galaxy Z Flip4 (Snapdragon 8+ Gen 1), arm64-v8a.
- Galaxy Tab S9 Ultra (Snapdragon 8 Gen 2), when it is attached.

torchnative's Android wheel is arm64-v8a only, so the app is built for that ABI alone.

## How it is built

A Gradle build of its own, using the toolchain plugin and python-multiplatform (the shape of the
toolchain repository's `usage-example`). The plugin installs the Python dependencies per ABI:

- `torchnative`, from `build/wheels/`. The app's Python is CPython 3.15.0t (free-threaded; the
  toolchain plugin's only runtime), and PyPI's `cp313-abi3` Android wheel cannot load there, so the
  `cp315-cp315t-android_24_arm64_v8a` wheel is built from this repository first (below).
- From PyPI: `transformers` (5.24.1 when last resolved). It is not pinned to 5.15.1, the version
  `reference.json` was written with: 5.15.1 takes tokenizers 0.22.x, whose PyO3 0.26 refuses
  Python 3.15. Upstream torch 2.13.0 with transformers 5.24.1 gives the same 32 ids.
- From `pip { jit }`: `numpy`, `safetensors`, `tokenizers` and `regex`, and with them `hf-xet`,
  `pyyaml` and `pydantic_core`. PyPI has no Android wheels for them (checked 2026-11-25), so they
  are cross-built from source with the recipes in `recipes/` (one `<name>.toml` per package, keys
  as in `[tool.ppp.recipes.<name>]`). Using `pip { jit }` here is the owner's proposal of
  2026-11-25. Run it alone with `./gradlew installPythonDependenciesAndroidArm64`.
- numpy and tokenizers need the NDK's `libc++_shared.so`, which nothing packages yet (planned,
  toolchain Decision 20). A launcher run puts NDK 27.1's copy in the prefix's `lib/`.

First the torchnative wheel, from the repository root. It needs python-multiplatform's Android
3.15t prefix in `.caches/target-python/aarch64-linux-android-freethreaded` (build.py names the
download when it is missing) and cargo-ndk. The `executorch` feature puts `executorch_rt` in the
wheel, which `.to(device.npu)` runs on (#423):

```sh
(cd torchnative/rust/torch_c && CARGO_TARGET_DIR=$PWD/target-ft PYO3_CROSS=1 \
  PYO3_CROSS_PYTHON_VERSION=3.15 \
  PYO3_CROSS_LIB_DIR=$PWD/../../../.caches/target-python/aarch64-linux-android-freethreaded/lib \
  cargo ndk -t arm64-v8a --platform 24 build --release --no-default-features \
    --features executorch)
uv run python scripts/wheel/build.py --abi ft --target android-arm64-v8a
mkdir -p examples/android/build/wheels && cp dist/*-cp315t-android_24_arm64_v8a.whl examples/android/build/wheels/
```

Then the app, with a JDK 17 or 21 (the wrapper's Gradle 8.11.1 does not run on JDK 25):

```sh
cd examples/android && ./gradlew assembleDebug
```

The toolchain plugin and python-multiplatform resolve from mavenLocal until they are published.

## How to run it

```sh
export ANDROID_SERIAL=<the phone's serial>
adb install -r build/outputs/apk/debug/*.apk
adb shell am start -n org.thisisthepy.torchnative.example/.MainActivity --es device cpu --ez headless true
adb logcat -s TorchnativeExample
```

The first run downloads the model (about 540 MB) into the app's files directory. `--es device npu`
runs `.to(device.npu)`. A device that cannot run says so and the run fails; it never falls back to
the CPU.

## Expected output

The last logcat line is `COMMON_TASK {...}` with `device`, `text`, `tokens_per_second`, `ids`, and
`agrees_with_upstream`, which must be `true`. Upstream's text for this task is:

> a very powerful technique for learning from data. It is a powerful technique for learning from
> data because it is a very fast and efficient way to learn from data.

## Recorded results

| Date | Commit | Device | Result |
|---|---|---|---|
| 2026-11-25 | this branch | Mac mini M1 host, torchnative shim (not the phone) | `cpu`: 32 of 32 ids equal upstream's, 36.25 tokens/s. Checks the task's code, not the phone |
| 2026-11-25 | eaaa16c6 | Galaxy Z Flip4, CPython 3.15.0t (python-multiplatform's prefix, a launcher, no app) | the cp315t wheel imports, GIL stays disabled after import, `(x @ x.T).sum()` = 83.0 (correct). Not the common task: transformers' compiled dependencies are not built yet |
| 2026-11-25 | c4ccd9af | Galaxy Z Flip4, CPython 3.15.0t, the same launcher with the dependencies from `installPythonDependenciesAndroidArm64` and NDK 27.1's `libc++_shared.so` (no app) | `cpu`: 32 of 32 ids equal upstream's, 13.45 tokens/s. `npu`: 32 of 32, 0.05 tokens/s, because the timed `generate` includes the in-memory lowering on the first call; a PARTIAL delegation, 333 subgraphs in XnnpackBackend (on the CPU) and the rest on ExecuTorch's portable kernels. transformers 5.24.1, GIL disabled after import. Not the APK yet |
| 2026-12-12 | 4a7a98b6 (PR #492) | Galaxy Z Flip4, the example APK installed on 2026-11-30 with its `torch`, `torchnative`, `functorch` and `torchgen` directories replaced by this commit's cp315t build (the APK itself was not rebuilt) | `cpu`: `agrees_with_upstream: true`, 32 tokens, 9.93 tokens/s. `npu`: `agrees_with_upstream: true`, 32 tokens, about 3 min 44 s for the first call (the lowering on the phone), app peak 2,724,520 kB, not killed by lmkd (it was killed at 3.8 GB on 2026-11-27, #443); 34 delegates in XnnpackBackend (on the CPU), 233 ops on portable kernels. One run each |
| 2026-12-12 | 6c933c08 (PR #494) | Galaxy Z Flip4, the APK built from source at this commit with `./gradlew assembleDebug` (no task excluded; JDK 21; the toolchain plugin 1.0.0-alpha, packpack 1.0.0 and python-multiplatform 3.15.0 from mavenLocal), installed after uninstalling the earlier one | `cpu`: `agrees_with_upstream: true`, 32 tokens, 9.9 tokens/s, `VmHWM` 1,344,296 kB. `npu`: `agrees_with_upstream: true`, 32 tokens, 207 s from launch to the result line (the model was already downloaded by the `cpu` run), last sampled `VmHWM` 2,682,672 kB, no lmkd kill |

`reference.json` was written by `reference.py` with upstream torch 2.13.0 and transformers 5.15.1.
