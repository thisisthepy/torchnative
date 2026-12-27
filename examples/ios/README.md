# torchnative on iOS

The common task of [`examples/`](../README.md) in an iOS app on the arm64 simulator: SmolLM2-135M in
float32, greedy, 32 new tokens after "On-device inference is", on the simulator's CPU, or on an
iPhone's (written, never run: "On an iPhone" below). The token ids
are checked against upstream torch's (`src/commonMain/python/src/main/tn_example/reference.json`, the
same ids as every other example).

Status: `partial`. In the simulator, `cpu` agrees: CI run 46295185611 (macOS runner) generated 32
tokens whose ids equal upstream's (`agrees_with_upstream: true`, 5.77 tokens/s). pypackpack builds all six dependencies for the iOS simulator since pypackpack#185 (the
maturin three, `safetensors`, `tokenizers` and `hf-xet`, through pypackpack#182). A physical iPhone:
the steps are written and nothing has been run on one. The Neural Engine: no example, because
`torchnative.device.npu` has no iOS path and refuses by name.

## Hardware

- The iOS simulator, arm64, on a Mac (CI's macOS runner, like toolchain's ios-e2e).
- A physical iPhone: none has been attached yet.

Where it runs: `.github/workflows/test.yml`'s macOS job runs `.github/scripts/examples_ios.sh` after
the gate, on shard 3 only. The script builds the wheel and the app and runs the common task in a
simulator; its exit code is the step's. The toolchain plugin and python-multiplatform come from
mavenLocal only: nothing is published to Maven Central (owner, 2026-12-11; the organization is over
Central's monthly file limit until 2027-01-01). The script checks out pypackpack, toolchain and
python-multiplatform at `develop` (under the runner's temp) and publishes them to mavenLocal first,
printing their SHAs.

## How it is built

An app built by the toolchain Gradle plugin, the shape of the toolchain repository's `usage-example`
and of `examples/android`:

- `build.gradle.kts`: a Kotlin Multiplatform `iosSimulatorArm64` framework (`Project`, which the
  Xcode project imports) and the `python { }` block. `iosSimulatorArm64()` there registers the
  dependency install for `arm64-apple-ios-simulator`.
- The app's Python is CPython 3.15.0t (free-threaded), python-multiplatform's iOS XCframework
  (`python-3.15.0t-iOS-XCframework.tar.gz`, sha256 `b8c0a4b3...e6b5`), which the bindings plugin
  downloads and stages itself (`preparePythonXcframework`). PyPI's `cp313-abi3` iOS wheel cannot load
  there, so torchnative's `cp315-cp315t-ios_14_0_arm64_iphonesimulator` wheel is built from this
  repository first (below) and read from `build/wheels/`.
- From PyPI: `transformers`. From `pip { jit }`: `numpy`, `safetensors`, `tokenizers`, `regex`, and
  with them `hf-xet` and `pyyaml`, cross-built from source with the recipes in `recipes/`. PyPI has no
  iOS wheel for any of them (checked 2026-11-27).
- `src/iosMain/app.xcodeproj` (from usage-example) builds the app. Its two phases run this build's
  `embedAndSignAppleFrameworkForXcode` and `install-python-phase.sh`, which puts Python.framework, the
  standard library and the app's Python payload into the `.app`.

First the torchnative wheel, from the repository root. It needs the simulator slice of the same
XCframework composed into `.caches/target-python/aarch64-apple-ios-sim-freethreaded`
(`scripts/wheel/ftabi.py` names the layout when it is missing):

```sh
(cd torchnative/rust/torch_c && CARGO_TARGET_DIR=$PWD/target-ft PYO3_CROSS=1 \
  PYO3_CROSS_PYTHON_VERSION=3.15 \
  PYO3_CROSS_LIB_DIR=$PWD/../../../.caches/target-python/aarch64-apple-ios-sim-freethreaded/lib \
  PYO3_CONFIG_FILE=<the 3.15t config ftabi.py names> IPHONEOS_DEPLOYMENT_TARGET=13.0 \
  cargo build --target aarch64-apple-ios-sim --release --no-default-features)
uv run python scripts/wheel/build.py --abi ft --target ios-arm64-sim
mkdir -p examples/ios/build/wheels && cp dist/*-cp315t-ios_*_arm64_iphonesimulator.whl examples/ios/build/wheels/
```

Then the app, with a JDK 17 or 21 and Xcode:

```sh
cd examples/ios
xcodebuild -project src/iosMain/app.xcodeproj -target iosApp -sdk iphonesimulator -arch arm64 \
  -configuration Debug CODE_SIGNING_ALLOWED=NO build
```

## How to run it

```sh
xcrun simctl install <device> build/Debug-iphonesimulator/TorchnativeExample.app
xcrun simctl launch <device> org.thisisthepy.torchnative.example --common-task cpu
cat "$(xcrun simctl get_app_container <device> org.thisisthepy.torchnative.example data)/Documents/common-task.txt"
```

The app runs the task and exits before any UI (`src/iosMain/kotlin/.../CommonTask.ios.kt`). The
first run downloads the model (about 540 MB) into the app's Caches directory.

## On an iPhone

**Never run.** No iPhone has been attached to the build machine. These steps are the simulator's with
the device slice in its place, and any of them may need a fix the first time.

1. Compose the device prefix and build the wheel, from the repository root:

   ```sh
   uv run python scripts/wheel/ios_ft_prefix.py --device <python-3.15.0t-iOS-XCframework.tar.gz>
   TP=$PWD/.caches/target-python/aarch64-apple-ios-freethreaded
   (cd torchnative/rust/torch_c && CARGO_TARGET_DIR=$PWD/target-ft PYO3_CROSS=1 \
     PYO3_CROSS_PYTHON_VERSION=3.15 PYO3_CROSS_LIB_DIR=$TP/lib TORCHNATIVE_PYTHON_FRAMEWORK_DIR=$TP \
     PYO3_CONFIG_FILE=<the 3.15t config ftabi.py names> IPHONEOS_DEPLOYMENT_TARGET=13.0 \
     cargo build --target aarch64-apple-ios --release --no-default-features)
   uv run python scripts/wheel/build.py --abi ft --target ios-arm64
   mkdir -p examples/ios/build/wheels && cp dist/*-cp315t-ios_*_arm64_iphoneos.whl examples/ios/build/wheels/
   ```

2. Publish python-multiplatform's `iosArm64` variant to mavenLocal as well
   (`:python-multiplatform:publishIosArm64PublicationToMavenLocal`, beside the ones
   `.github/scripts/examples_ios.sh` publishes).
3. Build and sign the app. `PLATFORM_NAME`, which Xcode exports as `iphoneos` here, makes
   `build.gradle.kts` declare `iosArm64()` in place of the simulator:

   ```sh
   cd examples/ios
   PLATFORM_NAME=iphoneos ./gradlew preparePythonXcframework
   slice=$PWD/build/xcode-frameworks/Python.xcframework/ios-arm64
   xcodebuild -project src/iosMain/app.xcodeproj -target iosApp -sdk iphoneos -arch arm64 \
     -configuration Debug -allowProvisioningUpdates TEAM_ID=<your Apple team id> \
     FRAMEWORK_SEARCH_PATHS="\$(inherited) $slice" OTHER_LDFLAGS="\$(inherited) -framework Python" build
   ```

4. Install it, run the task, and read the result back (Xcode 15 or later). The project appends the
   team id to the bundle id when one is given:

   ```sh
   app=org.thisisthepy.torchnative.example<your Apple team id>
   xcrun devicectl list devices
   xcrun devicectl device install app --device <id> build/Debug-iphoneos/TorchnativeExample.app
   xcrun devicectl device process launch --console --device <id> $app --common-task cpu
   xcrun devicectl device copy from --device <id> --domain-type appDataContainer \
     --domain-identifier $app \
     --source Documents/common-task.txt --destination build/common-task.txt
   ```

`--common-task npu` ends in `COMMON_TASK_FAILED` on iOS, with "torchnative.device.npu does not resolve
on host 'ios'": the Core ML path converts the model with coremltools on a Mac.

## Expected output

`common-task.txt` holds one line, `COMMON_TASK {...}`, with `device`, `text`, `tokens_per_second`,
`ids` and `agrees_with_upstream`, which must be `true`; or `COMMON_TASK_FAILED: <error>`.

## Last recorded result

| Date | Run, tree | Where | `cpu` |
|---|---|---|---|
| 2026-11-30 | CI run 46295185611 (PR #450) | arm64 simulator on the macOS runner | 32 of 32 ids equal upstream's, 5.77 tokens/s |
| never | | iPhone | not run |

The tokens per second come from a shared CI runner, so they are not a measurement.
