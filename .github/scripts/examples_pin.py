"""Check that the examples pin the python-multiplatform version the checkout publishes.

Usage: examples_pin.py <python-multiplatform checkout> [--toolchain <toolchain checkout>] <example dir>...

examples_ios.sh publishes python-multiplatform's develop to mavenLocal and builds examples/ios
against it. Run 48639743677 (2026-12-11) stopped 20 minutes in with only "plugin was not found":
develop had moved from 3.15.0-alpha03 to the stable 3.15.0 (python-multiplatform #377), and the
examples still asked for 3.15.0-alpha03. This runs after the checkouts and before any publish, and
refuses by name.

The published version is `pythonVersion`, plus `-libraryVersionSuffix` when that suffix is not
empty (python-multiplatform's gradle.properties says so). Each example's
`gradle/libs.versions.toml` pins `python-multiplatform` to it, and its `gradle.properties` sets the
toolchain plugin's `typedpython.gate` to `org.thisisthepy:python-multiplatform-ksp:<that version>`,
because the toolchain's default gate is its own constant and moves separately.

With `--toolchain <checkout>`, each example's `toolchain` pin must equal that checkout's
`toolchainVersion` (its gradle.properties): toolchain's develop moved from 1.0.0-alpha to 1.0.0
(toolchain #159, 2026-12-11), and examples_ios.sh publishes that develop to mavenLocal.
"""

import pathlib
import re
import sys

KSP = "org.thisisthepy:python-multiplatform-ksp:"


def _props(path):
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def published(checkout):
    props = _props(pathlib.Path(checkout) / "gradle.properties")
    version = props.get("pythonVersion")
    if not version:
        raise SystemExit(f"examples_pin: {checkout}/gradle.properties has no pythonVersion")
    suffix = props.get("libraryVersionSuffix", "")
    return f"{version}-{suffix}" if suffix else version


def toolchain_version(checkout):
    version = _props(pathlib.Path(checkout) / "gradle.properties").get("toolchainVersion")
    if not version:
        raise SystemExit(f"examples_pin: {checkout}/gradle.properties has no toolchainVersion")
    return version


def check(example, version, toolchain=None):
    example = pathlib.Path(example)
    errors = []
    toml = (example / "gradle" / "libs.versions.toml").read_text()
    pins = re.findall(r'^python-multiplatform\s*=\s*"([^"]+)"\s*$', toml, re.M)
    if pins != [version]:
        errors.append(f"{example}/gradle/libs.versions.toml pins python-multiplatform {pins}, "
                      f"but the checkout publishes '{version}'")
    gate = _props(example / "gradle.properties").get("typedpython.gate")
    if gate != KSP + version:
        errors.append(f"{example}/gradle.properties sets typedpython.gate={gate!r}, "
                      f"expected '{KSP}{version}'")
    if toolchain is not None:
        tpins = re.findall(r'^toolchain\s*=\s*"([^"]+)"\s*$', toml, re.M)
        if tpins != [toolchain]:
            errors.append(f"{example}/gradle/libs.versions.toml pins toolchain {tpins}, "
                          f"but the toolchain checkout publishes '{toolchain}'")
    return errors


def main(argv):
    args = list(argv[1:])
    toolchain = None
    if "--toolchain" in args:
        i = args.index("--toolchain")
        if i + 1 >= len(args):
            raise SystemExit(__doc__.splitlines()[2])
        toolchain = toolchain_version(args[i + 1])
        del args[i:i + 2]
    if len(args) < 2:
        raise SystemExit(__doc__.splitlines()[2])
    version = published(args[0])
    examples = args[1:]
    errors = [e for example in examples for e in check(example, version, toolchain)]
    if errors:
        for e in errors:
            print(f"examples_pin: {e}", file=sys.stderr)
        return 1
    also = f", toolchain {toolchain}" if toolchain is not None else ""
    print(f"examples_pin: python-multiplatform {version}{also} in {', '.join(examples)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
