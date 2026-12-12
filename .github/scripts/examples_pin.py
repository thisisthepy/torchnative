"""Check that the examples pin the python-multiplatform and toolchain versions the checkouts publish.

Usage: examples_pin.py <python-multiplatform checkout> <toolchain checkout> <example dir>...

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

The toolchain plugin is the same case one plugin over (2026-12-12): toolchain develop publishes
`toolchainVersion` from its gradle.properties (1.0.0 since its #159), and each example's `toolchain`
pin must equal it. Nothing comes from Maven Central (owner, 2026-12-11); mavenLocal holds only
what the step publishes.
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


def toolchain_published(checkout):
    version = _props(pathlib.Path(checkout) / "gradle.properties").get("toolchainVersion")
    if not version:
        raise SystemExit(f"examples_pin: {checkout}/gradle.properties has no toolchainVersion")
    return version


def check(example, version, toolchain):
    example = pathlib.Path(example)
    errors = []
    toml = (example / "gradle" / "libs.versions.toml").read_text()
    pins = re.findall(r'^python-multiplatform\s*=\s*"([^"]+)"\s*$', toml, re.M)
    if pins != [version]:
        errors.append(f"{example}/gradle/libs.versions.toml pins python-multiplatform {pins}, "
                      f"but the checkout publishes '{version}'")
    tpins = re.findall(r'^toolchain\s*=\s*"([^"]+)"\s*$', toml, re.M)
    if tpins != [toolchain]:
        errors.append(f"{example}/gradle/libs.versions.toml pins toolchain {tpins}, "
                      f"but the toolchain checkout publishes '{toolchain}'")
    gate = _props(example / "gradle.properties").get("typedpython.gate")
    if gate != KSP + version:
        errors.append(f"{example}/gradle.properties sets typedpython.gate={gate!r}, "
                      f"expected '{KSP}{version}'")
    return errors


def main(argv):
    if len(argv) < 4:
        raise SystemExit(__doc__.splitlines()[2])
    version = published(argv[1])
    toolchain = toolchain_published(argv[2])
    examples = argv[3:]
    errors = [e for example in examples for e in check(example, version, toolchain)]
    if errors:
        for e in errors:
            print(f"examples_pin: {e}", file=sys.stderr)
        return 1
    print(f"examples_pin: python-multiplatform {version}, toolchain {toolchain} in {', '.join(examples)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
