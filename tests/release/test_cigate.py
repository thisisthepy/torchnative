"""The CI gate (issue #24): what runs where, and that nothing drops out.

`.github/workflows/test.yml` runs `run.sh` on hosted runners, where a Metal
GPU, the Neural Engine, a Vulkan loader, `adb` and the Intel NPU are all
absent. A suite that cannot run there is skipped **by name**, and the
CI report lists it as local-only rather than as passed. The list of which
suite runs on which runner is `.github/scripts/gate_suites.py`.

The requirement this file holds down (AGENTS.md §17.5): **the suites run on CI
plus the suites left local-only must equal the full gate.** This repository
has already been fooled by a gate that printed `SKIP=0` while 24 tests
skipped silently, so the obvious failure here is a CI that turns green on a
subset while people read it as the whole gate. Three things can cause that,
and each one has a test below:

* a new `test_*.py` lands and is in neither list -- `gate_suites` must refuse
  it by name, both here (this suite runs in every gate, local included) and in
  `suite_ledger.py --runner`, before a single suite runs on CI;
* a suite that is not planned for a runner is dropped there without a trace --
  it must print a `SKIP` line naming it and the reason, so the ledger counts it;
* the report renders a run with skipped or missing suites as a pass -- it
  must say UNVERIFIED and NOT RUN for them, and refuse a missing log.

What this file cannot see: whether a suite planned for a runner really works
there. The Linux runner had never run this gate before #24, so the plan in
`gate_suites.py` is a static classification. The first CI run is what tests
it; a suite that FAILs there for a platform reason has to be moved to
local-only **with the reason**, never dropped from `SUITES`.

Nothing here imports torch or the shim. It reads `.github/scripts/gate_suites.py`,
runs `suite_ledger.py` on throwaway suites in a temporary directory, and reads
the workflow as text and YAML.
"""

import importlib.util
import os
import pathlib
import re
import subprocess
import sys
import tempfile

import _skip

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
MANIFEST = REPO / ".github" / "scripts" / "gate_suites.py"
LEDGER = HERE.parent / "suite_ledger.py"
WORKFLOW = REPO / ".github" / "workflows" / "test.yml"
RUN_SH = HERE.parent / "run.sh"
CHECK_DOCS = REPO / "tests" / "docwatch" / "check_docs.py"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # `dataclasses` looks the module up in sys.modules while building a class.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _gs():
    return _load(MANIFEST, "_gate_suites_under_test")


def _on_disk():
    return sorted(p.relative_to(HERE.parent).as_posix()
                  for p in HERE.parent.rglob("test_*.py")
                  if "__pycache__" not in p.parts)


# ---------------------------------------------------------------------------
# The partition
# ---------------------------------------------------------------------------

def test_every_suite_on_disk_is_in_the_manifest_and_nothing_else_is():
    gs = _gs()
    problems = gs.check(_on_disk())
    assert problems == [], "\n".join(problems)


def test_ci_suites_plus_local_only_suites_is_the_full_gate():
    gs = _gs()
    disk = set(_on_disk())
    ci = set(gs.ci_suites())
    local = set(gs.local_only())
    assert ci | local == disk, sorted(disk ^ (ci | local))
    assert not (ci & local), sorted(ci & local)


def test_a_new_suite_in_neither_list_is_refused_by_name():
    gs = _gs()
    problems = gs.check(_on_disk() + ["test_brand_new_round.py"])
    assert any("test_brand_new_round.py" in p for p in problems), problems
    problems = gs.check([n for n in _on_disk() if n != "_support/test_shim.py"])
    assert any("_support/test_shim.py" in p for p in problems), problems


def test_a_suite_that_would_import_upstreams_torch_is_refused():
    gs = _gs()
    assert gs.wrong_torch() == [], "\n".join(gs.wrong_torch())
    known = next(iter(gs.UPSTREAM_TORCH), None)
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        (folder / "test_blind.py").write_text("import _skip\nimport torch\n")
        (folder / "test_sees.py").write_text("sys.path.insert(0, str(ROOT / 'torchnative' / 'python'))\nimport torch\n")
        problems = gs.wrong_torch(folder)
    assert any("test_blind.py" in p for p in problems) and not any("test_sees.py" in p for p in problems), problems
    assert known is None or any(known in p and "remove" in p for p in problems), problems


def test_every_suite_kept_off_a_runner_says_why():
    gs = _gs()
    for name, runners in gs.SUITES.items():
        assert set(runners) <= set(gs.RUNNERS), (name, runners)
        for runner in sorted(set(gs.RUNNERS) - set(runners)):
            why = gs.why_not(name, runner)
            assert len(why.strip()) > 20, (
                f"{name} is kept off {runner!r} with no reason: {why!r}")
    stray = sorted(set(gs.WHY_NOT) - set(gs.SUITES))
    assert not stray, stray
    # A runner-wide reason belongs to a runner, and names the issue that
    # retires it (the Windows one is #81).
    assert set(gs.WHY_NOT_ON) <= set(gs.RUNNERS), sorted(gs.WHY_NOT_ON)
    for runner, why in gs.WHY_NOT_ON.items():
        assert "issue #" in why, (runner, why)


def test_a_reason_without_an_exclusion_is_refused():
    """A WHY_NOT entry for a suite that runs everywhere reads as an exclusion
    that is not one -- a reader of the report would believe the wrong list."""
    gs = _gs()
    for name, runners in gs.SUITES.items():
        if set(runners) == set(gs.RUNNERS):
            assert name not in gs.WHY_NOT, name


def test_the_plan_for_a_runner_names_every_suite_exactly_once():
    gs = _gs()
    disk = _on_disk()
    for runner in gs.RUNNERS:
        run, skipped, problems = gs.plan(runner, disk)
        assert problems == [], problems
        assert sorted(run + list(skipped)) == disk, runner
        for name, why in skipped.items():
            assert why.strip(), name
    try:
        gs.plan("windows-arm", disk)
    except ValueError as e:
        assert "windows-arm" in str(e), e
    else:
        raise AssertionError("an unknown runner name was planned for, not refused")


# ---------------------------------------------------------------------------
# The ledger, driven on throwaway suites
# ---------------------------------------------------------------------------

_MANIFEST_FIXTURE = '''
RUNNERS = {"linux": "fixture linux", "macos": "fixture macos"}
SUITES = {
    "test_runs.py": ("linux", "macos"),
    "test_mac_only.py": ("macos",),
    "test_local.py": (),
}
WHY_NOT = {
    "test_mac_only.py": "fixture: needs something only the macos runner has",
    "test_local.py": "fixture: needs a device no hosted runner has",
}
'''


def _fixture_dir(tmp, extra=()):
    d = pathlib.Path(tmp) / "pytests"
    d.mkdir()
    sentinel = pathlib.Path(tmp) / "ran"
    sentinel.mkdir()
    for name in ("test_runs.py", "test_mac_only.py", "test_local.py") + tuple(extra):
        (d / name).write_text(
            "import pathlib\n"
            f"pathlib.Path({str(sentinel)!r}, {name!r}).write_text('x')\n"
            "print('ok   test_one')\n")
    manifest = pathlib.Path(tmp) / "manifest.py"
    gs_src = MANIFEST.read_text()
    # The fixture manifest reuses gate_suites' functions with fixture tables.
    manifest.write_text(gs_src + "\n" + _MANIFEST_FIXTURE)
    return d, sentinel, manifest


def _ledger(d, manifest, logs, *extra):
    suites = sorted(str(p) for p in d.glob("test_*.py"))
    return subprocess.run(
        [sys.executable, str(LEDGER), "--logs", str(logs), "--pytests", str(d),
         "--python", sys.executable, *extra, "--manifest", str(manifest),
         "--", *suites],
        capture_output=True, text=True)


def test_the_ledger_skips_by_name_what_the_runner_cannot_run():
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        d, sentinel, manifest = _fixture_dir(tmp)
        proc = _ledger(d, manifest, pathlib.Path(tmp) / "logs", "--runner", "linux")
        out = proc.stdout
        assert proc.returncode == 0, out + proc.stderr
        assert sorted(p.name for p in sentinel.iterdir()) == ["test_runs.py"], (
            "a suite not planned for this runner was executed anyway: "
            + str(sorted(p.name for p in sentinel.iterdir())))
        for name in ("test_mac_only", "test_local"):
            line = [ln for ln in out.splitlines() if ln.startswith(f"SKIP {name}:")]
            assert line, f"no SKIP line names {name}:\n{out}"
            assert "fixture:" in line[0], line[0]
        assert "suites=3/3" in out, out
        assert "SKIP=2" in out, out
        plan = [ln for ln in out.splitlines() if ln.startswith("CI PLAN:")]
        assert plan and "runner=linux" in plan[0] and "ran=1/3" in plan[0], out
        assert "test_local.py" in plan[0] and "test_mac_only.py" in plan[0], plan


def test_the_ledger_refuses_a_suite_the_manifest_does_not_name():
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        d, sentinel, manifest = _fixture_dir(tmp, extra=("test_unlisted.py",))
        proc = _ledger(d, manifest, pathlib.Path(tmp) / "logs", "--runner", "linux")
        assert proc.returncode != 0, proc.stdout
        assert "test_unlisted.py" in proc.stdout, proc.stdout
        assert not any(sentinel.iterdir()), (
            "the ledger ran suites before refusing an unplanned one")


def test_the_ledger_refuses_an_unknown_runner():
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        d, sentinel, manifest = _fixture_dir(tmp)
        proc = _ledger(d, manifest, pathlib.Path(tmp) / "logs", "--runner", "lnux")
        assert proc.returncode != 0, proc.stdout
        assert "lnux" in proc.stdout + proc.stderr
        assert not any(sentinel.iterdir())


def test_without_a_runner_the_ledger_runs_everything_as_before():
    """The local gate does not set a runner; nothing is skipped there."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        d, sentinel, manifest = _fixture_dir(tmp)
        proc = _ledger(d, manifest, pathlib.Path(tmp) / "logs")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert len(list(sentinel.iterdir())) == 3, proc.stdout
        assert "SKIP=0" in proc.stdout, proc.stdout
        assert "CI PLAN:" not in proc.stdout, proc.stdout


def test_run_sh_hands_the_runner_to_the_ledger():
    text = RUN_SH.read_text()
    assert "TORCHNATIVE_GATE_RUNNER" in text
    assert '--runner "$TORCHNATIVE_GATE_RUNNER"' in text, (
        "run.sh no longer passes TORCHNATIVE_GATE_RUNNER to suite_ledger.py, so "
        "a CI runner would run suites it cannot run")


EXAMPLES_IOS = REPO / ".github" / "scripts" / "examples_ios.sh"


def test_the_macos_job_runs_the_ios_example_in_the_simulator_on_shard_3():
    """Issue #437: examples/ios is built and run in the simulator by the macOS job (leader,
    2026-11-27: "shard 3 only, check out pypackpack, toolchain and python-multiplatform at
    develop under .ci/, publishToMavenLocal, print the three SHAs in the log", as toolchain's
    ios-e2e does).

    The step runs once (shard 3), after the gate, even when the gate is red, and the script's
    exit code is the step's. The script checks out the three repositories at develop and prints
    their SHAs, says the three are consumed from mavenLocal only (owner, 2026-12-11: no Maven
    Central publishing; the organization is over Central's monthly file limit until 2027-01-01)
    with no plan to switch to Central, and passes only on a COMMON_TASK line whose ids agree with
    upstream's.

    Able to fail: drop the step, run it on every shard or before the gate, swallow its exit code,
    drop a checkout or the SHA print, or let a run that does not agree pass, and one assertion is
    red. What it cannot see: whether the app runs; that is the step's own verdict.
    """
    doc = _yaml()
    steps = doc["jobs"]["macos"]["steps"]
    runs = [str(s.get("run", "")) for s in steps]
    example = [i for i, r in enumerate(runs) if ".github/scripts/examples_ios.sh" in r]
    assert len(example) == 1, example
    i = example[0]
    gate = [k for k, r in enumerate(runs) if "tests/run.sh" in r][0]
    assert i > gate, (i, gate)
    step = steps[i]
    cond = str(step.get("if", ""))
    assert "always()" in cond and "matrix.shard == 3" in cond, cond
    assert not step.get("continue-on-error"), step
    assert "|| true" not in step["run"], step["run"]
    script = EXAMPLES_IOS.read_text()
    loop = [line for line in script.splitlines() if line.startswith("for name in ")]
    assert len(loop) == 1, loop
    for repo in ("pypackpack", "toolchain", "python-multiplatform"):
        assert repo in [w.strip(";") for w in loop[0].split()], (repo, loop)
    assert "https://github.com/thisisthepy/$name" in script, "the checkouts are not thisisthepy's"
    assert "--branch develop" in script and ".ci/" in script, "the three are not checked out at develop under .ci/"
    assert "rev-parse HEAD" in script, "the three SHAs are not printed"
    assert "mavenLocal only" in script and "2026-12-11" in script, "no note that the three come from mavenLocal only"
    assert "once they are published" not in script, "the script still plans a switch to Maven Central"
    assert "set -euo pipefail" in script
    assert '"agrees_with_upstream": true' in script, "a run that disagrees would pass"


def test_the_ios_example_step_has_a_pinned_uv_before_it_publishes_to_maven_local():
    """Run 45990525704: the examples/ios step stopped in python-multiplatform-ksp's
    `typedpythonGateBundle`, which runs `uv build` while it publishes to mavenLocal, with
    `FileNotFoundError: ... 'uv'`. The macOS runner has no uv. Leader, 2026-11-28: "install uv
    in that step (astral-sh/setup-uv, pinned)".

    A setup-uv step comes before the example step in the macOS job, under the same shard-3
    condition. The action is pinned to an exact release, and uv to an exact version (pypackpack's
    own CI pins, since pypackpack installs the app's dependencies with it). The script does not
    install a second, unpinned uv.

    Able to fail: drop the step, move it after the example, run it on another shard only, use a
    floating tag (`@v5`) or no `version`, or pip-install uv in the script, and one assertion is
    red. What it cannot see: whether that uv version builds the bundle; the step's run is that check.
    """
    import re
    steps = _yaml()["jobs"]["macos"]["steps"]
    runs = [str(s.get("run", "")) for s in steps]
    example = [i for i, r in enumerate(runs) if ".github/scripts/examples_ios.sh" in r][0]
    uv = [i for i, s in enumerate(steps) if str(s.get("uses", "")).startswith("astral-sh/setup-uv@")]
    assert len(uv) == 1, uv
    step = steps[uv[0]]
    assert uv[0] < example, (uv[0], example)
    assert str(step.get("if", "")) == str(steps[example].get("if", "")), (step.get("if"), steps[example].get("if"))
    assert re.fullmatch(r"astral-sh/setup-uv@v\d+\.\d+\.\d+", step["uses"]), step["uses"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", str(step.get("with", {}).get("version", ""))), step.get("with")
    script = EXAMPLES_IOS.read_text()
    assert not re.search(r"pip install\b.*\buv\b", script), "the script installs its own unpinned uv"


EXAMPLES_PIN = REPO / ".github" / "scripts" / "examples_pin.py"
EXAMPLES = (REPO / "examples" / "android", REPO / "examples" / "ios")


def _pin_fixture(tmp, python_version, suffix, pin, gate, toolchain_version="1.0.0", toolchain_pin="1.0.0"):
    pm = pathlib.Path(tmp) / "python-multiplatform"
    pm.mkdir()
    (pm / "gradle.properties").write_text(
        f"pythonVersion={python_version}\nlibraryVersionSuffix={suffix}\n")
    tc = pathlib.Path(tmp) / "toolchain"
    tc.mkdir()
    (tc / "gradle.properties").write_text(f"toolchainVersion={toolchain_version}\npackpackVersion=1.0.0\n")
    ex = pathlib.Path(tmp) / "example"
    (ex / "gradle").mkdir(parents=True)
    (ex / "gradle" / "libs.versions.toml").write_text(
        f'[versions]\npython-multiplatform = "{pin}"\ntoolchain = "{toolchain_pin}"\n')
    (ex / "gradle.properties").write_text(
        "kotlin.code.style=official\n" + (f"typedpython.gate={gate}\n" if gate is not None else ""))
    return pm, tc, ex


def _run_pin(pm, tc, *examples):
    return subprocess.run([sys.executable, str(EXAMPLES_PIN), str(pm), str(tc), *map(str, examples)],
                          capture_output=True, text=True)


def test_the_examples_pin_check_refuses_a_version_python_multiplatform_does_not_publish():
    """Run 48639743677 (#484's CI, 2026-12-11): python-multiplatform develop moved from
    3.15.0-alpha03 to the stable 3.15.0 (its ce30c131, #377), the step published 3.15.0 to
    mavenLocal, and examples/ios still asked for 3.15.0-alpha03; Gradle said only "plugin was not
    found", 20 minutes into the step. `examples_pin.py` compares each example's pin with the
    version the checkout publishes (`pythonVersion`, plus `-libraryVersionSuffix` when that is not
    empty), and the toolchain plugin's `typedpython.gate` with the same version (the toolchain's
    default gate is a separate constant that moves on its own), and refuses by name.

    Able to fail: ignore the suffix rule, skip the gate, or exit 0 on a mismatch, and one case
    below is red. What it cannot see: whether that version builds; the step is that check.
    """
    gate = "org.thisisthepy:python-multiplatform-ksp:"
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        pm, tc, ex = _pin_fixture(tmp, "3.15.0", "", "3.15.0-alpha03", gate + "3.15.0-alpha03")
        r = _run_pin(pm, tc, ex)
        assert r.returncode != 0, r.stdout
        assert "3.15.0-alpha03" in r.stderr and "'3.15.0'" in r.stderr, r.stderr
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        pm, tc, ex = _pin_fixture(tmp, "3.15.0", "alpha03", "3.15.0-alpha03", gate + "3.15.0-alpha03")
        r = _run_pin(pm, tc, ex)
        assert r.returncode == 0, r.stderr
        assert "3.15.0-alpha03" in r.stdout, r.stdout
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        pm, tc, ex = _pin_fixture(tmp, "3.15.0", "", "3.15.0", gate + "3.15.0-alpha03")
        r = _run_pin(pm, tc, ex)
        assert r.returncode != 0 and "typedpython.gate" in r.stderr, (r.returncode, r.stderr)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        pm, tc, ex = _pin_fixture(tmp, "3.15.0", "", "3.15.0", None)
        r = _run_pin(pm, tc, ex)
        assert r.returncode != 0 and "typedpython.gate" in r.stderr, (r.returncode, r.stderr)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        pm, tc, ex = _pin_fixture(tmp, "3.15.0", "", "3.15.0", gate + "3.15.0")
        r = _run_pin(pm, tc, ex)
        assert r.returncode == 0, r.stderr


def test_the_examples_pin_check_refuses_a_toolchain_version_the_checkout_does_not_publish():
    """The same failure one plugin over (2026-12-12): toolchain develop (f873a2b, its #159)
    publishes 1.0.0, and both examples pinned 1.0.0-alpha, which the step no longer puts in
    mavenLocal. `examples_pin.py` compares each example's `toolchain` pin with the toolchain
    checkout's `toolchainVersion` and refuses by name.

    Able to fail: skip the toolchain pin, or read another property, and a case below is red.
    What it cannot see: whether the plugin at that version builds the app; the step is that check.
    """
    gate = "org.thisisthepy:python-multiplatform-ksp:3.15.0"
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        pm, tc, ex = _pin_fixture(tmp, "3.15.0", "", "3.15.0", gate, "1.0.0", "1.0.0-alpha")
        r = _run_pin(pm, tc, ex)
        assert r.returncode != 0, r.stdout
        assert "toolchain" in r.stderr and "1.0.0-alpha" in r.stderr and "'1.0.0'" in r.stderr, r.stderr
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        pm, tc, ex = _pin_fixture(tmp, "3.15.0", "", "3.15.0", gate, "1.1.0", "1.1.0")
        r = _run_pin(pm, tc, ex)
        assert r.returncode == 0, r.stderr
        assert "toolchain 1.1.0" in r.stdout, r.stdout


def test_the_ios_example_checks_the_pins_before_it_publishes_and_the_examples_agree():
    """The pin check runs right after the three checkouts and before the first Gradle publish,
    on both examples, so a version mismatch stops the step in seconds by name. Both examples pin
    the same python-multiplatform version, and each sets `typedpython.gate` to that version's
    python-multiplatform-ksp (run 48639743677).

    Able to fail: drop the call, move it after a publish, check one example only, or let the two
    pins or a gate drift apart, and one assertion is red. What it cannot see: which version
    python-multiplatform develop publishes today; the step's check is that.
    """
    import re
    script = EXAMPLES_IOS.read_text()
    lines = script.splitlines()
    call = [i for i, line in enumerate(lines) if "examples_pin.py" in line and not line.lstrip().startswith("#")]
    assert len(call) == 1, call
    assert '"$ci/python-multiplatform" "$ci/toolchain"' in lines[call[0]], lines[call[0]]
    for ex in ("examples/android", "examples/ios"):
        assert ex in lines[call[0]], (ex, lines[call[0]])
    clone = max(i for i, line in enumerate(lines) if "git clone" in line)
    gradle = min(i for i, line in enumerate(lines) if "./gradlew" in line)
    assert clone < call[0] < gradle, (clone, call[0], gradle)
    pins = set()
    for ex in EXAMPLES:
        toml = (ex / "gradle" / "libs.versions.toml").read_text()
        pin = re.search(r'^python-multiplatform = "([^"]+)"$', toml, re.M).group(1)
        pins.add((pin, re.search(r'^toolchain = "([^"]+)"$', toml, re.M).group(1)))
        props = (ex / "gradle.properties").read_text()
        gate = re.findall(r"^typedpython\.gate=(.*)$", props, re.M)
        assert gate == [f"org.thisisthepy:python-multiplatform-ksp:{pin}"], (ex.name, gate, pin)
    assert len(pins) == 1, pins


def test_the_ios_example_skips_the_global_deps_dlopen_before_importing_torch():
    """In the app, python-multiplatform's install-python.sh moves every `.so` into
    `Frameworks/` and leaves a `.fwork` placeholder, so upstream's `_load_global_deps()`
    finds no `torch/lib/libtorch_global_deps.so` and `import torch` dies (run
    46233427486, #437). Upstream's `TORCH_USE_RTLD_GLOBAL` skips that dlopen; the iOS
    common task must set it on iOS, before `import torch`, and nowhere else."""
    import importlib.abc
    import importlib.util

    path = (pathlib.Path(__file__).resolve().parents[2] / "examples/ios/src/commonMain/python"
            "/src/main/tn_example/common_task.py")
    seen = {}

    class _Stop(Exception):
        pass

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, target=None, spec=None):
            if name == "torch":
                seen["env"] = os.environ.get("TORCH_USE_RTLD_GLOBAL")
                raise _Stop
            return None

    for platform_name, want in (("ios", "1"), ("darwin", None)):
        spec = importlib.util.spec_from_file_location("_tn_ios_common_task", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        saved_env = os.environ.pop("TORCH_USE_RTLD_GLOBAL", None)
        saved_torch = sys.modules.pop("torch", None)
        saved_platform = sys.platform
        finder = _Finder()
        sys.meta_path.insert(0, finder)
        seen.clear()
        try:
            sys.platform = platform_name
            try:
                module.run("cpu", lambda _text: None)
            except _Stop:
                pass
        finally:
            sys.platform = saved_platform
            sys.meta_path.remove(finder)
            os.environ.pop("TORCH_USE_RTLD_GLOBAL", None)
            if saved_env is not None:
                os.environ["TORCH_USE_RTLD_GLOBAL"] = saved_env
            if saved_torch is not None:
                sys.modules["torch"] = saved_torch
        assert seen, f"{platform_name}: run() never reached import torch"
        assert seen["env"] == want, (platform_name, seen["env"])


def test_the_ios_example_stubs_the_missing_multiprocessing_modules_before_importing_torch():
    """iOS's CPython has no `_multiprocessing` or `_posixshmem` (no fork, no POSIX shm).
    Upstream's `torch/multiprocessing/__init__.py` imports
    `multiprocessing.resource_tracker`, which imports both on posix, so `import torch`
    dies with "No module named '_multiprocessing'" (run 46247364999, #437). On iOS
    only, and only when the module is really missing, the common task installs stubs
    whose functions refuse by name (AGENTS.md section 18)."""
    import importlib.abc
    import importlib.util

    path = (pathlib.Path(__file__).resolve().parents[2] / "examples/ios/src/commonMain/python"
            "/src/main/tn_example/common_task.py")
    names = ("_multiprocessing", "_posixshmem")
    seen = {}

    class _Stop(Exception):
        pass

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, target=None, spec=None):
            if name in names:
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            if name == "torch":
                seen["mods"] = {n: sys.modules.get(n) for n in names}
                raise _Stop
            return None

    for platform_name in ("ios", "darwin"):
        spec = importlib.util.spec_from_file_location("_tn_ios_common_task", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        saved = {n: sys.modules.pop(n, None) for n in names + ("torch",)}
        saved_env = os.environ.get("TORCH_USE_RTLD_GLOBAL")
        saved_platform = sys.platform
        finder = _Finder()
        sys.meta_path.insert(0, finder)
        seen.clear()
        try:
            sys.platform = platform_name
            try:
                module.run("cpu", lambda _text: None)
            except _Stop:
                pass
        finally:
            sys.platform = saved_platform
            sys.meta_path.remove(finder)
            for n in names + ("torch",):
                sys.modules.pop(n, None)
                if saved[n] is not None:
                    sys.modules[n] = saved[n]
            os.environ.pop("TORCH_USE_RTLD_GLOBAL", None)
            if saved_env is not None:
                os.environ["TORCH_USE_RTLD_GLOBAL"] = saved_env
        assert seen, f"{platform_name}: run() never reached import torch"
        mods = seen["mods"]
        if platform_name != "ios":
            assert mods == {n: None for n in names}, (platform_name, mods)
            continue
        assert all(mods[n] is not None for n in names), mods
        for fn in (mods["_posixshmem"].shm_unlink, mods["_multiprocessing"].sem_unlink):
            try:
                fn("x")
            except OSError as e:
                assert "iOS" in str(e), e
            else:
                raise AssertionError(f"{fn} did not refuse")


def test_the_ios_common_task_failure_carries_the_python_traceback():
    """Run 46262192482 reported only `PyImportError: This platform lacks a functioning
    sem_open implementation`: the Kotlin side prints the exception's message, so the
    caller that reached multiprocessing.synchronize was invisible (#437). The app's
    Python snippet re-raises with the formatted traceback on one line, so the
    COMMON_TASK_FAILED line names where it came from."""
    kt = (pathlib.Path(__file__).resolve().parents[2] / "examples/ios/src/iosMain/kotlin"
          "/org/thisisthepy/torchnative/example/CommonTask.ios.kt").read_text()
    snippet = kt.split('"""', 2)[1]
    lines = [line.split("|", 1)[1] for line in snippet.splitlines() if "|" in line]
    code = "\n".join(lines)
    assert "traceback.format_exc()" in code, code
    assert "common_task.run_json(" in code.split("try:", 1)[-1], code
    assert 'replace("\\n", " | ")' in code, code


def test_the_ios_example_reports_torch_distributed_unavailable_before_transformers():
    """Run 46278374671: transformers 5.24.1's modeling_utils imports
    torch.distributed.checkpoint when `torch.distributed.is_available()`, and that chain
    reaches torch.distributed.elastic.multiprocessing's `from multiprocessing import
    synchronize`, an ImportError on iOS (no sem_open) (#437). On iOS, before transformers
    is imported, the common task makes `torch.distributed.is_available()` answer False,
    which is true there; elsewhere it is left alone."""
    import importlib.abc
    import importlib.util
    import types

    path = (pathlib.Path(__file__).resolve().parents[2] / "examples/ios/src/commonMain/python"
            "/src/main/tn_example/common_task.py")
    seen = {}

    class _Stop(Exception):
        pass

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, target=None, spec=None):
            if name == "transformers":
                seen["available"] = sys.modules["torch.distributed"].is_available()
                raise _Stop
            return None

    for platform_name, want in (("ios", False), ("darwin", True)):
        spec = importlib.util.spec_from_file_location("_tn_ios_common_task", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fake = types.ModuleType("torch")
        fake._C = types.SimpleNamespace(_aten_implemented=lambda: [])
        dist = types.ModuleType("torch.distributed")
        dist.is_available = lambda: True
        fake.distributed = dist
        names = ("torch", "torch.distributed", "transformers")
        saved = {n: sys.modules.pop(n, None) for n in names}
        saved_env = os.environ.get("TORCH_USE_RTLD_GLOBAL")
        sys.modules["torch"], sys.modules["torch.distributed"] = fake, dist
        saved_platform = sys.platform
        finder = _Finder()
        sys.meta_path.insert(0, finder)
        seen.clear()
        try:
            sys.platform = platform_name
            try:
                module.run("cpu", lambda _text: None)
            except _Stop:
                pass
        finally:
            sys.platform = saved_platform
            sys.meta_path.remove(finder)
            for n in names:
                sys.modules.pop(n, None)
                if saved[n] is not None:
                    sys.modules[n] = saved[n]
            os.environ.pop("TORCH_USE_RTLD_GLOBAL", None)
            if saved_env is not None:
                os.environ["TORCH_USE_RTLD_GLOBAL"] = saved_env
        assert seen, f"{platform_name}: run() never reached import transformers"
        assert seen["available"] is want, (platform_name, seen["available"])


def test_the_windows_job_runs_the_windows_example_on_the_shim_after_the_gate():
    """Issue #437: `examples/windows/run.py` runs on the windows runner (leader,
    2026-11-27: "examples/windows (CI's windows runner; same shape as linux)").

    The same contract as the Linux step: after the gate and the golden step,
    even when the gate is red, on the shim the job installed (PYTHONPATH first,
    ahead of the upstream oracle), with the script's exit code as the step's.
    Windows has no `TORCH_USE_RTLD_GLOBAL` to set; the job's own shim check
    imports the same way.

    Able to fail: drop the step, move it before the gate, drop the shim's
    PYTHONPATH, or swallow the exit code, and one assertion is red. What it
    cannot see: whether the run agrees; that is the step's own verdict.
    """
    doc = _yaml()
    steps = doc["jobs"]["windows"]["steps"]
    runs = [str(s.get("run", "")) for s in steps]
    example = [i for i, r in enumerate(runs) if "examples/windows/run.py" in r]
    assert len(example) == 1, example
    i = example[0]
    gate = [k for k, r in enumerate(runs) if "tests/run.sh" in r][0]
    golden = [k for k, r in enumerate(runs) if "tests/golden/compare.py" in r][0]
    assert i > gate and i > golden, (i, gate, golden)
    step = steps[i]
    assert "always()" in str(step.get("if", "")), step.get("if")
    assert not step.get("continue-on-error"), step
    body = step["run"]
    assert "PYTHONPATH=torchnative/python" in body, body
    assert "|| true" not in body, body
    assert "rc=$?" in body and "exit $rc" in body, body
    assert "HF_HUB_OFFLINE" not in body, body
    uploads = [st for st in steps if str(st.get("uses", "")).startswith("actions/upload-artifact")]
    assert any("examples-windows.log" in str(u.get("with", {}).get("path", "")) for u in uploads), uploads


LIBPYTHON_LINK = HERE.parent / "_support" / "libpython_link.py"


def _libpython_link():
    if not LIBPYTHON_LINK.is_file():
        raise AssertionError(f"{LIBPYTHON_LINK} does not exist")
    return _load(LIBPYTHON_LINK, "_libpython_link_under_test")


def test_the_linux_crate_tests_link_the_interpreters_libpython():
    """#442: the crate unit tests on Linux link the gate interpreter's libpython.

    `torch_c` depends on pyo3 with `extension-module`, which leaves libpython
    out of every link (pyo3 FAQ, issue #340). The unit-test binary is an
    executable, so its CPython references must resolve when it is linked.
    GNU ld refuses them, as on the aarch64 runner (run 45924641519: 1100
    `undefined reference` lines, `_Py_DecRef` first). The x86_64 runner
    linked only because rustc links that target with rust-lld by default since
    1.90. macOS has the same root cause, solved at load time (#302).

    Able to fail: return no flags for a shared interpreter, drop the rpath or
    the library, accept a static interpreter or a path with whitespace, or
    leave the Linux branch out of run.sh, and one assertion is red.
    """
    m = _libpython_link()
    shared = {"Py_ENABLE_SHARED": 1, "LIBDIR": "/opt/py/lib", "LDLIBRARY": "libpython3.13.so"}
    assert m.rustflags(shared) == (
        "-C link-arg=-L/opt/py/lib -C link-arg=-lpython3.13 -C link-arg=-Wl,-rpath,/opt/py/lib")
    ft = dict(shared, LDLIBRARY="libpython3.15t.so")
    assert "-C link-arg=-lpython3.15t" in m.rustflags(ft), m.rustflags(ft)
    for bad, needle in (
        (dict(shared, Py_ENABLE_SHARED=0), "static"),
        (dict(shared, LIBDIR="/opt/my py/lib"), "whitespace"),
        (dict(shared, LDLIBRARY="libpython3.13.a"), "LDLIBRARY"),
        (dict(shared, LIBDIR=None), "LIBDIR"),
    ):
        try:
            got = m.rustflags(bad)
        except m.Refused as err:
            assert needle in str(err), (needle, str(err))
        else:
            raise AssertionError(f"accepted {bad}: {got}")
    text = RUN_SH.read_text()
    assert "_support/libpython_link.py" in text, "run.sh does not call the helper"
    assert "_RUSTFLAGS" in text and '"$(uname -s)" = "Linux"' in text, "run.sh has no Linux branch"


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def _log(sections, tail=""):
    out = []
    for name, body in sections.items():
        out.append(f"--- {name} ---")
        out.extend(body)
    return "\n".join(out) + "\n" + tail


def test_the_report_never_renders_a_skipped_suite_as_passed():
    gs = _gs()
    disk = ["test_a.py", "test_b.py", "test_c.py", "test_d.py"]
    text = _log({
        "test_a.py": ["ok   t1", "ok   t2"],
        "test_b.py": ["SKIP test_b: t1 -- no mps device"],
        "test_c.py": ["SKIP test_c: (whole suite) -- not run on CI runner 'linux': needs ANE"],
        "test_d.py": ["ok   t1", "FAIL t2: AssertionError: x"],
    }, "SUITE LEDGER: suites=4/4 ok=3 FAIL=1 SKIP=2\nEXIT=1\n")
    rows = gs.classify_log(text, disk)
    assert rows["test_a.py"]["verdict"] == "PASS", rows
    assert rows["test_b.py"]["verdict"] == "UNVERIFIED", rows
    assert rows["test_c.py"]["verdict"] == "NOT RUN", rows
    assert rows["test_d.py"]["verdict"] == "FAIL", rows


def test_the_report_names_a_suite_missing_from_a_log():
    gs = _gs()
    rows = gs.classify_log(_log({"test_a.py": ["ok   t1"]}), ["test_a.py", "test_b.py"])
    assert rows["test_b.py"]["verdict"] == "MISSING", rows


def test_the_report_refuses_a_missing_log_and_lists_local_only_suites():
    gs = _gs()
    md, ok = gs.render_report({"linux": None, "macos": None}, _on_disk())
    assert not ok, "a report with no gate logs at all came out ok"
    assert "no log" in md.lower(), md
    # In the local-only section itself, with its reason -- every suite also
    # appears in the per-suite table, so `name in md` could not fail.
    section = md.split("### Local-only", 1)[1].split("\n### ", 1)[0]
    assert gs.local_only(), "no local-only suite: this test would check nothing"
    for name in gs.local_only():
        line = [ln for ln in section.splitlines() if f"`{name}`" in ln]
        assert line, f"local-only suite {name} is not listed in the local-only section"
        assert gs.WHY_NOT[name][:40] in line[0], line[0]


def test_the_report_counts_add_up_to_the_full_gate():
    gs = _gs()
    disk = _on_disk()
    sections = {}
    for name in disk:
        sections[name] = ["ok   t"]
    md, ok = gs.render_report({"linux": _log(sections, "EXIT=0\n"),
                               "macos": _log(sections, "EXIT=0\n")}, disk)
    line = [ln for ln in md.splitlines() if "full gate" in ln.lower()]
    assert line, md
    assert str(len(disk)) in line[0], line


# ---------------------------------------------------------------------------
# DOCWATCH's `smoke_ok` on a runner that skipped tests
# ---------------------------------------------------------------------------

def test_golden_failed_is_a_verdict_on_every_runner():
    """Since #300 `count golden_cases_failed eq 0` is evaluated on the Windows
    runner too: the SKIP that named #300 there (`golden_failed_verdict`) is
    gone and the count source reads the harness's `failed` directly.
    Nullification: put a runner test back in front of the count and this goes
    red."""
    cd = _load(CHECK_DOCS, "_check_docs_under_test")
    assert not hasattr(cd, "golden_failed_verdict"), "the Windows SKIP is back"

    class _LF:
        env = {"TORCHNATIVE_GATE_RUNNER": "windows"}

        def golden(self):
            return {"golden_cases_failed": 86}

    assert cd.COUNT_SOURCES["golden_cases_failed"](_LF()) == 86


def test_smoke_ok_is_unmeasured_on_a_ci_runner_that_skipped_tests_and_counted_locally():
    """`count smoke_ok ge 480` was measured on a Mac where every test_shim
    test ran. On a CI runner the Metal/CoreML/Vulkan tests skip by name, so
    the count is a different quantity there: SKIP with the reason, not FAIL
    and not PASS. Locally (no runner) nothing changes -- a test that started
    skipping on the Mac still lowers the count and still fails the marker."""
    cd = _load(CHECK_DOCS, "_check_docs_under_test")
    stdout = "ok   a\nok   b\nSKIP test_shim: c -- no mps device\n"
    assert cd.smoke_verdict(stdout, 0, runner=None) == 2
    try:
        cd.smoke_verdict(stdout, 0, runner="linux")
    except cd.LiveFactsSkip as e:
        assert "linux" in str(e) and "1" in str(e), e
    else:
        raise AssertionError("smoke_ok on a CI runner with skips was evaluated")
    assert cd.smoke_verdict("ok   a\nok   b\n", 0, runner="linux") == 2
    try:
        cd.smoke_verdict("", 1, runner=None)
    except cd.LiveFactsError:
        pass
    else:
        raise AssertionError("a test_shim run with no ok lines was counted")


# ---------------------------------------------------------------------------
# The workflow
# ---------------------------------------------------------------------------

def _yaml():
    try:
        import yaml
    except ImportError:
        raise _skip.Skip("pyyaml is not installed in this interpreter")
    doc = yaml.safe_load(WORKFLOW.read_text())
    # PyYAML reads the bare key `on` as the boolean True.
    if True in doc and "on" not in doc:
        doc["on"] = doc.pop(True)
    return doc


def test_the_workflow_runs_only_when_dispatched_one_run_at_a_time():
    doc = _yaml()
    on = doc["on"]
    # Owner, 2026-11-14: "개발 테스트 ci는 명시적으로 실행하기", and never several runs at once (#316).
    assert set(on) == {"workflow_dispatch"}, on
    conc = doc["concurrency"]
    assert conc["group"] == "dev-ci", conc
    assert conc["cancel-in-progress"] is False, conc


def test_every_runner_in_the_manifest_has_a_gate_job_that_names_it():
    gs = _gs()
    doc = _yaml()
    named = {}
    for job_id, job in doc["jobs"].items():
        env = job.get("env", {}) or {}
        if "TORCHNATIVE_GATE_RUNNER" in env:
            named[env["TORCHNATIVE_GATE_RUNNER"]] = job_id
    assert set(named) == set(gs.RUNNERS), (named, sorted(gs.RUNNERS))
    for runner, job_id in named.items():
        job = doc["jobs"][job_id]
        assert not job.get("continue-on-error"), job_id
        steps = job["steps"]
        gate = [s for s in steps if "tests/run.sh" in str(s.get("run", ""))]
        assert len(gate) == 1, (job_id, gate)
        assert not gate[0].get("continue-on-error"), job_id
        assert "|| true" not in gate[0]["run"], job_id


def test_the_macos_gate_is_one_job_per_shard_and_the_report_reads_every_shard():
    """Leader decision 2026-11-15: the macOS gate is `len(SHARDS)` jobs of one
    run, and only they. The matrix must cover exactly `gate_suites.SHARDS` (a
    shard left out would silently drop its suites from CI), must not stop the
    other shards when one fails, each shard must upload its own log, and the
    report must be handed every one of those logs.

    Able to fail: drop 3 from the matrix, set fail-fast true, name a log
    artifact wrongly, or leave a shard's log out of the report's `--log macos=`
    and a different assertion is red. Linux and Windows stay single jobs.
    """
    gs = _gs()
    doc = _yaml()
    n = len(gs.SHARDS)
    sharded = {j: job for j, job in doc["jobs"].items()
               if "TORCHNATIVE_GATE_SHARD" in (job.get("env", {}) or {})}
    assert list(sharded) == ["macos"], list(sharded)
    job = sharded["macos"]
    assert job["env"]["TORCHNATIVE_GATE_RUNNER"] == "macos", job["env"]
    assert job["env"]["TORCHNATIVE_GATE_SHARD"] == "${{ matrix.shard }}/%d" % n, job["env"]
    assert job["strategy"]["fail-fast"] is False, job["strategy"]
    assert sorted(job["strategy"]["matrix"]["shard"]) == sorted(gs.SHARDS), job["strategy"]
    assert "shard ${{ matrix.shard }}/%d" % n in job["name"], job["name"]
    for other in ("linux", "windows"):
        assert "strategy" not in doc["jobs"][other], other
    uploads = [st for st in job["steps"]
               if str(st.get("uses", "")).startswith("actions/upload-artifact")]
    assert [u["with"]["name"] for u in uploads] == ["gate-log-macos-shard-${{ matrix.shard }}"], uploads
    gate = [st for st in job["steps"] if "tests/run.sh" in str(st.get("run", ""))][0]["run"]
    # Only the first shard runs the crate unit tests, only the last the golden
    # self-test and DOCWATCH.
    assert '[ "${{ matrix.shard }}" = 1 ] || export TORCHNATIVE_GATE_NO_CRATE_TESTS=1' in gate, gate
    assert '[ "${{ matrix.shard }}" = %d ] || export TORCHNATIVE_GATE_SUITES_ONLY=1' % n in gate, gate
    report = [st for st in doc["jobs"]["report"]["steps"]
              if "gate_suites.py report" in str(st.get("run", ""))][0]["run"]
    for k in gs.SHARDS:
        assert "_logs/gate-log-macos-shard-%d/gate.log" % k in report, (k, report)
    run_sh = RUN_SH.read_text()
    for needle in ('--shard "$TORCHNATIVE_GATE_SHARD"', "TORCHNATIVE_GATE_SUITES_ONLY",
                   "TORCHNATIVE_GATE_NO_CRATE_TESTS"):
        assert needle in run_sh, f"run.sh no longer reads {needle}"


def test_the_report_job_runs_even_when_a_gate_is_red():
    doc = _yaml()
    report = doc["jobs"]["report"]
    assert "always()" in str(report.get("if", "")), report.get("if")
    text = WORKFLOW.read_text()
    assert ".github/scripts/gate_suites.py report" in text


def test_the_linux_job_runs_the_linux_example_on_the_shim_after_the_gate():
    """Issue #437: `examples/linux/run.py` runs on the linux runner (leader,
    2026-11-26: "The aarch64 Linux example runs on CI's linux runner"; the
    runner is aarch64 when dispatched with `linux_runner: ubuntu-24.04-arm`).

    The step runs after the gate and the golden step, so it never changes
    what they measured, and even when the gate is red. It runs on the shim
    the job installed (PYTHONPATH first, ahead of the upstream oracle in
    site-packages; run.py itself refuses a torch without
    `_aten_implemented`), and the script's exit code, non-zero for a device
    that failed or ids that disagree with upstream, is the step's own.

    Able to fail: drop the step, move it before the gate, drop the shim's
    PYTHONPATH, swallow the exit code (`|| true`, `continue-on-error`, or a
    step that does not `exit $rc`), and one assertion is red. What it cannot
    see: whether the run agrees; that is the step's own verdict.
    """
    doc = _yaml()
    steps = doc["jobs"]["linux"]["steps"]
    runs = [str(s.get("run", "")) for s in steps]
    example = [i for i, r in enumerate(runs) if "examples/linux/run.py" in r]
    assert len(example) == 1, example
    i = example[0]
    gate = [k for k, r in enumerate(runs) if "tests/run.sh" in r][0]
    golden = [k for k, r in enumerate(runs) if "tests/golden/compare.py" in r][0]
    assert i > gate and i > golden, (i, gate, golden)
    step = steps[i]
    assert "always()" in str(step.get("if", "")), step.get("if")
    assert not step.get("continue-on-error"), step
    body = step["run"]
    assert "PYTHONPATH=torchnative/python" in body or 'PYTHONPATH="$GITHUB_WORKSPACE/torchnative/python"' in body, body
    assert "TORCH_USE_RTLD_GLOBAL=1" in body, body
    assert "|| true" not in body, body
    assert "rc=$?" in body and "exit $rc" in body, body
    assert "HF_HUB_OFFLINE" not in body, body


def test_the_linux_job_runs_the_transformers_suites_with_the_newest_release():
    """Issue #639: a transformers release broke kept graphs and drafting, and the gate, which pins one version,
    could not notice. The step runs after the gate, on the shim, in a venv of its own, and its exit code counts.
    What this cannot see: whether a suite that also hangs on transformers' insides is missing from the list."""
    steps = _yaml()["jobs"]["linux"]["steps"]
    runs = [str(s.get("run", "")) for s in steps]
    found = [i for i, r in enumerate(runs) if "newest-venv" in r]
    assert len(found) == 1, found
    step, body = steps[found[0]], runs[found[0]]
    assert found[0] > [k for k, r in enumerate(runs) if "tests/run.sh" in r][0]
    assert "always()" in str(step.get("if", "")) and not step.get("continue-on-error"), step
    assert "install --quiet --upgrade transformers" in body and "transformers==" not in body, body
    assert "torchnative/python:" in body and "|| true" not in body and "rc=$?" in body and "exit $rc" in body, body
    suites = re.findall(r"tests/\S+?/test_\w+\.py", body)
    assert "tests/export/test_kept_graphs.py" in suites and "tests/export/test_compile_drafting.py" in suites, suites
    assert all((REPO / name).is_file() for name in suites), suites


# ---------------------------------------------------------------------------
# The Android cross-build job (issue #350, step R3)
# ---------------------------------------------------------------------------

ANDROID_CHECK = REPO / ".github" / "scripts" / "android_so_check.py"


def test_the_android_build_job_cross_builds_with_and_without_executorch_and_checks_the_artefact():
    doc = _yaml()
    job = doc["jobs"].get("android-build")
    assert job is not None, sorted(doc["jobs"])
    assert not job.get("continue-on-error"), job
    steps = job["steps"]
    assert not any(s.get("continue-on-error") for s in steps), steps
    runs = "\n".join(str(s.get("run", "")) for s in steps)
    uses = [str(s.get("uses", "")) for s in steps]
    # Built the way publish-pypi.yml builds the wheel's Android `_C`.
    assert "rustup target add aarch64-linux-android" in runs
    assert "cargo install cargo-ndk --locked" in runs
    assert "PYO3_CROSS_LIB_DIR=" in runs and "aarch64-linux-android/prefix/lib" in runs
    lines = [l.strip() for l in runs.splitlines()]
    base = "cargo ndk -t arm64-v8a --platform 21 build --release"
    assert base in lines, "no feature-off build (the size comparison needs it)"
    assert base + " --features executorch" in lines, "no executorch build"
    # The checks run, on the executorch artefact, and nothing swallows them.
    # Both artefacts: the wheel's own link line (feature off) is 16 KB aligned
    # too since issue #352, so it is checked the same way.
    # Since issue #21 a third: the build with the Qualcomm back end, whose SDK
    # headers are fetched in the step and whose artefact is checked the same way.
    check = [s for s in steps if "android_so_check.py" in str(s.get("run", ""))]
    assert len(check) == 3, check
    assert any("lib_C.executorch.so" in c["run"] for c in check), check
    assert any("lib_C.off.so" in c["run"] for c in check), check
    (qnn,) = [c for c in check if "lib_C.qnn.so" in c["run"]]
    assert "fetch_upstream.py --only qnn" in qnn["run"] and "--features executorch-qnn" in qnn["run"], qnn["run"]
    assert "TORCHNATIVE_QNN_HEADERS" in qnn["run"], qnn["run"]
    for c in check:
        assert "|| true" not in c["run"] and "set +e" not in c["run"], c["run"]
    assert "llvm-strip" in runs and "stat -c %s" in runs, "the sizes are not printed"
    # Cheap: no suite, no new cache, no vendored tree.
    assert "tests/run.sh" not in runs and "suite_ledger" not in runs
    assert not any(u.startswith("actions/cache") for u in uses), uses
    assert "android-build" not in (doc["jobs"]["report"].get("needs") or []), "the report does not read it"


def _android_check():
    return _load(ANDROID_CHECK, "_android_so_check_under_test")


_DYN_OK = """
Dynamic section at offset 0x1 contains 3 entries:
  Tag                Type     Name/Value
  0x0000000000000001 (NEEDED) Shared library: [libpython3.13.so]
  0x0000000000000001 (NEEDED) Shared library: [libdl.so]
  0x0000000000000001 (NEEDED) Shared library: [liblog.so]
"""
_SEG_OK = """
Program Headers:
  Type           Offset   VirtAddr           PhysAddr           FileSiz  MemSiz   Flg Align
  PHDR           0x000040 0x0000000000000040 0x0000000000000040 0x000230 0x000230 R   0x8
  LOAD           0x000000 0x0000000000000000 0x0000000000000000 0x1a2b3c 0x1a2b3c R   0x4000
  LOAD           0x1a4000 0x00000000001a4000 0x00000000001a4000 0x200000 0x200000 R E 0x4000
  GNU_STACK      0x000000 0x0000000000000000 0x0000000000000000 0x000000 0x000000 RW  0x0
"""
_SYM_OK = "00000000001a5000 T PyInit__C\n"


def test_the_android_check_passes_a_clean_artefact_and_names_each_defect():
    m = _android_check()
    assert m.problems(_DYN_OK, _SEG_OK, _SYM_OK) == []
    cases = {
        "libc++_shared.so": (_DYN_OK + "  0x1 (NEEDED) Shared library: [libc++_shared.so]\n", _SEG_OK, _SYM_OK),
        "below 0x4000": (_DYN_OK, _SEG_OK.replace("R E 0x4000", "R E 0x1000"), _SYM_OK),
        "xnn_f32_gemm": (_DYN_OK, _SEG_OK, _SYM_OK + "0000000000001234 T xnn_f32_gemm\n"),
        "pthreadpool_create": (_DYN_OK, _SEG_OK, _SYM_OK + "0000000000001234 T pthreadpool_create\n"),
        "cpuinfo_initialize": (_DYN_OK, _SEG_OK, _SYM_OK + "0000000000001234 T cpuinfo_initialize\n"),
        "_ZN10executorch3runtime4initEv": (
            _DYN_OK, _SEG_OK, _SYM_OK + "0000000000001234 W _ZN10executorch3runtime4initEv@@V1\n"),
        # The positive controls: an empty read cannot pass.
        "no NEEDED": ("", _SEG_OK, _SYM_OK),
        "no LOAD": (_DYN_OK, "", _SYM_OK),
        "PyInit__C is not exported": (_DYN_OK, _SEG_OK, ""),
    }
    for needle, args in cases.items():
        found = m.problems(*args)
        assert len(found) == 1 and needle in found[0], (needle, found)


def test_a_dispatch_runs_the_decode_bench_on_x86_for_both_dtypes():
    """Issue #475 (leader decision 2026-12-04: "(a) test.yml에 bench job 추가로
    진행"): `bfloat16` decode is accepted when it is not slower than `float32` on
    the x86 GitHub runner, so a dispatch runs `tests/bench/bench_skinny_mm.py`
    there for both dtypes, on the shim it installed (asserted, AGENTS.md
    §15.2), with upstream torch as the third side, and keeps the logs. It is a
    measurement, never a gate: the report job does not wait on it, and a slow
    number cannot turn the run red; a bench that crashes does."""
    doc = _yaml()
    job = doc["jobs"].get("bench-decode")
    assert job is not None, sorted(doc["jobs"])
    assert job.get("needs") == "vendor", job.get("needs")
    assert str(job["runs-on"]) == "ubuntu-24.04", job["runs-on"]
    assert "inputs.bench_decode" in str(job.get("if", "")), job.get("if")
    inp = doc["on"]["workflow_dispatch"]["inputs"]["bench_decode"]
    assert inp["type"] == "boolean" and inp["default"] is True, inp
    runs = "\n".join(str(st.get("run", "")) for st in job["steps"])
    assert "install_shim.sh" in runs, runs
    assert "_aten_implemented" in runs, "the job must assert the shim, not upstream"
    assert "bench_skinny_mm.py" in runs and "--dtype" in runs, runs
    for dtype in ("bfloat16", "float32"):
        assert dtype in runs, dtype
    assert "|| true" not in runs
    assert any("upload-artifact" in str(st.get("uses", "")) for st in job["steps"])
    assert "bench-decode" not in str(doc["jobs"]["report"].get("needs")), doc["jobs"]["report"]["needs"]


def _main():
    items = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failures = _skip.run_tests(items, suite="test_cigate")
    return 1 if failures else 0


def test_every_host_gets_a_flatc_it_can_run():
    """CI run 51269411854: flatbuffers' only Linux release of v24.3.25 is x86-64, and an arm64
    runner stopped in "Exec format error". arm64 Linux takes the one in ExecuTorch's wheel."""
    sys.path.insert(0, str(REPO / "scripts" / "vendor"))
    import fetch_upstream as FU
    arm = FU.flatc_source("Linux", "aarch64")
    assert "aarch64.whl" in arm[0] and arm[2].endswith("/flatc") and len(arm[1]) == 64, arm
    pin = (REPO / ".github/scripts/gate-requirements-executorch.txt").read_text(encoding="utf-8")
    version = arm[0].rsplit("/", 1)[1].split("-")[1]
    assert f"executorch=={version}\n" in pin, (version, "the gate installs another executorch")
    x86 = FU.flatc_source("Linux", "x86_64")
    assert x86[0].endswith("/v24.3.25/Linux.flatc.binary.clang++-15.zip") and x86[2] == "flatc", x86
    assert FU.flatc_source("Darwin", "arm64")[0].endswith("/Mac.flatc.binary.zip")
    print("ok   cigate: arm64 Linux takes ExecuTorch's flatc, pinned; the other hosts take flatbuffers' own")


def test_the_arm64_quant_input_runs_that_job_and_no_other():
    """Issue #541: a quick look at `smmla` must not start the gate, and the gate must not depend on it."""
    try:
        import yaml
    except ImportError:
        _skip.skip("pyyaml is not installed in this interpreter")
        return
    jobs = yaml.safe_load((REPO / ".github/workflows/test.yml").read_text(encoding="utf-8"))["jobs"]
    quick = jobs.pop("arm64-quant")
    phone = jobs.pop("android-c")
    assert "inputs.arm64_quant_only" not in phone["if"] and "arm64-quant" not in str(phone.get("needs")), phone
    assert quick["if"] == "${{ inputs.arm64_quant_only && !inputs.android_c_only }}" and quick["runs-on"] == "ubuntu-24.04-arm", quick
    for name, job in jobs.items():
        needs = job.get("needs") or []
        needs = [needs] if isinstance(needs, str) else needs
        assert "arm64-quant" not in needs, name
        off = "!inputs.arm64_quant_only" in str(job.get("if"))
        assert off or ("vendor" in needs and "always()" not in str(job.get("if"))), name
    assert "quant_rows.sh" in quick["steps"][-1]["run"], quick["steps"][-1]
    print("ok   cigate: arm64_quant_only runs arm64-quant alone")


def test_the_android_c_input_builds_for_the_phone_and_runs_no_other_job():
    """Issue #505: a phone measurement's build must not start the gate, nor pass for it."""
    try:
        import yaml
    except ImportError:
        _skip.skip("pyyaml is not installed in this interpreter")
        return
    jobs = yaml.safe_load((REPO / ".github/workflows/test.yml").read_text(encoding="utf-8"))["jobs"]
    phone = jobs.pop("android-c")
    assert phone["if"] == "${{ inputs.android_c_only }}" and not phone.get("needs"), phone
    for name, job in jobs.items():
        needs = job.get("needs") or []
        needs = [needs] if isinstance(needs, str) else needs
        assert "android-c" not in needs, name
        off = "!inputs.android_c_only" in str(job.get("if"))
        assert off or ("vendor" in needs and "always()" not in str(job.get("if"))), name
    abis = {row["abi"]: row for row in phone["strategy"]["matrix"]["include"]}
    assert set(abis) == {"abi3", "cp315t"} and "--no-default-features" in abis["cp315t"]["flags"], abis
    # The free-threaded prefix is the file the release pins.
    publish = (REPO / ".github/workflows/publish-pypi.yml").read_text(encoding="utf-8")
    pinned = re.search(r'echo "([0-9a-f]{64})  _dl/android.tar.gz"', publish).group(1)
    assert pinned in str(phone["steps"]), "another Python than the release's"
    print("ok   cigate: android_c_only runs android-c alone")


if __name__ == "__main__":
    raise SystemExit(_main())
