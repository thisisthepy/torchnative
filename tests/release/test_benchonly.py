"""The competitor packages are bench-only: nothing outside tests/bench/ imports them (D11, #283).

onnxruntime, ai_edge_litert, ai_edge_torch, litert_torch and tflite_runtime are installed only
into .caches/bench-venv from tests/bench/requirements-competitors.txt. The gate, the wheel and
torchnative/ must never import them, or a user install would need them. Two checks:

  * no tracked .py file outside tests/bench/ has an `import X` / `from X import ...` of those
    top-level names (this file is exempt: it names them as data, not as imports);
  * every requirement line in requirements-competitors.txt is an exact `==` pin.

Nullification (AGENTS.md §17.5): add `import onnxruntime` to any tracked file under
torchnative/python/torchnative/, or change `torch==2.13.0` in the requirements file to
`torch>=2.13.0`; the matching test goes red and names the file or the line. The tests
`test_the_import_scan_can_fail` and `test_the_pin_check_can_fail` run the same checks on
synthetic input and require them to report.
"""

import os
import pathlib
import re
import subprocess
import sys

REPO = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
BENCH_ONLY = ("onnxruntime", "ai_edge_litert", "ai_edge_torch", "litert_torch", "tflite_runtime",
              "llama_cpp", "onnxruntime_genai", "litert_lm")
REQ = "tests/bench/requirements-competitors.txt"
_IMPORT = re.compile(r"^\s*(?:import|from)\s+(" + "|".join(BENCH_ONLY) + r")\b", re.M)


def _tracked_py():
    done = subprocess.run(["git", "ls-files", "-z", "*.py"], cwd=REPO, capture_output=True)
    assert done.returncode == 0, done.stderr.decode()
    return [n.decode() for n in done.stdout.split(b"\0") if n]


def _offenders(read, names):
    out = []
    for n in names:
        if n.startswith("tests/bench/") or n == "tests/release/test_benchonly.py":
            continue
        m = _IMPORT.search(read(n))
        if m:
            out.append((n, m.group(1)))
    return sorted(out)


def _unpinned(lines):
    bad = []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if not re.fullmatch(r"[A-Za-z0-9._\-\[\]]+==[A-Za-z0-9._!+*\-]+", s):
            bad.append(s)
    return bad


def _read(name):
    return (REPO / name).read_text(encoding="utf-8", errors="replace")


def test_nothing_outside_tests_bench_imports_the_bench_only_packages():
    names = _tracked_py()
    assert any(n.startswith("tests/") for n in names), "git ls-files returned no tests: the scan is empty"
    bad = _offenders(_read, names)
    assert not bad, f"bench-only packages imported outside tests/bench/ (D11, #283): {bad}"


def test_the_import_scan_can_fail():
    files = {"torchnative/x.py": "import os\nimport onnxruntime as ort\n",
             "tests/bench/ok.py": "import onnxruntime\n",
             "a/y.py": "from ai_edge_litert import interpreter\n",
             "a/z.py": "x = 'import onnxruntime'\n"}
    assert _offenders(files.__getitem__, sorted(files)) == [
        ("a/y.py", "ai_edge_litert"), ("torchnative/x.py", "onnxruntime")]


def test_requirements_competitors_pins_every_line_with_exact_equals():
    text = _read(REQ)
    lines = [l for l in text.splitlines() if l.strip() and not l.strip().startswith("#")]
    assert lines, f"{REQ} has no requirement lines"
    bad = _unpinned(text.splitlines())
    assert not bad, f"{REQ}: lines not pinned with ==: {bad}"
    names = {l.split("==")[0].lower() for l in lines}
    for need in ("torch", "transformers", "onnxruntime", "ai-edge-litert", "llama-cpp-python",
                 "onnxruntime-genai", "litert-lm-api"):
        assert need in names, f"{REQ} does not pin {need}"


def test_the_pin_check_can_fail():
    assert _unpinned(["torch==2.13.0", "# c", "", "onnx>=1.0", "numpy", "x~=1.2"]) == [
        "onnx>=1.0", "numpy", "x~=1.2"]


def _harness():
    import importlib
    bench = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench")
    if bench not in sys.path:
        sys.path.insert(0, bench)
    return importlib.import_module("bench_competitors")


def test_a_competitor_result_measured_beside_other_processes_is_not_alone():
    """#283: every backend carries a bracket of the CPU other processes used
    around its run, and a result where that rose above --max-foreign-cpu is
    marked `alone: False` (rule 8). The load average is recorded but does not
    decide: a four-thread backend lifts it by itself (2026-12-13)."""
    alone = _harness()._alone
    assert alone({"foreign_cpu_before": 15.0, "foreign_cpu_after": 25.0}, 50.0) is True
    assert alone({"foreign_cpu_before": 15.0, "foreign_cpu_after": 180.0}, 50.0) is False
    assert alone({"foreign_cpu_before": 90.0, "foreign_cpu_after": 10.0}, 50.0) is False
    # The benchmark's own load does not make it "not alone".
    assert alone({"foreign_cpu_before": 15.0, "foreign_cpu_after": 25.0,
                  "load_before": [1.7, 1, 1], "load_after": [3.5, 2, 1]}, 50.0) is True
    # A result without the bracket, or with `ps` unable to say, cannot claim it.
    assert alone({}, 50.0) is False
    assert alone({"foreign_cpu_before": None, "foreign_cpu_after": 10.0}, 50.0) is False
    assert alone({"load_before": [1.2, 1, 1], "load_after": [1.9, 1, 1]}, 50.0) is False


def test_the_foreign_cpu_sampler_leaves_this_process_tree_out():
    """The sampler sums every process outside the benchmark's own tree: not
    this process, not its ancestors, not its descendants. A backend's worker
    must not make its own run "not alone". Fed a synthetic `ps` table, so the
    answer does not depend on what the machine is doing."""
    harness = _harness()
    me = os.getpid()
    table = "\n".join([
        f"{me + 1000} 1 30.0",          # the shell that started us (ancestor)
        f"{me} {me + 1000} 5.0",        # this process
        f"{me + 2000} {me} 380.0",      # a worker (descendant)
        f"{me + 3000} {me + 2000} 20.0",  # the worker's child
        f"{me + 4000} 1 77.7",          # someone else
        f"{me + 5000} {me + 4000} 2.3",  # someone else's child
        "garbage line",
    ])

    class Done:
        stdout = table

    real = harness.subprocess.run
    harness.subprocess.run = lambda *a, **k: Done()
    try:
        got = harness._foreign_cpu()
    finally:
        harness.subprocess.run = real
    assert got == 80.0, got


def test_a_kv_cached_decode_is_timed_over_the_steps_after_the_first_token():
    h = _harness()
    d = h._kv_decode([1000.0, 2000.0, 4000.0], [10.0, 20.0, 30.0], 128)
    assert d["steps"] == 128 and d["timed_steps"] == 127
    assert d["comparable_to_kv_cached_decode"] is True
    assert d["samples_decode_tok_s"] == [127.0, 63.5, 31.75]
    assert d["median_decode_tok_s"] == 63.5 and d["median_ttft_prompt5_ms"] == 20.0


def test_every_kv_cached_competitor_is_a_known_backend():
    h = _harness()
    for name in ("onnxruntime-genai-cpu", "litert-kv-cpu", "litertlm-cpu", "litertlm-gpu", "llamacpp-cpu", "llamacpp-metal"):
        assert name in h.ALL_BACKENDS, name


def _main():
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
        else:
            print(f"ok   {name}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
