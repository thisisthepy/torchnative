#!/bin/bash
# quant_rows.sh <the _C.abi3.so or lib_C.so to test>: the quantised kernels on an arm64 host, once a kernel (issue #541).
# Needs numpy and no torch. TORCHNATIVE_EXPECT_ROWS_KERNEL makes test_qgemm.py fail when another kernel ran.
set -u
shim=$1; cd "$(dirname "$0")/../.."
stage=$(mktemp -d); trap 'rm -rf "$stage"' EXIT
cp "$shim" "$stage/_C.abi3.so"
export PYTHONPATH="$stage:tests/_support:tests"
bad=0
run() { # expected kernel, then the switches that select it
  kernel=$1; shift
  for t in 1 4; do for suite in test_qgemm test_q4ref test_qprefill test_packed_integers; do
    log="$stage/$suite.log"
    env "$@" CANDLE_NUM_THREADS=$t TORCHNATIVE_EXPECT_ROWS_KERNEL="$kernel" python "tests/numerics/$suite.py" > "$log" 2>&1
    rc=$?; fail=$(grep -c '^FAIL' "$log"); skip=$(grep -c '^SKIP' "$log")
    echo "QUANT $kernel T=$t $suite rc=$rc FAIL=$fail SKIP=$skip ok=$(grep -c '^ok' "$log")"
    grep -E '^(FAIL|SKIP)' "$log"
    if [ $rc -ne 0 ] || [ "$fail" -ne 0 ]; then bad=1; tail -20 "$log"; fi
  done; done
}
grep -m1 Features /proc/cpuinfo 2>/dev/null || true
named=$(python -c 'import _C; print(getattr(_C, "_quantized_rows_kernel", lambda: "none")())')
echo "QUANT kernel this build picks here: $named"
if [ "$named" = none ]; then
  echo "QUANT this build has no four-row kernels (before issue #541): smmla is NOT checked"
  run none A=1
else
  run smmla A=1
  run sdot TORCHNATIVE_I8MM=0
  run ggml TORCHNATIVE_INTERLEAVE=0
fi
exit $bad
