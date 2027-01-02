"""A whole model answers without Python (issue #710, step 2): the plan and the weights files of a small Qwen3, run by
`tn-kernels run`, give the logits of the same model in Python, bit for bit, at the prompt and at every token after it.

`TORCHNATIVE_NATIVE_KERNELS` names the program, as in `test_native_kernels.py`.
"""

import os
import pathlib
import subprocess
import sys
import tempfile

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
# A cache in float32, as the graphs of this test have it on every processor.
os.environ["TORCHNATIVE_KV_FLOAT16"] = "0"
_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "torchnative" / "python"), str(_REPO_ROOT / "tests" / "_support"),
                str(_REPO_ROOT / "tests" / "export")]

import torch

import _skip
from test_kept_graphs import _place, _start
from torchnative.compile import plan, static_cache, weights
from torchnative.quant import quantize_
from transformers import Qwen3Config, Qwen3ForCausalLM

PROGRAM = os.environ.get("TORCHNATIVE_NATIVE_KERNELS")
ROOM, PROMPT, STEPS = 96, 10, 20


def _qwen(tied):
    torch.manual_seed(3)
    return Qwen3ForCausalLM(Qwen3Config(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, max_position_embeddings=2048, tie_word_embeddings=tied, eos_token_id=None)).eval()


def _python(model, ids):
    """The tokens and the logits of each call, without a compiler."""
    cache, tokens, said, logits = static_cache(model.config, ROOM, dtype=torch.float32), ids, [], []
    with torch.no_grad():
        for _ in range(STEPS):
            row = model(torch.tensor([tokens]), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
            logits.append(row.contiguous().numpy().tobytes())
            tokens = [int(row.argmax())]
            said += tokens
    return said, logits


def _program(files, ids, out, packed):
    done = subprocess.run([PROGRAM, "run", str(files / "m.tnplan"), str(files / packed), str(ROOM), str(STEPS),
                           ",".join(map(str, ids)), str(out)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return [int(t) for t in done.stdout.split()], out.read_bytes()


def _compare(tied, name):
    model = _qwen(tied)
    quantize_(model, name, predicate=None if not tied else lambda path, _: "lm_head" not in path)
    ids = [(7 * i + 3) % 96 for i in range(PROMPT)]
    said, logits = _python(model, ids)
    with _place(model) as (files, graphs):
        _start(model, graphs)
        kept = max(graphs.rglob("*.bin"), key=lambda p: p.stat().st_size)
        plan.write_plan(kept, files / "m.tnplan")
        needs = weights.requirements(plan.describe(plan.read_kept(kept)))
        for packed in (False, True):
            weights.write_weights(model, needs, files / f"{packed}.w", packed=packed)
            tokens, got = _program(files, ids, files / "out", f"{packed}.w")
            size = len(logits[0])
            for step, want in enumerate(logits):
                assert got[step * size:][:size] == want, f"{name}, tied {tied}, packed {packed}: call {step} differs"
            assert tokens == said


def _needs_program(test):
    def run():
        if PROGRAM is None:
            _skip.skip("TORCHNATIVE_NATIVE_KERNELS does not name the program tn-kernels")
            return
        test()
    return run


@_needs_program
def test_q8_0_with_a_tied_head():
    _compare(True, "q8_0")


@_needs_program
def test_q4_0_with_a_quantised_head():
    _compare(False, "q4_0")


if __name__ == "__main__":
    sys.exit(_skip.run_tests(
        [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")],
        suite="test_native_run",
    ))
