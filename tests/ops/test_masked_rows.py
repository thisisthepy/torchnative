"""A row of attention whose mask hides every key answers zeros (issue #729).

`transformers` makes such rows for the padded positions of a batch. Until #729 they answered NaN, which
the next layer's keys carried into the whole padded sequence: `generate` gave token 0 for it, without an
error. Upstream 2.13 answers zeros on the CPU and on mps; `tests/golden` compares the CPU with upstream.

* the attention alone, on the CPU and on mps, for each kernel a call can reach (one row, a few, a
  prompt's many, head sizes with and without a fused kernel), dtype and kind of mask: the row that sees
  no key is zeros, and every other row is what it is without that row in the call;
* a small model: a prompt padded on the left answers the tokens that it answers alone, greedy and
  sampled, with and without `in_background`.
"""

import os
import pathlib
import sys

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")

_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "torchnative" / "python"), str(_REPO_ROOT / "tests" / "_support")]

import _skip
import torch

_ATTEND = torch.nn.functional.scaled_dot_product_attention


def _devices():
    return ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def test_a_row_that_sees_no_key_is_zeros_and_changes_no_other_row():
    n = 0
    for device in _devices():
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for head in (20, 64):
                for rows, keys in ((1, 40), (3, 40), (40, 40), (120, 200)):
                    torch.manual_seed(rows + head)
                    q = torch.randn(2, 4, rows, head).to(dtype).to(device)
                    k, v = (torch.randn(2, 2, keys, head).to(dtype).to(device).repeat_interleave(2, 1) for _ in range(2))
                    sees = torch.ones(2, 1, rows, keys, dtype=torch.bool)
                    sees[1, 0, 0] = False
                    added = torch.zeros(2, 1, rows, keys).masked_fill(~sees, float("-inf")).to(dtype)
                    want = _ATTEND(q, k, v, attn_mask=torch.ones_like(sees).to(device)).cpu().float()
                    for mask in (sees, added):
                        got = _ATTEND(q, k, v, attn_mask=mask.to(device)).cpu().float()
                        what = (device, dtype, head, rows, keys, mask.dtype)
                        assert not got[1, :, 0].any(), what
                        got[1, :, 0] = want[1, :, 0]
                        assert float((got - want).abs().max()) <= (2e-6 if dtype == torch.float32 else 2e-2), what
                        n += 1
    print("   %d calls" % n)


def _model():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, max_position_embeddings=512)).eval()


def test_a_prompt_padded_on_the_left_answers_what_it_answers_alone():
    try:
        import transformers  # noqa: F401
    except ImportError:
        _skip.skip("transformers is not installed")
        return
    from torchnative.compile import in_background
    long = (torch.arange(12) * 7 % 100 + 3)[None]
    short = long.flip(1)[:, 4:]
    both = torch.cat([long, torch.cat([torch.zeros(1, 4, dtype=torch.long), short], 1)])
    seen = torch.ones_like(both)
    seen[1, :4] = 0
    with torch.no_grad():
        for device in _devices():
            plain = _model().to(device)
            for how in ("eager", "in background"):
                model = plain if how == "eager" else in_background(plain)
                ask = lambda ids, mask, **kw: model.generate(
                    ids.to(device), attention_mask=mask.to(device), max_new_tokens=8, min_new_tokens=8, pad_token_id=0,
                    **kw)[:, ids.shape[1]:].tolist()
                alone = [ask(x, torch.ones_like(x), do_sample=False)[0] for x in (long, short)]
                assert len(set(alone[1])) > 1, alone
                assert ask(both, seen, do_sample=False) == alone, (device, how)
            if device == "cpu":  # on mps `multinomial` still refuses
                assert ask(both, seen, do_sample=True, top_k=1) == alone


if __name__ == "__main__":
    sys.exit(_skip.run_tests([(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")], suite="test_masked_rows"))
