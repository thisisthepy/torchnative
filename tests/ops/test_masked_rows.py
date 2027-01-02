"""A row of attention whose mask hides every key answers zeros (issue #729).

`transformers` makes such rows for the padded positions of a batch. Until #729 they answered NaN, which
the next layer's keys carried into the whole padded sequence: `generate` gave token 0 for it, without an
error. Upstream 2.13 answers zeros on the CPU and on mps; `tests/golden` compares the CPU with upstream.

* the attention alone, on the CPU and on mps, for each kernel a call can reach (one row, a few, a
  prompt's many, head sizes with and without a fused kernel), dtype and kind of mask: the row that sees
  no key is zeros, and every other row is what it is without that row in the call;
* against numbers recorded from upstream 2.13.0 (the CPU's and mps's are equal to five digits), for both
  kinds of mask in float32 and float16, called and as a compiled module;
* a small model: of two prompts in one batch, padded on the left or on the right, each has the logits that
  it has alone; padded on the left it answers the same tokens, with and without `in_background`.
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


# `scaled_dot_product_attention(q, k, v, mask)` of the tensors below, one head of two, torch 2.13.0.
_RECORDED = [0.0, 0.0, 0.0, 0.0, -0.581009, -0.113244, 0.695351, -0.588846, 0.066686, -0.157027, 0.091863, 0.064273,
             0.0, 0.0, 0.0, 0.0, 0.433367, -0.014138, -0.419092, 0.437291, -0.277599, 0.006936, 0.270596, -0.280155]


class _Attend(torch.nn.Module):
    def forward(self, q, k, v, mask):
        return _ATTEND(q, k, v, attn_mask=mask)


def test_the_answers_are_those_recorded_from_upstream_compiled_or_not():
    import torchnative.compile as C
    sines = lambda keys, step: (torch.arange(2.0 * keys * 4) * step).sin().reshape(1, 2, keys, 4)
    sees = torch.tensor([[0, 0, 0, 0, 0], [0, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)[None, None]
    for device in _devices():
        for dtype in (torch.float32, torch.float16):
            q, k, v = (t.to(dtype).to(device) for t in (sines(3, 1.3), sines(5, 0.7), sines(5, 2.1)))
            added = torch.zeros(1, 1, 3, 5).masked_fill(~sees, float("-inf")).to(dtype)
            for mask in (sees, added):
                mask = mask.to(device)
                with torch.no_grad():
                    compiled = _Attend().eval()
                    C.attach_to_module(compiled, backend="replay")
                    before = C.replay_stats()["replayed"]
                    compiled(q, k, v, mask)
                    for how, got in (("called", _Attend()(q, k, v, mask)), ("compiled", compiled(q, k, v, mask))):
                        got = got.cpu().float().flatten().tolist()
                        assert C.replay_stats()["replayed"] == before + 1, C.replay_stats()
                        far = max(abs(a - b) for a, b in zip(got, _RECORDED))
                        assert got[:4] == got[12:16] == [0.0] * 4 and far <= (2e-6 if dtype == torch.float32 else 1e-3), (
                            device, dtype, mask.dtype, how, got)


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
    right = torch.cat([long, torch.cat([short, torch.zeros(1, 4, dtype=torch.long)], 1)])
    with torch.no_grad():
        for device in _devices():
            plain = _model().to(device)
            for ids, mask, at in ((both, seen, slice(4, 12)), (right, seen.flip(1), slice(0, 8))):
                places = (mask.cumsum(-1) - 1).clamp(min=0)
                got = plain(ids.to(device), attention_mask=mask.to(device), position_ids=places.to(device)).logits
                for row, where, alone in ((0, slice(0, 12), long), (1, at, short)):
                    far = float((got[row, where] - plain(alone.to(device)).logits[0]).abs().max())
                    assert far <= 1e-5, (device, at, row, far)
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
