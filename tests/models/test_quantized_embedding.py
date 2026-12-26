"""A tied model keeps its token table once, as blocks (issue #584).

The rows `QuantizedEmbedding` reads must be those of the dequantised table, bit
for bit, in every place a model uses them: eager, compiled, in a subclass that
scales them, and loaded from a GGUF file.
"""
import copy
import gc
import os
import pathlib
import sys
import tempfile

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "torchnative" / "python"), str(_REPO_ROOT / "tests" / "_support")]

import torch
import _skip
from _memory import charged
from torchnative.compile import attach_to_module, in_background, static_cache
from torchnative.quant import QuantizedEmbedding, QuantizedLinear, quantize_, storage_bytes
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import StaticCache


def _model(tied=True):
    torch.manual_seed(3)
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=259, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=128, tie_word_embeddings=tied,
    )).eval()


def _raises(kind, call, text=""):
    try:
        call()
    except kind as error:
        assert text in str(error), error
    else:
        raise AssertionError(f"no {kind.__name__}")


def test_rows_are_those_of_the_dequantised_table():
    for fmt in ("q4_0", "q8_0", "q4_1", "f16", "f32"):
        for rows in (8, 259):  # 259: the rows past the last group of four are stored apart
            blocks = torch._C._quantize(torch.randn(rows, 64), fmt)
            table = torch._C._dequantize(blocks)
            for ids in (torch.arange(rows), torch.tensor([[rows - 1, 0, 5], [5, 2, 7]]), torch.tensor(3),
                        torch.zeros((2, 0), dtype=torch.long), torch.tensor([1, 6], dtype=torch.int32),
                        torch.arange(8).reshape(2, 4).t()):
                got = torch._C._quantized_embedding(ids, blocks)
                assert torch.equal(got, table[ids.long()]) and got.shape == (*ids.shape, 64), (fmt, rows, ids.shape)
    _raises(IndexError, lambda: torch._C._quantized_embedding(torch.tensor([259]), blocks), "index out of range")
    _raises(IndexError, lambda: torch._C._quantized_embedding(torch.tensor([-1]), blocks), "index out of range")
    _raises(RuntimeError, lambda: torch._C._quantized_embedding(torch.tensor([1.0]), blocks), "indices")


def _write(folder, blocks, offset=0):
    path = os.path.join(folder, "blocks.bin")
    with open(path, "wb") as f:
        f.write(b"x" * offset + bytes(torch._C._quantized_blob(blocks)))
    return path


def test_a_table_left_in_its_file_answers_like_one_in_memory():
    with tempfile.TemporaryDirectory() as folder:
        for fmt in ("q4_0", "q8_0", "q6_k"):
            blocks = torch._C._quantize(torch.randn(259, 256), fmt)
            path = _write(folder, blocks, offset=4096 + 32)
            mapped = torch._C._quantized_mapped(path, 4096 + 32, (259, 256), fmt)
            for ids in (torch.tensor([[258, 0, 5], [5, 2, 7]]), torch.arange(259), torch.tensor(3)):
                assert torch.equal(torch._C._quantized_embedding(ids, mapped), torch._C._quantized_embedding(ids, blocks)), fmt
            assert torch.equal(torch._C._dequantize(mapped), torch._C._dequantize(blocks))
            for rows in (1, 3, 4, 13, 40):
                x = torch.randn(rows, 256)
                for x in (x, (x * 40).clamp(-128, 127).to(torch.int8)):
                    got, want = (torch._C._quantized_linear(x, q, None) for q in (mapped, blocks))
                    assert torch.equal(got, want), (fmt, rows, x.dtype)
            assert mapped.shape == blocks.shape and torch._C._quantized_nbytes(mapped) == torch._C._quantized_nbytes(blocks)
        _raises(ValueError, lambda: torch._C._quantized_mapped(path, 8192, (259, 256), "q6_k"), "past the end")
        _raises(ValueError, lambda: torch._C._quantized_mapped(path, 0, (4, 100), "q6_k"), "per block")
        del mapped


def test_a_weight_multiplies_from_a_file_of_its_packed_bytes():
    if torch._C._quantized_rows_kernel() == "ggml":
        _skip.skip("this CPU has no packed order")
        return
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "packed.bin")
        for fmt in ("q4_0", "q8_0"):
            weight = torch._C._quantize(torch.randn(64, 256), fmt)
            packed = torch._C._quantized_packed(weight)
            with open(path, "wb") as f:
                f.write(b"x" * 64 + packed)
            mapped = torch._C._quantized_mapped(path, 64, (64, 256), fmt, False, True)
            assert torch._C._quantized_blob(mapped) == torch._C._quantized_blob(weight), fmt
            for rows in (1, 7):
                x = torch.randn(rows, 256)
                assert torch.equal(torch._C._quantized_linear(x, mapped, None), torch._C._quantized_linear(x, weight, None)), (fmt, rows)
            del mapped
        assert torch._C._quantized_packed(torch._C._quantize(torch.randn(64, 256), "q6_k")) is None


def test_the_memory_available_is_a_part_of_all_there_is():
    free = torch._C._memory_available()
    if sys.platform in ("darwin", "linux", "android", "win32"):
        assert 2**24 < free < 2**44, free
    if sys.platform == "darwin":
        assert free < os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"), free


def test_a_table_left_in_its_file_takes_no_memory():
    if sys.platform not in ("darwin", "linux", "android"):
        _skip.skip(f"no reading of the process's own memory on {sys.platform}")
        return
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "zeros.bin")
        rows, cols = 100_000, 1024  # 109 MB of q8_0
        with open(path, "wb") as f:
            f.truncate(rows * cols // 32 * 34)
        table = QuantizedEmbedding.over(torch.nn.Embedding(rows, cols, device="meta"),
                                        torch._C._quantized_mapped(path, 0, (rows, cols), "q8_0"))
        table(torch.tensor([0]))
        start = charged()
        for first in range(0, rows, 1000):
            table(torch.arange(first, first + 100))
        grown = (charged() - start) / 2**20
        assert grown < 16, f"{grown:.0f} MB for rows of a table in a file"
        del table
        if torch._C._quantized_rows_kernel() != "ggml":
            start = charged()
            weight = torch._C._quantized_mapped(path, 0, (rows, cols), "q8_0", False, True)
            assert torch._C._quantized_linear(torch.ones(1, cols), weight, None).shape == (1, rows)
            grown = (charged() - start) / 2**20
            assert grown < 16, f"{grown:.0f} MB for a weight in the kernels' order in a file"
            del weight


def test_quantising_a_tied_head_leaves_one_table():
    model = _model()
    report = quantize_(model, "q8_0")
    table, head = model.get_input_embeddings(), model.get_output_embeddings()
    assert isinstance(table, QuantizedEmbedding) and isinstance(head, QuantizedLinear)
    assert table.qweight is head.qweight and report.shared == ["model.embed_tokens"]
    assert not [p for p in model.parameters() if tuple(p.shape) == (259, 64)], "a dense table is still there"
    dense, blocks = storage_bytes(model)
    assert dense == sum(p.numel() * 4 for p in model.parameters()) + sum(b.numel() * b.element_size() for b in model.buffers())
    assert blocks == sum(torch._C._quantized_nbytes(m.qweight) for m in model.modules() if isinstance(m, QuantizedLinear))
    assert table.weight.shape == (259, 64) and table.weight.device.type == "cpu" and table.weight.dtype == torch.float32
    ids = torch.tensor([[1, 2, 258]])
    with torch.no_grad():
        # The model on the same blocks with a dense table beside them.
        want = copy.deepcopy(_model())
        quantize_(want, "q8_0")
        plain = torch.nn.Embedding(259, 64)
        plain.weight.copy_(torch._C._dequantize(table.qweight))
        want.model.embed_tokens = plain
        assert torch.equal(model(ids).logits, want(ids).logits)
    untied = _model(tied=False)
    assert quantize_(untied, "q8_0").shared == [] and type(untied.get_input_embeddings()) is torch.nn.Embedding
    skipped = _model()
    quantize_(skipped, "q8_0", predicate=lambda name, _: name != "lm_head")
    assert skipped.get_input_embeddings().weight is skipped.lm_head.weight


def test_a_compiled_model_reads_the_blocks():
    model = _model()
    quantize_(model, "q4_0")
    plain = copy.copy(model)
    attach_to_module(model, backend="replay")
    engine = model.torchnative_compile["engine"]
    with torch.no_grad():
        for length in (5, 9, 14, 3):
            ids = (torch.arange(length) * 7 % 259).unsqueeze(0)
            ask = lambda m: m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=5, min_new_tokens=5,
                                       do_sample=False, pad_token_id=0, past_key_values=StaticCache(config=m.config, max_cache_len=40))
            assert torch.equal(ask(model), ask(plain)), length
            made = engine.stats["translate"] if length == 9 else None
            if made is not None:
                settled = made
    assert engine.stats["translate"] == settled, "a new length compiled again"


def test_a_checkpoint_with_a_tied_head_loads_as_one_table():
    from safetensors.torch import save_file
    from torchnative.quant import TorchnativeConfig

    ids = torch.tensor([[1, 2, 258, 7]])
    with tempfile.TemporaryDirectory() as home, torch.no_grad():
        made = _model()
        made.config.save_pretrained(home)
        save_file({k: v for k, v in made.state_dict().items() if k != "lm_head.weight"},
                  os.path.join(home, "model.safetensors"), metadata={"format": "pt"})
        want = _model()
        quantize_(want, "q8_0")
        got = LlamaForCausalLM.from_pretrained(
            home, dtype=torch.float32, quantization_config=TorchnativeConfig(format="q8_0", modules_to_not_convert=[])).eval()
        table, head = got.get_input_embeddings(), got.get_output_embeddings()
        assert isinstance(table, QuantizedEmbedding) and table.qweight is head.qweight
        assert torch.equal(got(ids).logits, want(ids).logits)
        assert storage_bytes(got) == storage_bytes(want)
        # Without the empty list the output layer is left alone, as before.
        default = LlamaForCausalLM.from_pretrained(home, dtype=torch.float32, quantization_config=TorchnativeConfig(format="q8_0")).eval()
        assert default.lm_head.weight is default.get_input_embeddings().weight


def test_a_buffer_beside_the_table_is_still_initialised():
    """Gemma's `embed_scale` is in no checkpoint: transformers sets it, and left at 0 it makes every row 0."""
    from safetensors.torch import save_file
    from torchnative.quant import TorchnativeConfig
    try:
        from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    except ImportError:
        _skip.skip("this transformers has no Gemma 4")
        return
    config = Gemma4TextConfig(
        vocab_size=96, vocab_size_per_layer_input=96, hidden_size=64, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32, hidden_size_per_layer_input=32,
        layer_types=["sliding_attention", "full_attention"], pad_token_id=0, tie_word_embeddings=True,
    )
    ids = torch.tensor([[1, 2, 95, 7]])
    with tempfile.TemporaryDirectory() as home, torch.no_grad():
        torch.manual_seed(5)
        made = Gemma4ForCausalLM(config).eval()
        made.config.save_pretrained(home)
        save_file({k: v.contiguous() for k, v in made.state_dict().items() if k != "lm_head.weight"},
                  os.path.join(home, "model.safetensors"), metadata={"format": "pt"})
        got = Gemma4ForCausalLM.from_pretrained(
            home, dtype=torch.float32, quantization_config=TorchnativeConfig(format="q8_0", modules_to_not_convert=[])).eval()
        table = got.get_input_embeddings()
        assert isinstance(table, QuantizedEmbedding) and table.embed_scale.item() == made.get_input_embeddings().embed_scale.item() == 8
        assert torch.equal(table(ids), torch._C._dequantize(table.qweight)[ids] * 8)
        # Its forward asks the table for its dtype, which must not break the graph.
        quick = in_background(got)
        background = quick.torchnative_compile["background"]
        assert background.wait(120), background.error
        stats = background.engine.stats
        made, missed = stats["translate"], stats.get("missed", 0)
        ask = lambda m, cache: m.generate(ids, attention_mask=torch.ones_like(ids), past_key_values=cache, max_new_tokens=6,
                                          min_new_tokens=6, do_sample=False, pad_token_id=0)
        assert torch.equal(ask(quick, static_cache(got.config, 64)), ask(got, static_cache(got.config, 64)))
        assert (stats["translate"], stats.get("missed", 0), stats["resume_wrapped"]) == (made, missed, 0), stats


def test_a_moved_model_reads_its_rows_on_the_cpu():
    if not torch.backends.mps.is_available():
        _skip.skip("needs an MPS device")
        return
    model = _model()
    quantize_(model, "q8_0")
    ids = torch.tensor([[1, 2, 258, 7]])
    with torch.no_grad():
        want, rows = model(ids).logits, model.get_input_embeddings()(ids)
        model.to("mps")
        moved = model.get_input_embeddings()(ids.to("mps"))
        assert moved.device.type == "mps" and torch.equal(moved.cpu(), rows)
        # The products are another kernel's there (test_mpsquant.py), so not the same bits.
        got = model(ids.to("mps")).logits.cpu()
    assert torch.allclose(got, want, atol=2e-2), (got - want).abs().max()


class _Scaled(torch.nn.Embedding):
    """As Gemma's: the rows times a constant in the weight's dtype."""

    def forward(self, ids):
        return super().forward(ids) * torch.tensor(8.0).to(self.weight.dtype)


def test_a_subclass_keeps_what_it_does_to_the_rows():
    table = _Scaled(16, 32)
    blocks = torch._C._quantize(table.weight.detach(), "q8_0")
    ids = torch.tensor([[3, 15, 0]])
    QuantizedEmbedding.over(table, blocks)
    want = torch._C._dequantize(blocks)[ids] * 8
    assert isinstance(table, _Scaled) and "weight" not in dict(table.named_parameters())
    assert torch.equal(table(ids), want)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = table

        def forward(self, ids):
            return self.table(ids)

    net = attach_to_module(Net(), backend="replay")
    with torch.no_grad():
        assert torch.equal(net(ids), want)
    assert net.torchnative_compile["engine"].stats["translate"] == 1


def test_a_half_precision_weight_multiplies_like_the_widened_one():
    """Issue #613. The weight is widened in registers: only the order of the sums differs."""
    for out, cols in ((1, 5), (6, 32), (39, 31), (1100, 257)):
        wide = (torch.randn(out, cols) * 0.05).to(torch.float16).to(torch.float32)
        half = torch._C._quantize(wide, "f16")
        for shape in ((1, cols), (1, 1, cols), (4, cols), (2, 3, cols), (40, cols)):
            x = torch.randn(shape)
            got, want = torch._C._quantized_linear(x, half), torch.nn.functional.linear(x, wide)
            assert got.shape == want.shape == (*shape[:-1], out)
            # 1.2e-7 for each of the sums, whose terms add up to no more than this.
            bound = 1.2e-7 * cols * torch.nn.functional.linear(x.abs(), wide.abs())
            assert ((got - want).abs() <= bound).all(), (out, cols, shape, (got - want).abs().max())
    x = torch.zeros(1, 32)
    x[0, 3] = 1.0001  # float16 would make it 1
    half = torch._C._quantize(torch.ones(6, 32), "f16")
    assert torch.equal(torch._C._quantized_linear(x, half), torch.full((1, 6), 1.0001))


def test_rows_taken_four_together_have_the_bits_of_rows_taken_alone():
    """Issue #613: the `q6_k` kernel for four rows adds its sums in another order, as integers."""
    weight = torch.randn(7, 2560) * (10.0 ** torch.arange(-3.0, 4.0))[:, None]
    whole = torch._C._quantize(weight, "q6_k")
    for x in (torch.randn(1, 2560), torch.randn(3, 2560) * 100, torch.ones(1, 2560)):
        alone = [torch._C._quantized_linear(x, torch._C._quantize(row[None], "q6_k")) for row in weight]
        assert torch.equal(torch._C._quantized_linear(x, whole), torch.cat(alone, -1))


def test_refusals():
    table = torch.nn.Embedding(8, 32)
    _raises(ValueError, lambda: QuantizedEmbedding.over(table, torch._C._quantize(torch.randn(4, 32), "q8_0")), "shape")
    assert not QuantizedEmbedding.takes(torch.nn.Embedding(8, 32, max_norm=1.0))


if __name__ == "__main__":
    only = sys.argv[1:]
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and (not only or any(o in n for o in only))]
    raise SystemExit(1 if _skip.run_tests(tests, suite="test_quantized_embedding") else 0)
