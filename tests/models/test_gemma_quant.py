"""Gemma's QAT checkpoints run from their packed weights (issue #596).

`torchnative.quant.hf` moves the 2, 4 and 8-bit integers of a checkpoint into ggml
blocks. The blocks must hold exactly those integers, the model must answer as it does
with transformers' own layers, and a load must not unpack a weight.
"""
import json
import logging
import os
import pathlib
import sys
import tempfile

os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
_REPO_ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "AGENTS.md").is_file())
sys.path[:0] = [str(_REPO_ROOT / "torchnative" / "python"), str(_REPO_ROOT / "tests" / "_support")]

import torch
import _skip
import transformers

try:
    from transformers.integrations import gemma_quant
    from transformers.quantizers.auto import AUTO_QUANTIZER_MAPPING
except ImportError:
    gemma_quant = None
else:
    UPSTREAM = AUTO_QUANTIZER_MAPPING["gemma"]
    from torchnative.quant import hf
    OURS = AUTO_QUANTIZER_MAPPING["gemma"]

    class Upstream(UPSTREAM):
        """transformers' own quantizer, given a table with the scales of the checkpoint: it is made for one per row,
        and a newer loader (5.23, not 5.15) refuses more."""

        def _process_model_before_weight_loading(self, model, **kwargs):
            super()._process_model_before_weight_loading(model, **kwargs)
            table = model.model.embed_tokens_per_layer
            table.embedding_scale = torch.nn.Parameter(torch.empty(table.num_embeddings, 4, device="meta"), requires_grad=False)

    UNPACK = {2: gemma_quant._unpack_int2, 4: gemma_quant._unpack_int4, 8: lambda packed, _: packed}

VOCABULARY = 300
MULTIPLIES_FAST = torch._C._PackedIntegers.kernel() != "plain"


def test_right_shift():
    x = torch.tensor([200, 255, 7, 0], dtype=torch.uint8)
    assert (x >> 4).tolist() == [12, 15, 0, 0] and (x >> 4).dtype == torch.uint8
    assert (x >> 8).tolist() == [0, 0, 0, 0] and (x >> 0).tolist() == x.tolist()
    for dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
        y = torch.tensor([[100, -100], [-1, 0]], dtype=dtype)
        assert (y >> 3).tolist() == [[12, -13], [-1, 0]] and (y >> 3).dtype == dtype
        assert (y >> 64).tolist() == (y >> -1).tolist() == [[0, -1], [-1, 0]]
    for wrong in (lambda: torch.tensor([1.0]) >> 1, lambda: x >> 1.5):
        try:
            wrong()
        except NotImplementedError as error:
            assert "rshift_cpu" in str(error)
        else:
            raise AssertionError("a shift of or by a float")


def output_step(module, width):
    """A step with which 256 of them reach over the outputs. The scale of `module` is 0: it does not round them."""
    return module(torch.randn(1, 64, width)).std() * 4 / 127


def layer(bits, width, rows=37, calibrated=True, bias=False):
    """transformers' layer with random integers and with scales that float16 does not hold exactly."""
    module = gemma_quant.QuantizedLinear(width, rows, bias=bias, num_bits=bits).requires_grad_(False)
    kind = torch.iinfo(module.weight.dtype)
    module.weight.data = torch.randint(kind.min, kind.max + 1, module.weight.shape).to(module.weight.dtype)
    module.weight_scale.data = torch.rand(rows, 1) * 0.01 + 0.0001
    if calibrated:
        module.input_activation_scale.data = torch.tensor(0.031)
        module.output_activation_scale.data = output_step(module, width)
    return module


def converted(module):
    ours = hf.GemmaQuantizedLinear(module)
    ours.adopt(module.weight)
    return ours


def relative(got, expected):
    return float((got - expected).square().mean().sqrt() / expected.square().mean().sqrt())


def gemma_test_the_blocks_hold_the_integers_of_the_checkpoint():
    for bits, width, rows in ((4, 32, 5000), (4, 160, 37), (2, 256, 37), (2, 768, 5), (8, 32, 5000), (8, 256, 37)):
        module = layer(bits, width, rows)  # 5000: more than are converted at once
        ours = converted(module)
        integers = UNPACK[bits](module.weight, width).to(torch.float32)
        assert torch.equal(torch._C._dequantize(ours.qweight), integers), (bits, width)
        assert "weight" not in ours.state_dict() and torch.equal(ours.weight_scale, module.weight_scale)


def gemma_test_a_layer_answers_as_that_of_transformers():
    for bits, width in ((4, 160), (2, 256), (8, 96)):
        for bias in (False, True):
            module = layer(bits, width, bias=bias)
            ours = converted(module)
            for x in (torch.randn(1, 1, width), torch.randn(2, 40, width)):
                steps = (ours(x) - module(x)) / module.output_activation_scale
                # a sum in float32 can end on the other side of the middle between two steps
                assert steps.abs().max() < 1.01 and steps.abs().round().sum() <= 1, (bits, bias, steps.abs().max())
                module.output_activation_scale.data = ours.output_activation_scale.data = torch.tensor(0.0)
                assert relative(ours(x), module(x)) < 1e-5, (bits, bias)
                module.output_activation_scale.data = ours.output_activation_scale.data = output_step(module, width)
            half = ours(x.to(torch.bfloat16))
            assert half.dtype == torch.bfloat16 and relative(half.float(), module(x)) < 0.03
            module = layer(bits, width, calibrated=False, bias=bias)
            # no range for the input: the rounding of any block product
            assert relative(converted(module)(x), module(x)) < 0.015


def checkpoint(folder, bits_of_head=2, hidden=256):
    """A tiny Gemma 4 for text, stored as `google/gemma-4-E4B-it-qat-mobile-transformers` is."""
    settings = dict(
        num_bits=4, quantize_embeddings=True,
        module_quant_configs={r"^lm_head$": {"num_bits": bits_of_head}, r"embed_tokens$": {"num_bits": 2},
                              r"embed_tokens_per_layer$": {"num_bits": 2}, r"per_layer_(input_gate|projection)$": {"num_bits": 8}},
        modules_to_not_convert=["per_layer_model_projection"])
    config = transformers.Gemma4TextConfig(
        vocab_size=VOCABULARY, vocab_size_per_layer_input=VOCABULARY, hidden_size=hidden, intermediate_size=512,
        num_hidden_layers=4, num_kv_shared_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        layer_types=["sliding_attention", "full_attention"] * 2, sliding_window=16, hidden_size_per_layer_input=32,
        max_position_embeddings=256, tie_word_embeddings=False, pad_token_id=0, bos_token_id=1, eos_token_id=None)
    torch.manual_seed(5)
    model = transformers.Gemma4ForCausalLM(config)
    model = gemma_quant.replace_with_quant_layers(
        model, transformers.utils.quantization_config.GemmaQuantizationConfig(**settings), settings["modules_to_not_convert"])
    state = {}
    for name, value in model.state_dict().items():
        if not value.is_floating_point():
            kind = torch.iinfo(value.dtype)
            value = torch.randint(kind.min, kind.max + 1, value.shape).to(value.dtype)
        elif name.endswith("weight_scale"):
            value = torch.rand(value.shape) * 0.002 + 0.004
        elif name.endswith("embedding_scale"):
            blocks = 4 if "per_layer" in name else 1  # one scale for the values of each layer
            value = torch.rand(value.shape[0], blocks) * 0.1 + 0.2
        elif name.endswith("activation_scale"):
            value = torch.tensor(0.05)
        state[name] = value.contiguous().clone()
    from safetensors.torch import save_file
    save_file(state, os.path.join(folder, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump({**config.to_dict(), "architectures": ["Gemma4ForCausalLM"],
                   "quantization_config": {"quant_method": "gemma", **settings}}, f)
    return state


def load(folder, quantizer, dtype=torch.float32, **how):
    AUTO_QUANTIZER_MAPPING["gemma"] = quantizer
    try:
        return transformers.Gemma4ForCausalLM.from_pretrained(folder, dtype=dtype, local_files_only=True, **how).eval()
    finally:
        AUTO_QUANTIZER_MAPPING["gemma"] = OURS


def generate(model, prompt, count=20):
    with torch.no_grad():
        return model.generate(prompt, max_new_tokens=count, do_sample=False, return_dict_in_generate=True, output_logits=True)


def gemma_test_a_loaded_model_answers_as_with_transformers_layers():
    with tempfile.TemporaryDirectory() as folder:
        state = checkpoint(folder)
        upstream, ours = load(folder, Upstream), load(folder, OURS)
        kinds = {name: type(module).__name__ for name, module in ours.named_modules()}
        assert kinds["lm_head"] == kinds["model.layers.0.mlp.up_proj"] == "GemmaQuantizedLinear"
        assert not any(kind == "QuantizedLinear" for kind in kinds.values()), kinds
        for name, module in ours.named_modules():
            if isinstance(module, hf.GemmaQuantizedLinear):
                packed = state[f"{name}.weight"]
                assert torch.equal(torch._C._quantized_embedding(torch.arange(module.out_features), module.qweight),
                                   UNPACK[module.num_bits](packed, module.in_features).to(torch.float32)), name
        assert ours.hf_quantizer.pre_quantized and not ours.hf_quantizer.is_serializable
        prompt = torch.tensor([[1, 17, 40, 3, 250, 9, 77]])
        a, b = generate(upstream, prompt), generate(ours, prompt)
        error = relative(torch.stack(b.logits), torch.stack(a.logits)) if a.sequences.equal(b.sequences) else None
        assert error is not None and error < 0.1, (a.sequences.tolist(), b.sequences.tolist(), error)
        half = load(folder, OURS, torch.bfloat16)
        assert half.lm_head.weight_scale.dtype == torch.float32 and half.model.norm.weight.dtype == torch.bfloat16
        assert generate(half, prompt, 2).sequences.shape == (1, 9)


def gemma_test_a_compiled_model_multiplies_the_blocks():
    import copy
    from torchnative.compile import attach_to_module

    with tempfile.TemporaryDirectory() as folder:
        checkpoint(folder)
        model = load(folder, OURS)
        plain = copy.copy(model)
        attach_to_module(model, backend="replay")
        ids = torch.tensor([[1, 17, 40, 3, 250, 9, 77]])
        ask = lambda m: m.generate(ids, max_new_tokens=6, do_sample=False, past_key_values=transformers.StaticCache(
            config=m.config, max_cache_len=40))
        with torch.no_grad():
            torch._C._capture_replay_counters(True)
            assert torch.equal(ask(model), ask(plain))
            assert torch._C._capture_replay_counters(True)["float_runs"] > 0
        assert model.torchnative_compile["engine"].stats["translate"]


def gemma_test_the_table_is_unpacked_only_where_it_is_read():
    with tempfile.TemporaryDirectory() as folder:
        checkpoint(folder)
        upstream, ours = load(folder, Upstream), load(folder, OURS)
        table, whole = ours.model.embed_tokens.weight, upstream.model.embed_tokens.weight
        assert (table.shape, table.dtype, table.device) == (whole.shape, whole.dtype, whole.device)
        assert torch.equal(table[3, :], whole[3, :]) and torch.equal(table[3], whole[3]) and torch.equal(table[3, 5:9], whole[3, 5:9])
        assert torch.equal(table[torch.tensor([1, 4])], whole[torch.tensor([1, 4])]) and torch.equal(table.sum(), whole.sum())
        ids = torch.tensor([[5, 0, 299]])
        for name in ("embed_tokens", "embed_tokens_per_layer"):
            assert torch.equal(getattr(ours.model, name)(ids), getattr(upstream.model, name)(ids))


def gemma_test_tables_and_a_bfloat16_layer_stay_in_the_file():
    from safetensors.torch import load_file, save_file

    with tempfile.TemporaryDirectory() as folder:
        checkpoint(folder)
        path = os.path.join(folder, "model.safetensors")
        name = "model.per_layer_model_projection.weight"
        state = load_file(path)
        state[name] = state[name].to(torch.bfloat16)
        # Names of the inner model, to which the loader adds the prefix.
        state = {key.removeprefix("model."): value for key, value in state.items()}
        wide = state[name.removeprefix("model.")].to(torch.float32)
        save_file(state, path, metadata={"format": "pt"})
        ours = load(folder, OURS)
        mapped = ours.hf_quantizer.mapped
        tables = ["model.embed_tokens.embedding_quantized", "model.embed_tokens_per_layer.embedding_quantized"]
        layers = [f"{layer}.weight" for layer in ours.hf_quantizer.converted] if MULTIPLIES_FAST else []
        assert sorted(mapped) == sorted([*tables, name, *layers]), mapped
        ours.to("cpu")
        assert not set(mapped) & {key for key, _ in ours.named_parameters()}
        projection = ours.model.per_layer_model_projection
        assert torch._C._quantized_format(projection.qweight) == "bf16"
        assert (projection.weight.dtype, projection.weight.shape) == (torch.float32, wide.shape)
        for rows in (1, 4, 5, 9):
            x = torch.randn(rows, projection.in_features)
            assert relative(projection(x), torch.nn.functional.linear(x, wide)) < 1e-5, rows
        prompt = torch.tensor([[1, 17, 40, 3, 250, 9, 77]])
        answer = generate(ours, prompt)
        # The text part of a larger model, whose names the caller changes.
        whole = {f"model.language_model.{key}" if not key.startswith("lm_head") else key: value
                 for key, value in state.items()}
        save_file({**whole, "model.vision_tower.other.weight": torch.zeros(3)}, path, metadata={"format": "pt"})
        text = load(folder, OURS, key_mapping={r"^model\.language_model\.": "model."})
        assert sorted(text.hf_quantizer.mapped) == sorted(mapped), text.hf_quantizer.mapped
        assert torch.equal(torch.stack(generate(text, prompt).logits), torch.stack(answer.logits))
        save_file(state, path, metadata={"format": "pt"})
        half = load(folder, OURS, torch.bfloat16)
        assert type(half.model.per_layer_model_projection) is torch.nn.Linear
        ids = torch.tensor([[5, 0, 299]])
        assert half.model.embed_tokens(ids).dtype == torch.bfloat16
        assert torch.equal(half.model.embed_tokens(ids), load(folder, Upstream, torch.bfloat16).model.embed_tokens(ids))
        state[name.removeprefix("model.")] = wide
        save_file(state, path, metadata={"format": "pt"})
        dense = load(folder, OURS)
        assert type(dense.model.per_layer_model_projection) is torch.nn.Linear
        wanted = generate(dense, prompt)
        assert torch.equal(answer.sequences, wanted.sequences)
        assert relative(torch.stack(answer.logits), torch.stack(wanted.logits)) < 1e-3


def test_a_bfloat16_row_answers_alike_alone_and_among_others():
    """Several drafted tokens are checked in one call and must give the answer of one at a time."""
    torch.manual_seed(3)
    for shape in ((64, 512), (67, 520), (1030, 256)):
        weight = (torch.randn(*shape) * 0.05).to(torch.bfloat16)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "weight")
            with open(path, "wb") as file:
                file.write(bytes(64) + weight.view(torch.uint8).numpy().tobytes())
            mapped = torch._C._quantized_mapped(path, 64, shape, "bf16", False)
            x = torch.randn(40, shape[1])
            alone = torch.cat([torch._C._quantized_linear(row[None], mapped, None) for row in x])
            assert relative(alone, torch.nn.functional.linear(x, weight.to(torch.float32))) < 1e-5
            prompt = torch._C._quantized_linear(x, mapped, None)  # 40 rows go through a faster product
            assert relative(prompt, alone) < 1e-5
            for rows in range(1, 32):
                got = torch._C._quantized_linear(x[:rows], mapped, None)
                assert torch.equal(got, alone[:rows]), (shape, rows)
            del mapped


def gemma_test_a_loader_that_passes_the_model_with_the_names_is_served_too():
    """transformers 5.15 gives `update_weight_conversions` the names alone, 5.23 the model as well."""
    seen = []

    class Newer(UPSTREAM):
        def update_weight_conversions(self, weight_conversions, model):
            seen.append(model)
            return weight_conversions

    class Caller(hf._gemma_quantizer(Newer)):
        def update_weight_conversions(self, weight_conversions, *_):
            return super().update_weight_conversions(weight_conversions, "the model")

    with tempfile.TemporaryDirectory() as folder:
        checkpoint(folder)
        ours, wanted = load(folder, Caller), load(folder, OURS)
        assert seen == ["the model"]
        assert ours.hf_quantizer.mapped and ours.hf_quantizer.mapped == wanted.hf_quantizer.mapped


def gemma_test_a_weight_in_the_file_has_a_size():
    """Gemstone adds up `_quantized_nbytes` of all `qweight`s for a model's size."""
    with tempfile.TemporaryDirectory() as folder:
        table = checkpoint(folder)["model.embed_tokens.embedding_quantized"]
        ours = load(folder, OURS)
        held = [module.qweight for module in ours.modules() if getattr(module, "qweight", None) is not None]
        assert held and all(torch._C._quantized_nbytes(weight) > 0 for weight in held)
        assert torch._C._quantized_nbytes(ours.model.embed_tokens.qweight) == table.numel()


def gemma_test_what_does_not_fit_runs_in_transformers_layers_and_is_said():
    messages = []

    class Listener(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    listener = Listener()
    hf.logger.addHandler(listener)
    try:
        with tempfile.TemporaryDirectory() as folder:
            checkpoint(folder, hidden=96)  # 2-bit blocks hold 256 values
            upstream, ours = load(folder, Upstream), load(folder, OURS)
            assert type(ours.lm_head) is gemma_quant.QuantizedLinear
            assert isinstance(ours.model.layers[0].mlp.down_proj, hf.GemmaQuantizedLinear)
            assert len([m for m in messages if "lm_head" in m and "1 of " in m]) == 1, messages
            x = torch.randn(1, 3, 96)
            assert torch.equal(ours.lm_head(x), upstream.lm_head(x))
            messages.clear()
            checkpoint(folder)
            load(folder, OURS)
            assert not messages, messages
    finally:
        hf.logger.removeHandler(listener)


def gemma_test_a_head_that_reads_all_of_its_weight_takes_no_memory_for_it():
    import resource

    unit = 1 if sys.platform == "darwin" else 1024
    module = layer(2, 2560, rows=60000)  # 38 MB packed, 600 MB as float32
    ours = converted(module)
    x = torch.randn(1, 1, 2560)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    ours(x)
    grown = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit - before
    assert grown < 20e6, f"{grown / 1e6:.0f} MB"


def gemma_test_the_conversion_never_unpacks():
    """Peak of numpy and Python memory while a weight is converted: its blocks and a few rows."""
    import tracemalloc

    module = layer(2, 2560, rows=60000)
    ours = hf.GemmaQuantizedLinear(module)
    blocks = 60000 * 10 * 84
    tracemalloc.start()
    try:
        ours.adopt(module.weight)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1.6 * blocks, f"{peak / 1e6:.0f} MB for {blocks / 1e6:.0f} MB of blocks"


def _with_gemma(test):
    def run():
        if gemma_quant is None:
            return _skip.skip(f"transformers {transformers.__version__} has no Gemma quantizer")
        return test()
    return run


for _name, _test in list(globals().items()):
    if _name.startswith("gemma_test_"):
        globals()[_name.removeprefix("gemma_")] = _with_gemma(_test)


if __name__ == "__main__":
    only = sys.argv[1:]
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and (not only or any(o in n for o in only))]
    raise SystemExit(1 if _skip.run_tests(tests, suite="test_gemma_quant") else 0)
