"""`torchnative.compile` of a module on `mps` (issue #536, the prefill path).

A model on `mps` could not be captured at all: Dynamo's fake-tensor conversion
asked for `untyped_storage()` and `torch._C._dispatch_key_set()` of an `mps`
tensor, and both refused. The graph Dynamo traces then builds the causal mask
explicitly (an integer `cumsum`, an explicit `attn_mask`), which on `mps` was
one kernel per element and the unfused attention. Claims:

* *integer cumsum off the CPU is exact*: `cumsum` of int64/int32/bool on `mps`
  equals the CPU's, every shape (the log-step scan adds integers, which is
  associative). Killed by an off-by-one in the scan's steps.
* *a module on mps is captured and replayed*: an attention block attached with
  `backend="replay"` captures once, replays after, and answers what the same
  module answers uncompiled. Killed by either refusal coming back (the forward
  then raises CompileRefused) or by a replay that drifts from eager.
* *the replay's fused kernels run on mps*: RMSNorm, the rotary embedding and
  `silu(g) * u` written as a Llama writes them are each one Metal kernel in a
  replay (the counters say so) and agree with eager within float32 rounding
  (the fused kernel rounds once, the graph after every op). Killed by a
  matcher that refuses mps or a kernel that indexes a strided operand wrong.
* *a device tensor's storage is a handle*: `untyped_storage()` of an `mps`
  tensor has the storage's identity (shared by a view) and refuses its bytes.
"""

import os
import pathlib
import sys

_TESTS_DIR = pathlib.Path(__file__).resolve().parents[2]
for extra in (_TESTS_DIR / "_support", _TESTS_DIR.parent / "torchnative" / "python"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")

import _skip  # noqa: E402


def _torch():
    if not (_TESTS_DIR.parent / "torchnative" / "python" / "torch" / "__init__.py").is_file():
        return None
    import torch

    if not hasattr(torch._C, "_metal_counters") or not torch.backends.mps.is_available():
        return None
    return torch


def _need():
    torch = _torch()
    if torch is None:
        raise _skip.Skip("no vendored shim with Metal here")
    return torch


def test_integer_cumsum_on_mps_equals_the_cpu():
    torch = _need()
    g = torch.Generator().manual_seed(536)
    cases = 0
    for dt in (torch.int64, torch.int32):
        for shape, dim in (((1, 512), -1), ((3, 7, 5), 1), ((1000,), 0), ((2, 3), 1), ((4, 2), 1), ((5,), 0), ((2, 1), 1)):
            x = torch.randint(-50, 50, shape, dtype=dt, generator=g)
            assert torch.equal(x.cumsum(dim), x.to("mps").cumsum(dim).cpu()), (dt, shape, dim)
            cases += 1
    b = torch.rand(1, 512, generator=g) > 0.5
    assert torch.equal(b.cumsum(-1), b.to("mps").cumsum(-1).cpu())
    print(f"    mpscompile: integer cumsum on mps == cpu over {cases + 1} cases")


def test_a_module_on_mps_is_captured_replayed_and_answers_eagers_values():
    torch = _need()
    import torchnative.compile as C

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q = torch.nn.Linear(64, 64)
            self.k = torch.nn.Linear(64, 32)
            self.v = torch.nn.Linear(64, 32)

        def forward(self, x):
            b, l, _ = x.shape
            q = self.q(x).view(b, l, 4, 16).transpose(1, 2)
            k = self.k(x).view(b, l, 2, 16).transpose(1, 2)
            v = self.v(x).view(b, l, 2, 16).transpose(1, 2)
            keep = torch.ones(l, l, dtype=torch.bool, device=x.device).tril()[None, None]
            o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=keep, enable_gqa=True)
            return o.transpose(1, 2).reshape(b, l, 64)

    torch.manual_seed(0)
    ref = Block().eval().to("mps")
    m = Block().eval().to("mps")
    m.load_state_dict(ref.state_dict())
    C.attach_to_module(m, backend="replay")
    C.replay_stats(reset=True)
    x = torch.randn(1, 24, 64, device="mps")
    with torch.no_grad():
        want = ref(x).cpu()
        outs = [m(x).cpu() for _ in range(3)]
    stats = C.replay_stats()
    assert stats["captured"] == 1 and stats["replayed"] == 2 and stats["refused"] == 0, stats
    for got in outs:
        assert (got - want).abs().max().item() < 1e-5, (got - want).abs().max().item()
    print(f"    mpscompile: an mps attention block captured once, replayed twice, within 1e-5 of eager ({stats})")


def test_rms_norm_rope_and_silu_mul_are_fused_on_mps_and_agree():
    torch = _need()
    import torchnative.compile as C

    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(64) * 0.1 + 1)
            self.q = torch.nn.Linear(64, 64)
            self.g = torch.nn.Linear(64, 96)
            self.u = torch.nn.Linear(64, 96)

        def forward(self, x, cos, sin):
            v = x.pow(2).mean(-1, keepdim=True)
            h = self.w * (x * torch.rsqrt(v + 1e-5))
            q = self.q(h).view(1, -1, 4, 16).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            return q.transpose(1, 2).reshape(1, -1, 64), torch.nn.functional.silu(self.g(h)) * self.u(h)

    torch.manual_seed(1)
    ref = Block().eval().to("mps")
    m = Block().eval().to("mps")
    m.load_state_dict(ref.state_dict())
    C.attach_to_module(m, backend="replay")
    x = torch.randn(1, 21, 64, device="mps")
    ang = torch.randn(1, 1, 21, 8)
    cos, sin = torch.cat((ang.cos(), ang.cos()), -1).to("mps"), torch.cat((ang.sin(), ang.sin()), -1).to("mps")
    with torch.no_grad():
        want = [t.cpu() for t in ref(x, cos, sin)]
        m(x, cos, sin)
        torch._C._capture_replay_counters(True)
        got = [t.cpu() for t in m(x, cos, sin)]
    n = torch._C._capture_replay_counters(True)
    assert n["fused_rms_norm"] == 1 and n["fused_rope"] == 1 and n["fused_silu_mul"] == 1, n
    assert n["fused_fallbacks"] == 0, n["fallback_reasons"]
    worst = max((a - b).abs().max().item() for a, b in zip(got, want))
    assert worst < 2e-5, worst
    print(f"    mpscompile: rms_norm, rope, silu_mul fused on mps, max |diff| {worst:.2e}")


def test_attention_read_as_transpose_contiguous_is_written_that_way_and_agrees():
    """#536: a replayed prefill attention whose result is read only as
    `transpose(1, 2).contiguous()` writes `[b, l, h, d]` itself, so the copy
    has nothing to do; the values are eager's and the result is contiguous."""
    torch = _need()
    import torchnative.compile as C

    class Attn(torch.nn.Module):
        def forward(self, q, k, v):
            o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            return o.transpose(1, 2).contiguous()

    m = Attn()
    C.attach_to_module(m, backend="replay")
    torch.manual_seed(3)
    q, k, v = (torch.randn(1, 4, 33, 64, device="mps") for _ in range(3))
    with torch.no_grad():
        want = Attn()(q, k, v).cpu()
        outs = [m(q, k, v) for _ in range(3)]
    for got in outs:
        assert got.is_contiguous() and tuple(got.shape) == (1, 33, 4, 64), (got.shape, got.stride())
        assert (got.cpu() - want).abs().max().item() < 1e-5
    print("    mpscompile: attention read as transpose().contiguous() replays equal and contiguous")


def test_an_mps_tensors_storage_is_a_handle_with_its_identity():
    torch = _need()
    x = torch.randn(4, 6, device="mps")
    s, sv = x.untyped_storage(), x[1:].untyped_storage()
    assert s.nbytes() == 4 * 6 * 4, s.nbytes()
    from torch.multiprocessing.reductions import StorageWeakRef
    assert StorageWeakRef(s) == StorageWeakRef(sv)
    assert StorageWeakRef(s) != StorageWeakRef(torch.randn(4, 6, device="mps").untyped_storage())
    print("    mpscompile: mps untyped_storage is a sized handle a view shares")


def test_a_model_on_mps_is_compiled_in_the_background_and_every_step_has_a_graph():
    """#712: the compile's own prompts are made where the model is, and the cache keeps the type
    the graphs were made for."""
    torch = _need()
    try:
        from transformers import Qwen3Config, Qwen3ForCausalLM
    except ImportError:
        raise _skip.Skip("no transformers here")
    import torchnative.compile as compile
    import torchnative.quant as quant

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, max_position_embeddings=4096)).eval()
    quant.quantize_(model, format="q4_0")
    model = model.to("mps")
    quick = compile.in_background(model)
    background = quick.torchnative_compile["background"]
    try:
        assert background.wait(300) and background.error is None, background.error
        ids = (torch.arange(40)[None] * 7 % 512).to("mps")
        for room in (None, 256):
            cache = {} if room is None else {"past_key_values": compile.static_cache(model.config, room)}
            call = dict(attention_mask=torch.ones_like(ids), max_new_tokens=12, min_new_tokens=12, do_sample=False, pad_token_id=0)
            with torch.no_grad():
                wanted = model.generate(ids, **call)
                before = dict(background.engine.stats)
                got = quick.generate(ids, **call, **cache)
            after = background.engine.stats
            assert got.tolist() == wanted.tolist(), room
            assert after["hit"] - before["hit"] == 12 and after.get("missed", 0) == before.get("missed", 0), (room, before, after)
    finally:
        background.stop()
    print("    mpscompile: a model on mps answers from its background graphs, step by step")


def test_index_copy_on_mps_writes_the_slices_and_copies_nothing_else():
    """A static key cache takes each token with `index_copy_` (#712). The receiver was copied as a whole, twice."""
    torch = _need()
    for dtype in (torch.float32, torch.float16):
        for shape, dim, at in (((1, 4, 64, 8), 2, [5]), ((1, 4, 64, 8), 2, [60, 3, 61]), ((7, 5), 0, [6, 0]), ((7, 5), -1, [4])):
            start = torch.arange(float(torch.Size(shape).numel())).reshape(shape).to(dtype)
            rows = list(shape)
            rows[dim] = len(at)
            source = -1 - torch.arange(float(torch.Size(rows).numel())).reshape(rows).to(dtype)
            index, wanted = torch.tensor(at), start.clone()
            wanted.index_copy_(dim, index, source)
            cache, index, source = start.to("mps"), index.to("mps"), source.to("mps")
            alias = cache.view(-1)
            before = torch._C._metal_counters()
            assert cache.index_copy_(dim, index, source) is cache
            after = torch._C._metal_counters()
            assert after["blit_encoders"] == before["blit_encoders"], (shape, at, "the receiver was copied")
            assert torch.equal(cache.cpu(), wanted) and torch.equal(alias.cpu(), wanted.view(-1)), (dtype, shape, at)
    # A part of a larger tensor, a receiver that is not in one piece, and a source out of the receiver.
    whole = torch.arange(24.0).reshape(4, 6)
    for take in (lambda t: t[1:3], lambda t: t[:, 1:4], lambda t: t.t()):
        here, there = whole.clone(), whole.to("mps")
        for t in (here, there):
            part = take(t)
            part.index_copy_(0, torch.tensor([1], device=t.device), part[:1])
        assert torch.equal(here, there.cpu())


def test_a_step_s_boolean_mask_reaches_attention_as_it_is_and_agrees_with_the_cpu():
    """A static cache has a key for all there is room for. A step gave attention the additive mask, and
    the kernel for it reads every key: half the GPU's time of a token (#712)."""
    torch = _need()
    attend = torch.nn.functional.scaled_dot_product_attention
    torch.manual_seed(0)

    def two_layers(q, k, v, keep):
        return attend(q, k, v, attn_mask=keep) + attend(q * 0.5, k, v, attn_mask=keep)

    for batch, kv, d, room, rows in ((1, 4, 32, 200, 1), (1, 2, 64, 1024, 1), (2, 2, 64, 200, 1), (1, 4, 48, 200, 1), (1, 4, 32, 200, 3)):
        q, k, v = (torch.randn(batch, h, n, d) for h, n in ((4, rows), (kv, room), (kv, room)))
        # The first sequence holds 70 keys, the second 70 with 9 of padding before them, per head a hole.
        keep = torch.zeros(batch, 4, rows, room, dtype=torch.bool)
        for b in range(batch):
            keep[b, :, :, 9 * b:70] = True
        for name, mask in (("shared", keep[:, :1]), ("by head", torch.cat([keep[:, :3], keep[:, 3:] & (torch.arange(room) != 20)], 1)),
                           ("nothing", keep[:, :1] & False)):
            args = [t.to("mps") for t in (q, k.repeat_interleave(4 // kv, 1), v.repeat_interleave(4 // kv, 1), mask)]
            with torch.no_grad():
                want = two_layers(q, k.repeat_interleave(4 // kv, 1), v.repeat_interleave(4 // kv, 1), mask)
                torch._C._capture_begin(args, in_place=True)
                trace = torch._C._capture_end([two_layers(*args)])
                torch._C._capture_replay_counters(reset=True)
                before = torch._C._metal_counters()["compute_encoders"]
                (have,) = trace.replay(args)
                after = torch._C._metal_counters()["compute_encoders"]
            assert torch._C._capture_replay_counters()["narrow_masks"] == (rows == 1), (name, rows)
            # A product, two attentions and a sum; a second sequence's mask is made dense first.
            # A head of 48 has no kernel for one row and gets the additive mask.
            assert rows > 1 or d == 48 or after - before <= 4 + 2 * (batch > 1), (name, batch, after - before)
            have = have.cpu()
            assert torch.equal(have.isnan(), want.isnan()), (name, batch, d, rows)
            if name != "nothing":
                assert (have - want).abs().max().item() < 2e-5, (name, batch, d, rows)


def test_a_small_result_is_written_in_place_without_a_blit():
    """A static cache counts its tokens with `add_(1)`; the blit ended the encoder in every layer (#712)."""
    torch = _need()
    for dtype in (torch.int64, torch.float32, torch.float16, torch.bool):
        whole = (torch.arange(12) % 5).to(dtype)
        here, there = whole.clone(), whole.to("mps")
        before = torch._C._metal_counters()["blit_encoders"]
        for t in (here, there):
            t[3:4].copy_(t[7:8] if dtype == torch.bool else t[7:8] * 2)
            if dtype != torch.bool:
                t[5:9].add_(1)
        after = torch._C._metal_counters()["blit_encoders"]
        assert after - before <= 1, (dtype, after - before)  # a source of the same storage is copied first
        assert torch.equal(here, there.cpu()), dtype


def test_an_index_outside_its_dimension_writes_nothing_and_raises_at_the_next_wait():
    """#716: the kernels wrote and read past the buffer's rows, without a word."""
    torch = _need()

    def raises(read):
        try:
            read()
        except IndexError as e:
            return "index out of range on mps" in str(e)
        return False

    def part(dim, start, length):
        return tuple(slice(start, start + length) if d == dim % 3 else slice(None) for d in range(3))

    for dtype in (torch.float32, torch.float16, torch.int64, torch.bool):
        whole = (torch.arange(60) % 7).reshape(5, 4, 3).to(dtype)
        for dim in (0, 1, -1):
            n = whole.shape[dim]
            for at in ([n - 1, 0], [n], [1, -1], [2**40]):
                good = [i for i in range(len(at)) if 0 <= at[i] < n]
                source = whole[part(dim, 0, len(at))].clone().logical_not().to(dtype)
                want = whole.clone()
                if good:
                    want.index_copy_(dim, torch.tensor([at[i] for i in good]), source.index_select(dim, torch.tensor(good)))
                # The middle of a larger buffer, so that a write past the rows would show.
                big = torch.zeros(3, *whole.shape, dtype=dtype).to("mps")
                big[1].copy_(whole.to("mps"))
                args = (dim, torch.tensor(at, device="mps"), source.to("mps"))
                fresh = big[1].index_copy(*args)
                big[1].index_copy_(*args)
                picked = None if dtype == torch.bool else big[1].index_select(dim, args[1])  # Metal has no kernel for bool
                assert raises(big.cpu) == (len(good) < len(at)), (dtype, dim, at)
                here = big.cpu()  # the flag is read once
                assert torch.equal(here[1], want) and not here[0].any() and not here[2].any(), (dtype, dim, at)
                assert torch.equal(fresh.cpu(), want), (dtype, dim, at)
                rows = torch.zeros_like(source)
                for i in good:
                    rows[part(dim, i, 1)] = want[part(dim, at[i], 1)]
                assert picked is None or torch.equal(picked.cpu(), rows), (dtype, dim, at)
    table = torch.arange(12.0).reshape(4, 3).to("mps")
    for ids, bad in (([[3, 0]], False), ([[3, 4]], True), ([[-1]], True)):
        out = torch.nn.functional.embedding(torch.tensor(ids, device="mps"), table)
        assert raises(out.tolist) == bad, ids
    torch._C._shim_metal_synchronize()


def test_a_step_reads_the_gpu_once_and_the_answers_stay_the_same():
    """Between two steps the GPU waited for the mask, the stop test and three small reads: 3 of 14 ms a token (#724).
    `generate` of a model compiled in the background keeps them on the CPU, where the caller cannot notice."""
    torch = _need()
    try:
        from transformers import LogitsProcessor, LogitsProcessorList, Qwen3Config, Qwen3ForCausalLM
    except ImportError:
        raise _skip.Skip("no transformers here")
    import torchnative.compile as compile
    import torchnative.quant as quant

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, max_position_embeddings=4096)).eval()
    quant.quantize_(model, format="q4_0")
    model = model.to("mps")
    quick = compile.in_background(model)
    background = quick.torchnative_compile["background"]
    reads, seen = [], set()

    class Count:
        def put(self, value):
            reads.append(torch._C._metal_counters()["host_downloads"])

        def end(self):
            pass

    class Note(LogitsProcessor):
        def __call__(self, ids, scores):
            seen.update((ids.device.type, scores.device.type))
            return scores

    try:
        assert background.wait(300) and background.error is None, background.error
        ids = (torch.arange(40)[None] * 7 % 512).to("mps")
        call = dict(max_new_tokens=12, do_sample=False, pad_token_id=0, eos_token_id=[510, 511])
        with torch.no_grad():
            wanted = model.generate(ids, attention_mask=torch.ones_like(ids), **call)
            cache = compile.static_cache(model.config, 256)
            before = dict(background.engine.stats)
            got = quick.generate(ids, attention_mask=torch.ones_like(ids), past_key_values=cache,
                                 streamer=Count(), **call)
            assert got.device.type == "mps" and got.tolist() == wanted.tolist()
            steps = [b - a for a, b in zip(reads[1:], reads[2:])]
            assert steps and max(steps) == 1, steps  # the scores
            # A second turn on the cache, one after tokens were taken back, and ids that are on the CPU.
            more = torch.cat([got, ids[:, :9]], -1)
            wanted = model.generate(more, attention_mask=torch.ones_like(more), **call).tolist()
            assert quick.generate(more, attention_mask=torch.ones_like(more), past_key_values=cache, **call).tolist() == wanted
            cache.crop(-(cache.get_seq_length().item() - ids.shape[1]))
            assert quick.generate(more, attention_mask=torch.ones_like(more), past_key_values=cache, **call).tolist() == wanted
            here = more.cpu()
            out = quick.generate(here, attention_mask=torch.ones_like(here), past_key_values=compile.static_cache(model.config, 256), **call)
            assert out.device.type == "cpu" and out.tolist() == wanted
            after = background.engine.stats
            assert after.get("missed", 0) == before.get("missed", 0) and after["hit"] - before["hit"] == 48, (before, after)
            # The caller's own code gets what it got before. Sampling works, and a seed repeats it.
            room = lambda: compile.static_cache(model.config, 256)  # noqa: E731
            own = quick.generate(ids, attention_mask=torch.ones_like(ids), past_key_values=room(),
                                 logits_processor=LogitsProcessorList([Note()]), **call)
            assert own.tolist() == got.tolist() and seen == {"mps"}, seen
            texts = []
            for x, seed in ((ids, 3), (ids, 3), (ids.cpu(), 3), (ids, 4)):
                torch.manual_seed(seed)
                texts.append(quick.generate(x, attention_mask=torch.ones_like(x), past_key_values=room(),
                                            **{**call, "do_sample": True}).tolist())
            assert texts[0] == texts[1] == texts[2] != texts[3]
            # Asked for more than the ids, `generate` runs where they are, as before.
            full = quick.generate(ids, attention_mask=torch.ones_like(ids), past_key_values=compile.static_cache(model.config, 256),
                                  return_dict_in_generate=True, output_scores=True, **call)
            assert full.sequences.tolist() == got.tolist() and full.scores[0].device.type == "mps"
    finally:
        background.stop()


def test_one_row_over_float16_keys_and_values_is_one_kernel_and_exact():
    """A graph that widens a float16 cache for the attention of one row reads it as it is (#726)."""
    torch = _need()
    import torchnative.compile as compile

    attend, wide = torch.nn.functional.scaled_dot_product_attention, lambda x: x.to(torch.float32)

    def plain(q, k, v, mask):
        return attend(q, wide(k), wide(v), attn_mask=mask)

    def grouped(q, k, v, mask):
        twice = lambda x: wide(x)[:, :, None].expand(1, 2, 2, *x.shape[2:]).reshape(1, 4, *x.shape[2:])
        return attend(q, twice(k), twice(v), attn_mask=mask)

    worst = 0.0
    for call, heads in ((plain, 4), (grouped, 2)):
        for width in (32, 64, 96, 128, 256, 512):
            torch.manual_seed(width)
            q = torch.randn(1, 4, 1, width)
            k, v = (torch.randn(1, heads, 300, width).to(torch.float16) for _ in range(2))
            at = torch.arange(300)
            mask = ((at % 7 != 3) & (at < 211))[None, None, None]
            keys, values = (x.double().repeat_interleave(4 // heads, 1) for x in (k, v))
            weights = (q.double() @ keys.transpose(-1, -2) / width**0.5).masked_fill(~mask, -float("inf")).softmax(-1)
            given = [x.to("mps") for x in (q, k, v, mask)]
            quick = compile.compile(call, backend="replay")
            with torch.no_grad():
                quick(*given)  # records
                before = torch._C._metal_counters()["compute_encoders"]
                got = quick(*given)
            kernels = torch._C._metal_counters()["compute_encoders"] - before
            assert kernels == 1, (call.__name__, width, kernels)
            worst = max(worst, float((got.cpu().double() - weights @ values).abs().max()))
    print(f"    mpscompile: one row over float16, 12 shapes, max |diff| to float64 {worst:.1e}")
    assert worst < 1e-6, worst


def test_a_float16_cache_is_read_as_it_is_and_the_logits_agree():
    """Attention reads the whole cache for each token; in float16 that is half the bytes."""
    torch = _need()
    try:
        from transformers import Qwen3Config, Qwen3ForCausalLM
    except ImportError:
        raise _skip.Skip("no transformers here")
    import torchnative.compile as compile

    def talk(model, dtype):
        """The logits of a prompt and of single tokens after it, the kernels of the last token, and the cache."""
        ids, got = (torch.arange(45)[None] * 7 % 96).to("mps"), []
        cache = compile.static_cache(model.config, 64, dtype=dtype)
        with torch.no_grad():
            for start, end in [(0, 40), *((k, k + 1) for k in range(40, 45))]:
                int(ids[0, 0])
                before = torch._C._metal_counters()["compute_encoders"]
                out = model(ids[:, start:end], past_key_values=cache, use_cache=True).logits
                kernels = torch._C._metal_counters()["compute_encoders"] - before
                got.append(out.cpu())
        return torch.cat(got, 1), kernels, cache

    layers = 2
    for width in (64, 256):
        torch.manual_seed(3)
        config = Qwen3Config(vocab_size=96, hidden_size=128, intermediate_size=256, num_hidden_layers=layers, head_dim=width,
                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
        config._attn_implementation = "sdpa"
        model = Qwen3ForCausalLM(config).eval().to("mps")
        want = talk(model, torch.float16)[0]
        quick, kernels = compile.attach_to_module(model, backend="replay"), {}
        for dtype in (torch.float32, torch.float16):
            talk(quick, dtype)  # records
            torch._C._capture_replay_counters(True)
            got, kernels[dtype], cache = talk(quick, dtype)
            assert torch._C._capture_replay_counters(True)["gqa_sdpa"] == 6 * layers
            assert cache.layers[0].keys.dtype == dtype and cache.layers[0].keys.device.type == "mps"
        worst = float((got - want).abs().max())
        print(f"    mpscompile: float16 cache, head {width}: max |diff| {worst:.2e} of {float(want.abs().max()):.1f}, kernels {kernels}")
        # The uncompiled layers differ in the last bits, and a stored number may then round the other way.
        assert worst < 2e-4, (width, worst)


def test_the_cache_is_float32_on_mps_unless_asked_and_the_graphs_fit():
    """A gain of float16 has not been measured there (#726)."""
    torch = _need()
    try:
        from transformers import Qwen3Config, Qwen3ForCausalLM
    except ImportError:
        raise _skip.Skip("no transformers here")
    import os
    import torchnative.compile as compile

    torch.manual_seed(3)
    config = Qwen3Config(vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2, head_dim=32,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    model = Qwen3ForCausalLM(config).eval().to("mps")
    ids = (torch.arange(20)[None] * 7 % 96).to("mps")
    before = os.environ.pop("TORCHNATIVE_KV_FLOAT16", None)
    try:
        for asked, dtype, want in ((None, None, torch.float32), ("0", None, torch.float32),
                                   ("1", None, torch.float16), (None, torch.float16, torch.float16)):
            os.environ.pop("TORCHNATIVE_KV_FLOAT16", None)
            if asked:
                os.environ["TORCHNATIVE_KV_FLOAT16"] = asked
            with torch.no_grad():
                cache = compile.static_cache(config, 64, dtype=dtype)
                model(ids, past_key_values=cache)
                assert cache.layers[0].keys.dtype == want, (asked, dtype, cache.layers[0].keys.dtype)
                if dtype is not None:
                    continue
                quick = compile.in_background(model)
                made = quick.torchnative_compile["background"]
                assert made.wait(200), made.error
                cache = compile.static_cache(config, 64)
                torch._C._capture_replay_counters(True)
                quick.generate(ids, past_key_values=cache, max_new_tokens=6, do_sample=False, pad_token_id=0)
                assert cache.layers[0].keys.dtype == want, (asked, cache.layers[0].keys.dtype)
                assert len(made.sets) == 1, (asked, made.sets.keys())
                assert torch._C._capture_replay_counters(True)["gqa_sdpa"] >= 2 * 5, asked
    finally:
        os.environ.pop("TORCHNATIVE_KV_FLOAT16", None)
        if before is not None:
            os.environ["TORCHNATIVE_KV_FLOAT16"] = before


def _main():
    items = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    failures = _skip.run_tests(items, suite="test_mpscompile")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
