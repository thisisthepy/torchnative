# `torchnative.transformers`: the `Auto*` family, keeping transformers' names

<!-- DOCWATCH: symbol-in-file torchnative/python/torchnative/transformers/__init__.py covered present -->
<!-- DOCWATCH: symbol-in-file torchnative/python/torchnative/transformers/__init__.py ShadowedAutoClassWarning present -->
<!-- DOCWATCH: symbol-in-file torchnative/python/torchnative/transformers/__init__.py UnsupportedArgument present -->
<!-- DOCWATCH: symbol-in-file torchnative/python/torchnative/transformers/__init__.py _refuse_unsupported present -->
<!-- DOCWATCH: symbol-in-file torchnative/python/torchnative/transformers/__init__.py _auto_classes present -->
<!-- DOCWATCH: symbol-in-file tests/api/test_tntransformers.py test_the_family_is_enumerated_not_hand_listed present -->
<!-- DOCWATCH: symbol-in-file tests/api/test_tntransformers.py test_from_config_returns_a_real_nn_module_that_backprops present -->
<!-- DOCWATCH: symbol-in-file tests/api/test_tntransformers.py test_export_refuses_by_name present -->
<!-- DOCWATCH: symbol-in-file tests/api/test_tntransformers.py test_load_in_4bit_refuses_by_name present -->
<!-- DOCWATCH: symbol-in-file tests/api/test_tntransformers.py test_the_refusals_come_before_any_resolution present -->
<!-- DOCWATCH: symbol-in-file tests/api/test_tntransformers.py test_the_reverse_order_is_not_detected_and_this_measures_that present -->

## 0. The diff this API exists to be

    - from transformers import AutoModelForCausalLM
    + from torchnative.transformers import AutoModelForCausalLM
    + from torchnative import device

      model = AutoModelForCausalLM.from_pretrained("google/gemma-3-4b-it")
      model(**batch, labels=labels).loss.backward()   # a real nn.Module
      model.to(device.npu)                            # recompiles for the accelerator

One line. The class keeps transformers' own name and the module path
disambiguates. `optimum` prefixes its classes (`OVModelForCausalLM`) because
`optimum.intel` hosts several backends in one namespace; that pressure does not
exist here. §4 is the cost of that choice, stated plainly.

## 1. What is subclassed, and why that is the whole value

`AutoModelForCausalLM` and its siblings are **factories, not `nn.Module`s**.
`_BaseAutoModelClass.__init__` raises:

    OSError: AutoModelForCausalLM is designed to be instantiated using the
    `AutoModelForCausalLM.from_pretrained(...)` or `.from_config(config)` methods.

So subclassing does not subclass a model. What is inherited is the
**config-to-architecture dispatch**: `_model_mapping`, `from_config`, and
`from_pretrained`'s checkpoint resolution, which is the entire value of
`Auto*`. `test_what_is_inherited_is_the_config_to_architecture_dispatch`
asserts `_model_mapping` is upstream's object, not a copy.

## 2. The family is enumerated, not hand-listed

`_auto_classes()` walks `transformers.models.auto.modeling_auto` and takes every
public name bound to a `_BaseAutoModelClass` subclass. On the pinned
transformers (5.15.1) that is **49 classes**, and `covered()` returns all 49,
`AutoModel`, `AutoModelForCausalLM`, `AutoModelForSeq2SeqLM`,
`AutoModelForSequenceClassification`, `AutoBackbone`, and the other 44.

A hand-written list is the AGENTS.md §17.4 trap: it answers "which did the author
think of", not "which exist". `test_the_family_is_enumerated_not_hand_listed`
computes the population independently in the test and requires equality, so a
transformers release that adds a class is covered without an edit here, and a
regression to a hand-list fails (§6, N10).

Access is through PEP 562 `__getattr__` with a cache, which is also what makes
the shadow check in §4 possible.

## 3. `from_pretrained` returns the real model

Not a wrapper. `optimum` wraps the model in an inference object, which is why it
cannot backprop; it has no choice, because it runs on somebody else's `torch`.
**This project ships its own `torch`**, so the model that trains and the model
that runs on an accelerator stay one `nn.Module`.

Measured, on the shim, through `from_config` (no download; it exercises the same
inherited dispatch):

| | |
|---|---|
| returned class | `transformers.models.gpt2.modeling_gpt2.GPT2LMHeadModel` |
| `isinstance(model, nn.Module)` | `True` |
| class's `__module__` | `transformers.models.…`, **not** `torchnative.…` |
| `loss.backward()` | **16 of 16** parameters received a gradient |
| `model.to(torchnative.device.cpu) is model` | `True` |

`test_from_config_returns_a_real_nn_module_that_backprops` checks both halves:
that the class comes from `transformers.models.*` (a wrapper would not) and that
backward populates every gradient (a wrapper could not).

## 4. The shadowing hazard: one direction is caught, one is not

Because the class name is identical to transformers', a module importing both
silently keeps whichever came last. `__module__` distinguishes them in a
traceback but **not while reading the source**.

**Caught: transformers first, torchnative second:**

    from transformers import AutoModelForCausalLM
    from torchnative.transformers import AutoModelForCausalLM   # ShadowedAutoClassWarning

Attribute access goes through this module's `__getattr__`, which inspects the
importing frame's globals; if the name is already bound to the transformers
counterpart it warns, naming both and suggesting `import torchnative.transformers
as tnt`. `test_shadowing_is_detected_when_transformers_was_imported_first`
holds it; `test_no_warning_when_there_is_nothing_to_shadow` keeps it from
becoming noise.

**Not caught: torchnative first, transformers second:**

    from torchnative.transformers import AutoModelForCausalLM
    from transformers import AutoModelForCausalLM   # silent

Nothing of ours runs: CPython's import machinery rebinds the global directly.
Closing it would need an audit hook or a module-globals proxy, neither of which
is cheap, and neither was done.

This hole is **measured rather than described**.
`test_the_reverse_order_is_not_detected_and_this_measures_that` asserts the name
ends up bound to transformers' class and that no warning fires, so if a later
round closes the hole, that test goes red and the round updates this section,
rather than the hole quietly outliving its documentation.

**The unambiguous spelling, either way, is the module import:**

    import torchnative.transformers as tnt
    model = tnt.AutoModelForCausalLM.from_pretrained(...)

## 5. `export=` and `load_in_4bit=` refuse by name

Both appear in the README example. **Neither is implemented, and both refuse.**
AGENTS.md §18: a promised refusal that does not happen is worse than no refusal,
and an argument accepted and dropped is the worst outcome available, the caller
would believe something untrue and have nothing to check.

`_refuse_unsupported` runs **before** the delegation, on `from_pretrained` and
`from_config`, for **all 49 classes**:

| argument | refusal |
|---|---|
| `export=` | Not implemented. It would mean "lower this checkpoint to an accelerator graph while loading it". The capture layer it needs exists (`torchnative.export.decompose` / `refold`); the step that turns a captured graph into a module leaf does not. **This row used to call that "the same wall `model.to(torchnative.device.npu)` reports", and that is no longer true**: on the `openvino` backend `to(npu)` lowers eligible `torch.nn.Linear` leaves in place and returns the same `nn.Module`. That is leaf replacement on an eager module rather than a captured graph, and it is what to reach for instead; `coreml` and `qnn` still refuse by name ([`../devices/DEVICE_NS.md`](../devices/DEVICE_NS.md) §5.5). |
| `load_in_4bit=` | Not implemented. There is no 4-bit path: candle-core 0.11's `DType` has no `I8`, so the storage does not exist ([`../graph/QUANT.md`](../graph/QUANT.md) §2.1). The refusal names what *does* work, `torchnative.quant.quantize_(model, format="q8_0")`, or `torchnative.quant.TorchnativeConfig`. |

`test_the_refusals_come_before_any_resolution` passes a model id that does not
exist: if the check were placed after resolution began, the error would be an
HTTP or repository error instead of ours, and the test would go red.
`test_every_covered_class_refuses_the_unsupported_arguments` runs both arguments
against all 49.

## 6. Nullification

| # | nullification | caught by |
|---|---|---|
| N8 | `export=` accepted and silently dropped | `test_export_refuses_by_name`, `test_the_refusals_come_before_any_resolution` |
| N9 | `load_in_4bit=` accepted and silently dropped | `test_load_in_4bit_refuses_by_name`, and the family-wide test |
| N10 | the family hand-listed to four classes | `test_the_family_is_enumerated_not_hand_listed` |
| N12 | the shadow warning never fires | `test_shadowing_is_detected_when_transformers_was_imported_first` |
| N15 | `__getattr__` hands back transformers' class instead of our subclass | `test_the_four_named_in_the_readme_are_present_and_subclass_upstream` |
| N17 | `from_config` skips the refusal check | **initially NOT caught**, every refusal test went through `from_pretrained`, so a refusal on one of the two inherited entry points was enough to pass. Closed by `test_from_config_refuses_the_unsupported_arguments_too`. |

## 7. What this round did not verify

* **No checkpoint was downloaded.** Everything model-shaped went through
  `from_config` with a tiny GPT-2 config. `from_pretrained` is exercised only on
  its refusal path. The inherited dispatch is the same code, but "a real
  checkpoint loads and generates" is **not** claimed here.
* **`to(torchnative.device.npu)` on one of these models refuses**, so no
  transformer has been compiled for or executed on any NPU through this API.
* **Only the pinned transformers 5.15.1 was enumerated.** The enumeration is
  computed rather than fixed, so a different version is covered by construction,
  but no other version was run.

## 8. `device_map`: one model across devices in one process (issue #531)

    model = AutoModelForCausalLM.from_pretrained(path, device_map="auto")
    model = AutoModelForCausalLM.from_pretrained(path, device_map="auto", max_memory={"mps": 2 << 30})
    model = AutoModelForCausalLM.from_pretrained(
        path, device_map={"": "cpu", "model.layers.12": "mps", "model.layers.13": "mps", "model.norm": "mps"})
    from torchnative.transformers import dispatch_model, infer_device_map   # on a loaded model

Upstream's `device_map` needs `accelerate`, which is not a dependency, so
`from_pretrained` loads on the host and then calls
`torchnative.transformers.dispatch_model`, implemented in
`torchnative/transformers/device_map.py`. The argument is `"auto"`, a device
(`"cpu"`, `"mps"`, `"cuda:0"`: the whole model), or a dict of module-name prefix
to device (longest prefix wins, `""` is the default, a list such as
`model.layers` covers each of its layers). `"auto"` fills the first
accelerator (cuda, then mps, then npu) in module order up to `max_memory[dev]`
(default 0.8 of what the device reports; the npu has no probe, so it needs
`max_memory`) and puts the rest on `cpu`; embedding and head that are one tied
tensor stay together.
A mixture of experts does not go to mps by itself, where it is slower than on
`cpu` (issue #685): name mps in `max_memory`, give a device, or ask for expert
tiers.

Each placement unit (the shallowest module whose tensors share a device) gets a
forward pre-hook that moves its tensor arguments to its device, so activations,
masks and `position_embeddings` cross at the boundary; the root gets a forward
hook that returns the output on `model.device`. The KV cache layer is created
from the first key tensor it receives, so it lives with its attention layer. The
resolved map is `model.torchnative_device_map`.

Refused by name (`DeviceMapRefused`): other upstream strings (`"balanced"`,
`"sequential"`), a key that matches nothing, a parameter no key covers, tied
parameters on two devices, an unavailable device. Not built: disk offload,
on-demand loading of cold experts from disk, quantised linears across devices.

Verified in `tests/models/test_device_map.py`: tiny Qwen3 cpu-only hooks, the
`from_pretrained` route, the resolver and `"auto"` budget (CI, cpu), and a cpu+mps
split whose greedy tokens equal the all-cpu run (skipped without mps).

### 8.1 MoE expert tiers (issue #531, stage 2)

**Not on MPS yet (issue #685).** A small Mixtral and a small Qwen3-MoE do not generate there: the router's `topk`, and `one_hot`
after it, have no GPU kernel here and are refused, with tiers or without. What this section
says about MPS was measured on upstream's torch only. The CPU, with the disk tier, works.

    model = AutoModelForCausalLM.from_pretrained(path, device_map="auto", hot_experts=4)
    model = AutoModelForCausalLM.from_pretrained(
        path, device_map={"": "cpu", "model.layers": "mps"},
        expert_map={"model.layers.1.mlp.experts": [0, 5]}, cold_device="cpu", overlap=True)
    counts = torchnative.transformers.expert_hotness(model, input_ids)    # router counts
    model = dispatch_model(model, device_map, hot_experts=4, hotness=counts)

`device_map` puts the decoder layers (attention, router, norms, shared experts)
on the accelerator; the expert tier then keeps the hot experts of each block
there and moves the cold ones to `cold_device` (host memory by default), where
they are computed. In the block forward the router and top-k run as upstream's,
rows are grouped per expert in ascending expert order, a cold expert's rows are
moved to the cold device, the expert MLP runs there, and the output rows return
before the routing-weight product and `index_add_`. At float32 on one device this
is bit-equal to upstream's eager expert loop, and cpu+mps greedy tokens equal the
all-cpu run.

* Units: the expert. Supported: the transformers `*Experts` classes that store
  `gate_up_proj` `(E, 2I, H)` and `down_proj` `(E, H, I)` as fused 3-D parameters
  (Qwen3-MoE, Qwen2-MoE, Mixtral, OLMoE, DeepSeek-V2/V3, GLM4-MoE and others in
  `expert_tiers.supported_experts_classes()`). A tiered module holds
  `hot_gate_up`, `hot_down` and `cold_gate_up`, `cold_down` instead; its
  `state_dict` is not the checkpoint layout, so save first. The result is
  `model.torchnative_expert_map` (`hot` and `cold` ids per experts module).
* Policy: `hot_experts=N` per block, `expert_budget=bytes` over all blocks, or an
  explicit `expert_map={experts_module_or_block: [ids]}` (blocks it does not name
  keep none hot). Order is `hotness=` (counts from `expert_hotness`, a calibration
  pass) or expert index. With `device_map="auto"`, only `hot_experts=N` is allowed
  and the accelerator budget counts the hot experts only, so more layers fit.
  `expert_map="auto"` leaves a block already on `cold_device` whole.
* `overlap=True` queues hot experts on the accelerator first and computes the
  cold ones meanwhile; same bits for `top_k` 2, a different per-token association
  for a larger `top_k`.
* Refused by name: an unknown experts class or a `ModuleList` of experts, a model
  without experts, an unknown name, an id out of range or repeated, both
  `expert_budget` and `hot_experts`, `expert_budget` or a dict with
  `device_map="auto"`, tiering twice, expert keywords without `device_map`.
* Disk tier: `cold_device="disk"` with `cold_cache_bytes=N`, e.g.
  `from_pretrained(path, device_map="cpu", hot_experts=4, cold_device="disk", cold_cache_bytes=2 << 30)`
  (with `dispatch_model` also pass `checkpoint=path`). Cold experts are not kept:
  an expert is read from the checkpoint's safetensors on first use (one tensor
  slice, not the file), computed on the host, and held in one LRU for the whole
  model bounded by `cold_cache_bytes`, evicting the least recently used expert; the
  budget must hold one expert. Per-expert tensors (`<experts>.<e>.gate_proj/up_proj/
  down_proj.weight`, or `w1/w3/w2`; what `save_pretrained` and hub checkpoints
  hold) and fused `gate_up_proj`/`down_proj` tensors are sliced; anything else (a
  missing expert, a wrong shape, a non-float dtype, a non-local checkpoint) is
  refused by name before the cold weights are dropped. Every block is tiered
  (hot on its device, the rest on disk), even a block on cpu. Weights are cast to
  the module dtype, so the math is the resident tier's. `model.torchnative_expert_cache.stats()`
  gives `loads`, `hits`, `evictions`, `bytes_read`, `resident_bytes`.
* Not built: prefetching the next layer's experts, lowering the peak host memory
  of the first load (the whole model is read once, then the cold weights are
  dropped), calibration inside `from_pretrained`.

Verified in `tests/models/test_expert_tiers.py` with a random-weight Qwen3-MoE
built from a config (8 experts, top-2): explicit map on cpu bit-equal logits and
tokens (CI), a wrong slot changes the logits, overlap tokens, the policies, the
auto budget, the refusals, calibration counts, and hot-mps / cold-cpu tokens equal
the reference (skipped while #685 is open). The disk tier is checked on the same checkpoint
with an LRU of 1, 2 and 24 experts: bit-equal logits, equal greedy tokens, evictions
and loads counted, LRU order, both checkpoint layouts, and the refusals.
