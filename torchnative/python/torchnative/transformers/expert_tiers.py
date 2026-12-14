"""MoE expert tiers on top of `device_map` (issue #531, stage 2).

    from torchnative.transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        path, device_map="auto", hot_experts=4)            # 4 experts per block on the accelerator
    model = AutoModelForCausalLM.from_pretrained(
        path, device_map={"": "cpu", "model.layers": "mps"},
        expert_map={"model.layers.1.mlp.experts": [0, 5]})  # explicit hot ids

`device_map` decides where each decoder layer runs (attention, router, norms,
shared experts and the layer's experts all follow it). This module then demotes
experts: for every MoE block whose layer is on an accelerator, the *hot* experts
stay in the layer's device memory and the *cold* experts are copied to
`cold_device` (host memory by default) and computed there. Per token batch the
block forward selects experts exactly as upstream does (router, top-k, one-hot
mask, ascending expert order); for a cold expert the rows routed to it are moved
to the cold device, the expert MLP runs there, and the output rows come back
before the routing-weight product and `index_add_`. The math and the order of
the combine are upstream's, so at float32 on one device the result is bit-equal
to the untiered model, and across cpu and mps greedy tokens equal the cpu run.

**Units.** The unit is the expert. The adapter table below names the transformers
classes that store experts as two fused 3-D parameters (`gate_up_proj`
`(E, 2*I, H)`, `down_proj` `(E, H, I)`) with the forward every one of them shares
(checked against the installed transformers). The instance is checked
structurally too (two 3-D parameters, `act_fn`, no bias, not transposed). A tiered
`Experts` module loses `gate_up_proj`/`down_proj` and gains `hot_gate_up`,
`hot_down` (accelerator) and `cold_gate_up`, `cold_down` (cold device); its
`state_dict` is no longer the checkpoint layout, so save before tiering.

**Choosing the hot set.** `expert_map` is `"auto"` or `{name: [ids]}` where `name`
is an `Experts` module or its parent block. `"auto"` takes `hot_experts=N` per
block, or `expert_budget=bytes` over all blocks (hottest first, then by expert
index across blocks round-robin). The order is the router counts of a calibration
pass, `expert_hotness(model, input_ids)`, passed as `hotness=`; with none it is
index order. With `device_map="auto"` the accelerator budget counts only the hot
experts of each block (`hot_experts=N`), so more layers fit; `expert_budget`
needs an explicit `device_map`.

**Overlap.** `overlap=True` enqueues the hot experts on the accelerator first,
then computes the cold ones on the cold device while the accelerator queue runs,
and adds the two partial sums. For `top_k` 2 the result is the same bits; for a
larger `top_k` the association of the per-token sum differs, so use it for speed
only.

**Refused by name** (`DeviceMapRefused`): an `Experts` class not in the table (and
experts stored as an `nn.ModuleList`), a model with no experts, an unknown
`expert_map` name, an expert id out of range or repeated, `hot_experts` and
`expert_budget` together, `expert_budget` with `device_map="auto"`, an unavailable
cold device, tiering a model twice.

**Disk tier** (`cold_device="disk"`, `cold_cache_bytes=N`). The cold experts are
not kept at all: after the model is loaded their weights are dropped, and an expert
is read from the checkpoint's safetensors on first use (a slice read of the one
tensor, `safe_open`/`get_slice`, never the whole file), computed on the host, and
kept in one LRU shared by every block, bounded by `cold_cache_bytes` (evicted least
recently used first; the budget must hold one expert). Two checkpoint layouts can be
sliced: per-expert tensors `<experts>.<e>.{gate_proj,up_proj,down_proj}.weight`
(or `w1`/`w3`/`w2`; what `save_pretrained` writes and what hub checkpoints hold;
`gate_up` is `cat([gate, up])`) and fused tensors `<experts>.gate_up_proj` /
`<experts>.down_proj` sliced on dim 0. Any other layout, a missing expert, a shape
that disagrees with the module, a quantised dtype, or a checkpoint that is not a
local safetensors directory is refused by name before anything is dropped. Weights
are cast to the module's dtype on load, so the math is the resident tier's.
`model.torchnative_expert_cache` has `stats()` (`loads`, `hits`, `evictions`,
`bytes_read`, `resident_bytes`). `from_pretrained` passes its own path; with
`dispatch_model` pass `checkpoint=`.

**Not done**: prefetching the next layer's experts, the peak host memory while the
model is first loaded (the full model is read once, then the cold weights are
dropped), calibration inside `from_pretrained`, and tiering a block whose
`Experts` module is itself split across devices by the `device_map`.
"""

import collections
import json
import os
import types

import torch
from torch import nn

from .device_map import DeviceMapRefused, _check_available, _norm_device

__all__ = ["tier_experts", "expert_hotness", "supported_experts_classes", "ExpertDiskCache"]

# Classes whose source forward is the shared fused-expert loop (compared with
# transformers 5.15.1's MixtralExperts.forward, text-equal).
_SUPPORTED = (
    "MixtralExperts", "Qwen2MoeExperts", "Qwen3MoeExperts", "Qwen3NextExperts", "Qwen3_5MoeExperts",
    "OlmoeExperts", "FlexOlmoExperts", "DeepseekV2Experts", "DeepseekV3Experts", "Glm4MoeExperts",
    "Dots1Experts", "Ernie4_5_MoeExperts", "GraniteMoeExperts", "HunYuanMoEV1Experts", "JambaExperts",
    "Lfm2MoeExperts", "MiniMaxM2Experts", "Mistral4Experts",
)


_PER_EXPERT_NAMES = (("gate_proj", "up_proj", "down_proj"), ("w1", "w3", "w2"))
_FLOATS = (torch.float32, torch.float16, torch.bfloat16, torch.float64)


class ExpertDiskCache:
    """LRU of cold experts read on demand from a checkpoint's safetensors files.

    One instance serves every experts module of a model; `get(name, e)` returns the
    `(gate_up, down)` weights of expert `e` of module `name` on the host, in the
    module's dtype, reading them on a miss and evicting least recently used experts
    until the resident bytes fit `budget`.
    """

    def __init__(self, checkpoint, budget):
        from safetensors import safe_open
        self._safe_open = safe_open
        self.root = str(checkpoint)
        self.budget = int(budget)
        self._weight_map = self._index()
        self._plans = {}
        self._files = {}
        self._lru = collections.OrderedDict()  # (name, e) -> (gu, dn, nbytes)
        self.resident_bytes = 0
        self.loads = self.hits = self.evictions = self.bytes_read = 0

    def _index(self):
        r = self.root
        if not os.path.isdir(r):
            raise DeviceMapRefused(
                f"cold_device=\"disk\" needs a local checkpoint directory, got {r!r}")
        idx = os.path.join(r, "model.safetensors.index.json")
        single = os.path.join(r, "model.safetensors")
        if os.path.isfile(idx):
            with open(idx) as f:
                return dict(json.load(f)["weight_map"])
        if os.path.isfile(single):
            with self._open(single) as f:
                return {k: "model.safetensors" for k in f.keys()}
        raise DeviceMapRefused(f"cold_device=\"disk\" needs safetensors in {r!r} "
                               f"(model.safetensors or model.safetensors.index.json); none found")

    def _open(self, path):
        return self._safe_open(path, framework="pt", device="cpu")

    def _handle(self, fname):
        if fname not in self._files:
            self._files[fname] = self._open(os.path.join(self.root, fname))
        return self._files[fname]

    def _slice(self, key):
        return self._handle(self._weight_map[key]).get_slice(key)

    def plan(self, name, mod, num_experts, gu_shape, dn_shape):
        """Find where `name`'s experts live in the checkpoint; refuse by name if they cannot be sliced."""
        parts = name.split(".")
        prefixes = [name] + [".".join(parts[i:]) for i in range(1, len(parts))] + ["model." + name]
        keys = self._weight_map
        for p in prefixes:
            if p + ".gate_up_proj" in keys and p + ".down_proj" in keys:
                gs, ds = self._slice(p + ".gate_up_proj").get_shape(), self._slice(p + ".down_proj").get_shape()
                if list(gs) != [num_experts, *gu_shape] or list(ds) != [num_experts, *dn_shape]:
                    raise DeviceMapRefused(
                        f"checkpoint tensors {p}.gate_up_proj {list(gs)} and {p}.down_proj {list(ds)} do not match "
                        f"experts module {name!r} ({num_experts} x {list(gu_shape)}, {num_experts} x {list(dn_shape)})")
                self._plans[name] = ("fused", p)
                self._check_dtype(name, self._slice(p + ".down_proj"))
                return
            for g, u, d in _PER_EXPERT_NAMES:
                want = [f"{p}.{e}.{n}.weight" for e in range(num_experts) for n in (g, u, d)]
                if want[0] in keys:
                    missing = [k for k in want if k not in keys]
                    if missing:
                        raise DeviceMapRefused(
                            f"checkpoint {self.root!r} lacks {len(missing)} expert tensors of {name!r}, "
                            f"first {missing[0]!r}; it cannot be sliced per expert")
                    i, h = gu_shape[0] // 2, gu_shape[1]
                    for k, shp in ((want[0], [i, h]), (want[1], [i, h]), (want[2], list(dn_shape))):
                        got = list(self._slice(k).get_shape())
                        if got != shp:
                            raise DeviceMapRefused(f"checkpoint tensor {k!r} has shape {got}, "
                                                   f"experts module {name!r} needs {shp}")
                    self._plans[name] = ("per_expert", p, (g, u, d))
                    self._check_dtype(name, self._slice(want[0]))
                    return
        raise DeviceMapRefused(
            f"experts module {name!r} ({type(mod).__name__}) is not in the checkpoint {self.root!r} as "
            f"per-expert tensors (<experts>.<e>.gate_proj/up_proj/down_proj.weight or w1/w3/w2) or as fused "
            f"gate_up_proj/down_proj; cold_device=\"disk\" cannot slice it")

    def _check_dtype(self, name, sl):
        dt = sl.get_dtype()
        if dt not in ("F32", "F16", "BF16", "F64"):
            raise DeviceMapRefused(f"checkpoint dtype {dt} of experts module {name!r} is not a float type; "
                                   f"cold_device=\"disk\" reads only float weights")

    def _read(self, name, e, dtype):
        kind, p, *rest = self._plans[name]
        if kind == "fused":
            gu = self._slice(p + ".gate_up_proj")[e:e + 1][0]
            dn = self._slice(p + ".down_proj")[e:e + 1][0]
        else:
            g, u, d = rest[0]
            gu = torch.cat([self._slice(f"{p}.{e}.{g}.weight")[:], self._slice(f"{p}.{e}.{u}.weight")[:]], dim=0)
            dn = self._slice(f"{p}.{e}.{d}.weight")[:]
        # Always copy into a fresh allocation: a slice read from safetensors can alias the file buffer at an
        # arbitrary byte offset, and BLAS (MKL on x86) picks its kernel and summation order by pointer
        # alignment, so an unaligned weight gives logits that differ in the last bits from the resident tier.
        return (torch.empty(gu.shape, dtype=dtype).copy_(gu), torch.empty(dn.shape, dtype=dtype).copy_(dn))

    def get(self, name, e, dtype):
        key = (name, e)
        hit = self._lru.get(key)
        if hit is not None:
            self._lru.move_to_end(key)
            self.hits += 1
            return hit[0], hit[1]
        gu, dn = self._read(name, e, dtype)
        nb = gu.numel() * gu.element_size() + dn.numel() * dn.element_size()
        self.loads += 1
        self.bytes_read += nb
        while self._lru and self.resident_bytes + nb > self.budget:
            _, (_, _, ob) = self._lru.popitem(last=False)
            self.resident_bytes -= ob
            self.evictions += 1
        self._lru[key] = (gu, dn, nb)
        self.resident_bytes += nb
        return gu, dn

    def stats(self):
        return {"loads": self.loads, "hits": self.hits, "evictions": self.evictions,
                "bytes_read": self.bytes_read, "resident_bytes": self.resident_bytes,
                "resident_experts": len(self._lru), "budget": self.budget}

    def reset_stats(self):
        self.loads = self.hits = self.evictions = self.bytes_read = 0


def supported_experts_classes():
    return tuple(_SUPPORTED)


def _experts_modules(model):
    """`{name: module}` of every module whose class name ends in `Experts`, or that is a list of experts."""
    found, refused = {}, []
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if cls in _SUPPORTED:
            found[name] = mod
        elif cls.endswith("Experts") or (name.endswith(".experts") and isinstance(mod, nn.ModuleList)):
            refused.append((name, cls))
    return found, refused


def _check_layout(name, mod):
    pnames = {n for n, _ in mod.named_parameters(recurse=False)}
    ok = (pnames == {"gate_up_proj", "down_proj"} and mod.gate_up_proj.ndim == 3 and mod.down_proj.ndim == 3
          and hasattr(mod, "act_fn") and not getattr(mod, "has_bias", False)
          and mod.gate_up_proj.shape[0] == mod.down_proj.shape[0]
          and mod.gate_up_proj.shape[1] == 2 * mod.down_proj.shape[2])
    if not ok:
        raise DeviceMapRefused(
            f"experts module {name!r} ({type(mod).__name__}) does not have the fused layout "
            f"gate_up_proj (E, 2I, H) + down_proj (E, H, I) without bias that expert tiers support")


def _per_expert_bytes(mod):
    return sum(p.numel() // p.shape[0] * p.element_size() for p in (mod.gate_up_proj, mod.down_proj))


def _resolve_name(name, found):
    if name in found:
        return name
    cands = [n for n in found if n.rpartition(".")[0] == name]
    if len(cands) == 1:
        return cands[0]
    raise DeviceMapRefused(f"expert_map names {name!r}, which is not an experts module or its block; "
                           f"experts modules here: {sorted(found)}")


def _check_ids(name, ids, n):
    ids = [int(i) for i in ids]
    if len(set(ids)) != len(ids):
        raise DeviceMapRefused(f"expert_map for {name!r} repeats an expert id: {sorted(ids)}")
    bad = [i for i in ids if not 0 <= i < n]
    if bad:
        raise DeviceMapRefused(f"expert_map for {name!r} names expert ids {bad}, outside 0..{n - 1}")
    return sorted(ids)


def expert_hotness(model, *args, **kwargs):
    """Run `model(*args, **kwargs)` once and count the tokens routed to each expert.

    Returns `{experts_module_name: LongTensor(num_experts)}`; pass it to
    `tier_experts(hotness=...)`. Call it before tiering or after; the counts are
    read from the router's top-k indices at the experts module's input.
    """
    found, _ = _experts_modules(model)
    counts = {n: torch.zeros(m.gate_up_proj.shape[0] if hasattr(m, "gate_up_proj") else m._tn_num_experts, dtype=torch.long) for n, m in found.items()}
    handles = []
    for n, m in found.items():
        def hook(module, a, kw, _n=n):
            idx = a[1] if len(a) > 1 else kw["top_k_index"]
            counts[_n] += torch.bincount(idx.reshape(-1).cpu(), minlength=counts[_n].numel())[:counts[_n].numel()]
        handles.append(m.register_forward_pre_hook(hook, with_kwargs=True))
    try:
        with torch.no_grad():
            model(*args, **kwargs)
    finally:
        for h in handles:
            h.remove()
    return counts


def _choose(found, expert_map, hot_experts, expert_budget, hotness, dev_of, cold_dev):
    """`{name: sorted hot ids}` for every experts module that is on a device other than `cold_dev`."""
    live = {n: m for n, m in found.items() if dev_of[n] != cold_dev}
    chosen = {}
    if isinstance(expert_map, dict):  # explicit ids are honoured even where block and cold device agree
        for key, ids in expert_map.items():
            name = _resolve_name(key, found)
            chosen[name] = _check_ids(name, ids, found[name].gate_up_proj.shape[0])
        for n in found:
            chosen.setdefault(n, [])  # an unnamed block keeps nothing hot
        return chosen
    if hot_experts is not None:
        for n, m in live.items():
            e = m.gate_up_proj.shape[0]
            if not 0 <= hot_experts <= e:
                raise DeviceMapRefused(f"hot_experts={hot_experts} is outside 0..{e} for {n!r}")
            chosen[n] = hot_experts
    else:
        chosen = {n: 0 for n in live}
    order = {}
    for n, m in live.items():
        e = m.gate_up_proj.shape[0]
        counts = (hotness or {}).get(n)
        cl = [int(x) for x in counts] if counts is not None else [0] * e
        order[n] = sorted(range(e), key=lambda i: (-cl[i], i))  # stable: index order on ties
    if hot_experts is not None:
        return {n: sorted(order[n][:chosen[n]]) for n in live}
    left = int(expert_budget)
    picks = {n: [] for n in live}
    cands = []
    for n in live:
        cnt = (hotness or {}).get(n)
        for rank, i in enumerate(order[n]):
            cands.append((-(int(cnt[i]) if cnt is not None else 0), rank, list(live).index(n), n, i))
    cands.sort()
    for _, _, _, n, i in cands:
        b = _per_expert_bytes(live[n])
        if b <= left:
            picks[n].append(i)
            left -= b
    return {n: sorted(v) for n, v in picks.items()}


def _forward(self, hidden_states, top_k_index, top_k_weights):
    dev = hidden_states.device
    cold_dev = self._tn_cold_device
    final = torch.zeros_like(hidden_states)
    with torch.no_grad():
        mask = torch.nn.functional.one_hot(top_k_index, num_classes=self._tn_num_experts)
        mask = mask.permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero().flatten().tolist()
    cold_final = torch.zeros(hidden_states.shape, dtype=hidden_states.dtype, device=cold_dev) \
        if self._tn_overlap else None
    hot_slot, cold_slot = self._tn_hot_slot, self._tn_cold_slot
    for tier in (("hot", "cold") if self._tn_overlap else ("both",)):
        for e in hit:
            if e >= self._tn_num_experts:
                continue
            is_hot = e in hot_slot
            if tier == "hot" and not is_hot or tier == "cold" and is_hot:
                continue
            top_k_pos, token_idx = torch.where(mask[e])
            cur = hidden_states[token_idx]
            if is_hot:
                gu, dn = self.hot_gate_up[hot_slot[e]], self.hot_down[hot_slot[e]]
            else:
                cur = cur.to(cold_dev)
                if self._tn_disk is not None:
                    gu, dn = self._tn_disk.get(self._tn_name, e, hidden_states.dtype)
                else:
                    gu, dn = self.cold_gate_up[cold_slot[e]], self.cold_down[cold_slot[e]]
            gate, up = nn.functional.linear(cur, gu).chunk(2, dim=-1)
            out = nn.functional.linear(self.act_fn(gate) * up, dn)
            if not is_hot and self._tn_overlap:
                out = out * top_k_weights[token_idx, top_k_pos, None].to(cold_dev)
                cold_final.index_add_(0, token_idx.to(cold_dev), out.to(hidden_states.dtype))
                continue
            if not is_hot:
                out = out.to(dev)
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, out.to(final.dtype))
    if self._tn_overlap:
        final = final + cold_final.to(dev)
    return final


def tier_experts(model, expert_map="auto", hot_experts=None, expert_budget=None, hotness=None,
                 cold_device="cpu", overlap=False, cold_cache_bytes=None, checkpoint=None):
    """Demote the cold experts of every MoE block that is on an accelerator to `cold_device`.

    Call after `dispatch_model` (or let `dispatch_model(..., expert_map=...)` do it).
    With `expert_map="auto"` a block already on `cold_device` is left whole (nothing to
    demote); an explicit dict always tiers the blocks it names (and leaves none hot in
    the others). `cold_device="disk"` keeps no cold weights: they are read from
    `checkpoint` (a local safetensors directory) on first use into an LRU of
    `cold_cache_bytes`, and every block is tiered whatever its device (module docstring).
    Returns the model; `model.torchnative_expert_map` is
    `{experts_module: {"hot": [...], "cold": [...], "device": "mps", "cold_device": "cpu"}}`.
    """
    found, refused = _experts_modules(model)
    if refused:
        n, c = refused[0]
        raise DeviceMapRefused(
            f"experts module {n!r} is a {c}, which expert tiers do not support; supported: "
            f"{', '.join(_SUPPORTED)} (fused 3-D gate_up_proj and down_proj)")
    if not found:
        raise DeviceMapRefused("expert tiers need a MoE model, and this model has no experts module")
    if any(hasattr(m, "hot_gate_up") for m in found.values()):
        raise DeviceMapRefused("this model's experts are already tiered; load it again to retier")
    if hot_experts is not None and expert_budget is not None:
        raise DeviceMapRefused("hot_experts and expert_budget are two policies; pass one")
    if isinstance(expert_map, str) and expert_map != "auto":
        raise DeviceMapRefused(f"expert_map={expert_map!r} is not supported; use \"auto\" or a dict")
    if expert_map == "auto" and hot_experts is None and expert_budget is None:
        raise DeviceMapRefused("expert_map=\"auto\" needs hot_experts=N or expert_budget=bytes")
    disk = isinstance(cold_device, str) and cold_device == "disk"
    if disk:
        if cold_cache_bytes is None or int(cold_cache_bytes) <= 0:
            raise DeviceMapRefused("cold_device=\"disk\" needs cold_cache_bytes=N (the LRU budget in bytes)")
        if checkpoint is None:
            raise DeviceMapRefused("cold_device=\"disk\" needs the checkpoint directory (checkpoint=path; "
                                   "from_pretrained passes its own)")
        cold_dev = torch.device("cpu")  # cold experts are computed on the host
    else:
        if cold_cache_bytes is not None or checkpoint is not None:
            raise DeviceMapRefused("cold_cache_bytes and checkpoint only apply with cold_device=\"disk\"")
        cold_dev = _norm_device(cold_device)
        _check_available(cold_dev)
    for n, m in found.items():
        _check_layout(n, m)
    dev_of = {}
    for n, m in found.items():
        devs = {m.gate_up_proj.device, m.down_proj.device}
        if len(devs) != 1:
            raise DeviceMapRefused(f"experts module {n!r} is split across {sorted(map(str, devs))}; "
                                   f"name it as one device_map key")
        dev_of[n] = next(iter(devs))
    hot = _choose(found, expert_map, hot_experts, expert_budget, hotness, dev_of, None if disk else cold_dev)
    cache = None
    if disk:
        cache = ExpertDiskCache(checkpoint, cold_cache_bytes)
        for n, m in found.items():
            cache.plan(n, m, m.gate_up_proj.shape[0], tuple(m.gate_up_proj.shape[1:]), tuple(m.down_proj.shape[1:]))
        if int(cold_cache_bytes) < max(_per_expert_bytes(m) for m in found.values()):
            raise DeviceMapRefused(f"cold_cache_bytes={int(cold_cache_bytes)} does not hold one expert "
                                   f"({max(_per_expert_bytes(m) for m in found.values())} bytes)")
    report = {}
    for n, ids in hot.items():
        m = found[n]
        e = m.gate_up_proj.shape[0]
        cold_ids = [i for i in range(e) if i not in set(ids)]
        dev = dev_of[n]
        rg = m.gate_up_proj.requires_grad
        gu, dn = m.gate_up_proj.data, m.down_proj.data
        new = {"hot_gate_up": gu[ids].to(dev), "hot_down": dn[ids].to(dev)}
        if not disk:
            new.update(cold_gate_up=gu[cold_ids].to(cold_dev), cold_down=dn[cold_ids].to(cold_dev))
        del m._parameters["gate_up_proj"], m._parameters["down_proj"], gu, dn
        for k, v in new.items():
            m.register_parameter(k, nn.Parameter(v.contiguous(), requires_grad=rg))
        m._tn_num_experts = e
        m._tn_cold_device = cold_dev
        m._tn_overlap = bool(overlap)
        m._tn_disk, m._tn_name = cache, n
        m._tn_hot_slot = {x: i for i, x in enumerate(ids)}
        m._tn_cold_slot = {x: i for i, x in enumerate(cold_ids)}
        m.forward = types.MethodType(_forward, m)
        report[n] = {"hot": ids, "cold": cold_ids, "device": str(dev), "cold_device": "disk" if disk else str(cold_dev)}
    if disk:
        model.__dict__["torchnative_expert_cache"] = cache
    model.__dict__["torchnative_expert_map"] = report
    return model
