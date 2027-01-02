"""Single-process layer split: `device_map` without `accelerate` (issue #531).

    from torchnative.transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path, device_map="auto")
    model = AutoModelForCausalLM.from_pretrained(
        path, device_map={"model.embed_tokens": "cpu", "model.layers": "mps", "lm_head": "cpu"})
    model.generate(**batch)          # activations cross devices by themselves

Upstream's `from_pretrained(device_map=...)` raises because it needs `accelerate`,
which this project does not depend on (SPEC S6.13). This module supplies the
one piece that is needed and nothing else: it places a loaded model's
parameters and buffers on devices, and registers forward pre-hooks that move
every tensor argument to the device of the module about to run.

**Units.** A placement unit is the shallowest module whose parameters and
buffers all land on one device. `nn.ModuleList` and `nn.ModuleDict` are never
units (they have no forward, so a hook on them would never fire), so a decoder
stack is always split per layer. A `device_map` key is a module-name prefix
(`"model.layers.3"` covers `model.layers.3.mlp.up_proj.weight`; the longest
prefix wins; `""` is the default for everything not named). A key that names a
list (`"model.layers"`) covers each layer in it.

**Activations.** Each unit gets a forward pre-hook (`with_kwargs=True`) that
moves every tensor in its args and kwargs, recursively through tuples, lists
and dicts, to the unit's device. This covers the hidden state, the attention
mask and `position_embeddings`; the cache object itself is not a tensor and is
passed through. The root model gets a forward hook that moves the output back to
`model.device` (the device of the first parameter), so `generate` sees
the device it expects.

**KV cache.** A cache layer is created lazily from the first key/value tensor
it receives, which is already on its attention layer's device, so each layer's
cache lives with that layer without any extra code.

**`"auto"`.** Units are visited in registration order and put on the first
available accelerator (cuda, then mps, then npu when the backend exposes
`torch.npu`) until its budget is spent, the remainder on `cpu`. The budget is
`max_memory[accelerator]` if given, else a probe of the device times 0.8, which
leaves room for activations and the cache; an accelerator whose size cannot be
probed (npu) refuses by name unless `max_memory` names it. With no accelerator
everything is on `cpu`. A mixture of experts does not go to mps by itself, where
it is slower than on `cpu`; `max_memory={"mps": bytes}`, a device or expert tiers
put it there.

**Tied weights.** Units that share a parameter (tied embedding and head) go
to one device, and an explicit map that separates them is refused by name.

**Refused by name**: `device_map` strings other than `"auto"` or a device
(`"balanced"`, `"sequential"`, ...), a key that matches no parameter or buffer,
a parameter left unassigned, tied parameters on two devices, and an
unavailable device.

**Expert tiers** (the MoE half of #531) are in `expert_tiers.py`.

**Not done**: disk offload, on-demand loading, and quantised linears across devices (S2.5 refuses those by name).
"""

import torch
from torch import nn

__all__ = ["DeviceMapRefused", "infer_device_map", "dispatch_model"]


class DeviceMapRefused(ValueError):
    """A `device_map` this build cannot honour, refused by name."""


_ATTR = "torchnative_device_map"


# --------------------------------------------------------------------------
# Resolving a map
# --------------------------------------------------------------------------


def _norm_device(d):
    if isinstance(d, int):
        return torch.device("cuda", d) if torch.cuda.is_available() else torch.device("npu", d)
    return torch.device(d)


def _check_available(dev):
    t = dev.type
    if t == "cpu":
        return
    mod = getattr(torch, t, None)
    avail = getattr(getattr(mod, "is_available", None), "__call__", None)
    if t == "mps":
        ok = torch.backends.mps.is_available()
    else:
        ok = bool(avail()) if avail is not None else True
    if not ok:
        raise DeviceMapRefused(f"device_map names {str(dev)!r}, which is not available on this host")


def _entries(model):
    """`(name, tensor)` for every parameter and buffer; shared tensors appear under each name."""
    return (list(model.named_parameters(remove_duplicate=False))
            + list(model.named_buffers(remove_duplicate=False)))


def _prefix_match(name, table):
    """Device of the longest key that is `name` or a dotted prefix of it."""
    best = None
    for key in table:
        if key == "" or name == key or name.startswith(key + "."):
            if best is None or len(key) > len(best):
                best = key
    return best


def _expand(model, device_map):
    table = {k: _norm_device(v) for k, v in device_map.items()}
    names = {n for n, _ in model.named_modules()}
    params = [n for n, _ in _entries(model)]
    for key in table:
        if key == "":
            continue
        if not any(p == key or p.startswith(key + ".") for p in params):
            hint = " (a module without parameters or buffers)" if key in names else ""
            raise DeviceMapRefused(f"device_map key {key!r} matches no parameter or buffer{hint}")
    for dev in set(table.values()):
        _check_available(dev)
    return table


def _tied_groups(model):
    """Parameter names that are one tensor, grouped."""
    by_id = {}
    for name, t in _entries(model):
        by_id.setdefault(id(t), []).append(name)
    return [g for g in by_id.values() if len(g) > 1]


def _assignment(model, table):
    assign = {}
    for name, _ in _entries(model):
        key = _prefix_match(name, table)
        if key is None:
            raise DeviceMapRefused(f"parameter {name!r} is covered by no device_map key; "
                                   f"add a \"\" default or a prefix for it")
        assign[name] = table[key]
    for group in _tied_groups(model):
        devs = {assign[n] for n in group}
        if len(devs) > 1:
            raise DeviceMapRefused(
                f"tied parameters {group} would sit on {sorted(map(str, devs))}; "
                f"one tensor cannot live on two devices, place them under keys that agree")
    return assign


def _units(model, assign):
    """Shallowest modules whose tensors all land on one device, as `{name: device}`."""
    units = {}

    def devices_under(mod, prefix):
        out = set()
        for n, _ in list(mod.named_parameters(remove_duplicate=False)) + list(
                mod.named_buffers(remove_duplicate=False)):
            out.add(assign[prefix + "." + n if prefix else n])
        return out

    def walk(mod, prefix):
        devs = devices_under(mod, prefix)
        if not devs:
            return
        container = isinstance(mod, (nn.ModuleList, nn.ModuleDict))
        if len(devs) == 1 and not container:
            units[prefix] = next(iter(devs))
            return
        for cname, child in mod.named_children():
            walk(child, cname if not prefix else prefix + "." + cname)
        # tensors held directly by a split module (rare): their device must
        # agree with the module's other direct tensors, and they ride along
        # with the first child unit's hook only if on the same device
        direct = {assign[prefix + "." + n if prefix else n]
                  for n, _ in list(mod.named_parameters(recurse=False))
                  + list(mod.named_buffers(recurse=False))}
        if direct:
            raise DeviceMapRefused(
                f"module {prefix or '<root>'!r} holds tensors directly and is split across devices; "
                f"name it as one key")

    walk(model, "")
    return units


def _nbytes(t):
    return t.numel() * t.element_size()


def _accelerators(max_memory):
    """Candidate accelerators in preference order, with a byte budget each."""
    out = []
    mm = {}
    for k, v in (max_memory or {}).items():
        mm[str(_norm_device(k)) if not (isinstance(k, str) and k == "cpu") else "cpu"] = v
    if torch.cuda.is_available():
        free = torch.cuda.mem_get_info(0)[0]
        out.append((torch.device("cuda", 0), mm.get("cuda:0", int(free * 0.8))))
    if torch.backends.mps.is_available():
        try:
            total = torch.mps.recommended_max_memory()
        except Exception:  # noqa: BLE001
            total = None
        if "mps" in mm:
            budget = mm["mps"]
        elif total is not None:
            budget = int(total * 0.8)
        else:
            raise DeviceMapRefused("cannot probe the mps budget on this torch; pass max_memory={'mps': bytes}")
        out.append((torch.device("mps"), budget))
    npu = getattr(torch, "npu", None)
    if npu is not None and getattr(npu, "is_available", lambda: False)():
        if "npu" not in mm:
            raise DeviceMapRefused("the npu has no memory probe; pass max_memory={'npu': bytes}")
        out.append((torch.device("npu"), mm["npu"]))
    return out


def infer_device_map(model, max_memory=None, size_of=None):
    """The `"auto"` policy: fill the first accelerator by budget, the rest on cpu.

    `size_of(name, tensor)` overrides the bytes a tensor counts for (expert tiers
    count only the hot experts of a block).
    """
    accs = _accelerators(max_memory)
    if size_of is None and not any(str(k).startswith("mps") for k in max_memory or ()):
        # A mixture of experts is slower on mps than on the CPU (issue #685): only
        # a caller who names mps, or asks for expert tiers, gets it there.
        from .expert_tiers import _experts_modules
        if any(_experts_modules(model)):
            accs = [a for a in accs if a[0].type != "mps"]
    size_of = size_of or (lambda n, t: _nbytes(t))
    if not accs:
        return {"": "cpu"}
    dev, budget = accs[0]
    # Descend through the root, its base model and any layer list; every
    # other module with tensors is one unit.
    unit_names = []
    base = getattr(model, "base_model", model)

    def top(mod, prefix):
        for cname, child in mod.named_children():
            full = cname if not prefix else prefix + "." + cname
            if isinstance(child, (nn.ModuleList, nn.ModuleDict)):
                unit_names.extend(full + "." + lname for lname, _ in child.named_children())
            elif child is base and base is not model:
                top(child, full)
            elif any(True for _ in child.parameters()) or any(True for _ in child.buffers()):
                unit_names.append(full)
        if list(mod.named_parameters(recurse=False)) + list(mod.named_buffers(recurse=False)):
            unit_names.append(prefix)

    top(model, "")

    table = {"": torch.device("cpu")}
    prefix_tensors = {}
    for n, t in _entries(model):
        key = None
        for u in unit_names:
            if u == "" or n == u or n.startswith(u + "."):
                if key is None or len(u) > len(key):
                    key = u
        prefix_tensors.setdefault(key, []).append((n, t))
    tied = _tied_groups(model)
    owner_of = {}
    for g in tied:
        for n in g:
            owner_of[n] = tuple(g)
    placed = {}  # tied group -> device
    used = 0
    spent = set()
    for u in unit_names:
        tensors = prefix_tensors.get(u, [])
        group_dev = None
        for n, _ in tensors:
            if n in owner_of and owner_of[n] in placed:
                group_dev = placed[owner_of[n]]
        if group_dev is None:
            size = 0
            for n, t in tensors:
                if id(t) not in spent:
                    size += size_of(n, t)
            if used + size <= budget:
                group_dev = dev
                used += size
                for n, t in tensors:
                    spent.add(id(t))
            else:
                group_dev = torch.device("cpu")
        for n, t in tensors:
            spent.add(id(t))
            if n in owner_of:
                placed[owner_of[n]] = group_dev
        table[u] = group_dev
    return {k: str(v) for k, v in table.items()}


# --------------------------------------------------------------------------
# Moving activations
# --------------------------------------------------------------------------


def _move(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj if obj.device == device else obj.to(device)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*(_move(o, device) for o in obj))
    if isinstance(obj, (tuple, list)):
        return type(obj)(_move(o, device) for o in obj)
    if isinstance(obj, dict) and type(obj) is dict:
        return {k: _move(v, device) for k, v in obj.items()}
    return obj


def _pre_hook(device):
    def hook(module, args, kwargs):
        return _move(args, device), _move(kwargs, device)
    return hook


def _out_hook(device):
    def hook(module, args, kwargs, output):
        if isinstance(output, torch.Tensor):
            return _move(output, device)
        if isinstance(output, dict):  # ModelOutput is an OrderedDict
            for k, v in list(output.items()):
                if isinstance(v, (torch.Tensor, tuple, list)):
                    output[k] = _move(v, device)
            return output
        return _move(output, device)
    return hook


def dispatch_model(model, device_map, max_memory=None, expert_map=None, hot_experts=None,
                   expert_budget=None, hotness=None, cold_device="cpu", overlap=False,
                   cold_cache_bytes=None, checkpoint=None):
    """Place `model` on devices per `device_map` and make its forward cross them.

    `device_map` is `"auto"`, a device (the whole model), or a dict of module-name
    prefix to device. Returns the same model, with `model.torchnative_device_map`
    set to the resolved prefix map. Call once; a second call re-places it.

    Any of `expert_map`, `hot_experts`, `expert_budget` also tiers the MoE experts
    afterwards (`expert_tiers.py`): the experts of a block on an accelerator are
    split into hot (stay) and cold (moved to `cold_device`, computed there).
    `cold_device="disk"` with `cold_cache_bytes=` and `checkpoint=` reads cold experts
    from the checkpoint on first use instead (docs/api/TRANSFORMERS.md section 8.1).
    """
    tiering = expert_map is not None or hot_experts is not None or expert_budget is not None
    if tiering and expert_map is None:
        expert_map = "auto"
    if tiering and isinstance(device_map, str) and device_map == "auto":
        if hot_experts is None:
            raise DeviceMapRefused("with device_map=\"auto\", expert tiers need hot_experts=N "
                                   "(expert_budget and an explicit expert_map need an explicit device_map)")
        from . import expert_tiers as _et
        found, _ = _et._experts_modules(model)
        shrink = {}
        for en, em in found.items():
            if hasattr(em, "gate_up_proj"):
                _et._check_layout(en, em)
                e = em.gate_up_proj.shape[0]
                for pn in ("gate_up_proj", "down_proj"):
                    shrink[en + "." + pn] = min(hot_experts, e) / e
        device_map = infer_device_map(
            model, max_memory,
            size_of=lambda n, t: int(_nbytes(t) * shrink.get(n, 1.0)))
    if isinstance(device_map, (str, torch.device, int)) and str(device_map) != "auto":
        device_map = {"": device_map}
    elif isinstance(device_map, str):
        device_map = infer_device_map(model, max_memory)
    elif not isinstance(device_map, dict):
        raise DeviceMapRefused(f"device_map must be 'auto', a device or a dict, got {type(device_map).__name__}")
    table = _expand(model, device_map)
    assign = _assignment(model, table)
    units = _units(model, assign)

    for h in getattr(model, "_torchnative_dm_handles", ()):
        h.remove()
    handles = []

    # move tensors; tied tensors are one object, so assign through names once
    mods = dict(model.named_modules())
    moved = set()
    for pname, dev in assign.items():
        mname, _, leaf = pname.rpartition(".")
        mod = mods[mname]
        if leaf in mod._parameters and mod._parameters[leaf] is not None:
            p = mod._parameters[leaf]
            if id(p) in moved:
                continue
            moved.add(id(p))
            if p.device != dev:
                p.data = p.data.to(dev)
        elif leaf in mod._buffers and mod._buffers[leaf] is not None:
            b = mod._buffers[leaf]
            if b.device != dev:
                mod._buffers[leaf] = b.to(dev)

    for uname, dev in units.items():
        handles.append(mods[uname].register_forward_pre_hook(_pre_hook(dev), with_kwargs=True))
    first = next(iter(assign.values()))
    main = next((assign[n] for n, _ in model.named_parameters()), first)
    handles.append(model.register_forward_hook(_out_hook(main), with_kwargs=True))
    model._torchnative_dm_handles = handles
    model.__dict__[_ATTR] = {k: str(v) for k, v in units.items()}
    if tiering:
        from .expert_tiers import tier_experts
        tier_experts(model, expert_map, hot_experts=hot_experts, expert_budget=expert_budget,
                     hotness=hotness, cold_device=cold_device, overlap=overlap,
                     cold_cache_bytes=cold_cache_bytes, checkpoint=checkpoint)
    return model
