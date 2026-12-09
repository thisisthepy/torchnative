"""The common task every torchnative example runs first (examples/README.md).

SmolLM2-135M in float32, loaded with transformers' `from_pretrained`, greedy, 32 new
tokens after the prompt "On-device inference is", streamed. The result names the
device, the text, tokens per second, and whether the token ids equal upstream's:
`reference.json`, written on a host by `examples/android/reference.py` with upstream
torch (not torchnative), so the check is against upstream and not against ourselves.

`device` is "cpu" or "npu". "npu" is `model.to(torchnative.device.npu)` (#423). A
device that cannot run raises; nothing falls back to the CPU silently.
"""

import json
import os
import sys
import time
from typing import Callable, cast

MODEL = "HuggingFaceTB/SmolLM2-135M"
PROMPT = "On-device inference is"
NEW_TOKENS = 32
REFERENCE = os.path.join(os.path.dirname(__file__), "reference.json")


def _refuse_on_ios(name: str) -> Callable[..., object]:
    def refuse(*_args: object, **_kwargs: object) -> object:
        raise OSError(f"{name} is not available on iOS (CPython there has no fork "
                      "and no POSIX shared memory)")
    return refuse


def _stub_missing_multiprocessing() -> None:
    """iOS's CPython has no `_multiprocessing` or `_posixshmem`. Upstream's
    torch/multiprocessing imports multiprocessing.resource_tracker, which imports both
    on posix, so `import torch` dies (run 46247364999, #437). Only a module that is
    really missing is stubbed, and every function in the stub refuses by name."""
    import importlib
    import types

    for module_name, functions in (("_multiprocessing", ("sem_unlink",)),
                                   ("_posixshmem", ("shm_open", "shm_unlink"))):
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError:
            stub = types.ModuleType(module_name)
            for fn in functions:
                setattr(stub, fn, _refuse_on_ios(f"{module_name}.{fn}"))
            sys.modules[module_name] = stub


def _distributed_unavailable() -> bool:
    return False


def _no_distributed_on_ios() -> None:
    """torch.distributed cannot work on iOS: its elastic and checkpoint modules import
    `multiprocessing.synchronize`, an ImportError without sem_open. transformers imports
    torch.distributed.checkpoint whenever `torch.distributed.is_available()` (run
    46278374671, #437), so on iOS that answers False, before transformers is imported."""
    import torch.distributed

    setattr(torch.distributed, "is_available", _distributed_unavailable)


def run(device: str = "cpu", emit: Callable[[str], None] = print) -> dict[str, object]:
    """Run the common task on `device`; `emit` receives each streamed piece of text."""
    if sys.platform == "ios":
        # The app's install-python.sh moves every `.so` into Frameworks/ and leaves a
        # `.fwork` placeholder, as iOS loads no loose binaries. Upstream's
        # `_load_global_deps()` opens torch/lib/libtorch_global_deps.so by that path and
        # finds nothing (run 46233427486, #437). The library is an empty stub here, and
        # TORCH_USE_RTLD_GLOBAL is upstream's own switch for a build without it.
        os.environ.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
        _stub_missing_multiprocessing()
    import torch

    if not hasattr(torch._C, "_aten_implemented"):
        raise RuntimeError("the torch imported here is not torchnative's (no torch._C._aten_implemented)")
    if sys.platform == "ios":
        _no_distributed_on_ios()
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BatchEncoding, PreTrainedModel,
                              PreTrainedTokenizerBase, TextStreamer)

    with open(REFERENCE, encoding="utf-8") as fh:
        reference = cast(dict[str, object], json.load(fh))
    if reference["model"] != MODEL or reference["prompt"] != PROMPT:
        raise RuntimeError(f"reference.json is for another task: {reference['model']!r}, {reference['prompt']!r}")

    loaded = AutoTokenizer.from_pretrained(MODEL)
    if loaded is None:
        raise RuntimeError(f"transformers found no tokenizer for {MODEL}")
    tokenizer: PreTrainedTokenizerBase = loaded
    model = cast(PreTrainedModel, AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)).eval()
    if device == "npu":
        from torchnative import device as tn_device

        # torchnative's `Module.to` takes its own `Device` objects; torchnative ships no
        # `py.typed`, so the checker sees neither, and the call is typed as torch's.
        cast(object, model.to(cast(torch.device, tn_device.npu)))  # `to` returns untyped
    elif device != "cpu":
        raise ValueError(f"device must be 'cpu' or 'npu', not {device!r}")

    class _Streamer(TextStreamer):
        def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
            emit(text)

    inputs = cast(BatchEncoding, tokenizer(PROMPT, return_tensors="pt"))
    start = time.perf_counter()
    with torch.no_grad():
        # transformers leaves `generate`'s return untyped; the check below narrows it.
        out = cast(object, model.generate(**inputs, do_sample=False, max_new_tokens=NEW_TOKENS,
                                          streamer=_Streamer(tokenizer, skip_prompt=True)))
    seconds = time.perf_counter() - start
    if not isinstance(out, torch.Tensor):
        raise RuntimeError(f"generate returned {type(out).__name__}, not the token-id tensor")
    prompt_length = cast(torch.Tensor, inputs["input_ids"]).shape[1]
    ids = cast(list[int], out[0, prompt_length:].tolist())
    return {
        "device": device,
        "text": tokenizer.decode(ids, skip_special_tokens=True),
        "new_tokens": len(ids),
        "tokens_per_second": round(len(ids) / seconds, 2),
        "agrees_with_upstream": ids == reference["ids"],
        "ids": ids,
    }


def run_json(device: str = "cpu", emit: Callable[[str], None] = print) -> str:
    """`run`, as one JSON line (what the app writes to Documents/common-task.txt)."""
    return json.dumps(run(device, emit), ensure_ascii=False)
