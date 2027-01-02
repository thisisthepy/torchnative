"""The files of a model for a program without Python (issue #710; agent proposal, the names are not confirmed by the owner).

    python -m torchnative.compile.program Qwen/Qwen3-0.6B --quantize q8_0 -o out

writes `out/model.tnplan`, the graphs of the model for a conversation on the CPU, and `out/model.tnweights`, its weights, which the
program maps, and `out/model.tokenizer.json` where the model has one. `torchnative/rust/native` has the library that reads them, and `answer.py` there is a program that uses it.
"""

import argparse
import os
import pathlib
import sys
import tempfile


def write_program(model, folder, *, packed=True):
    """Compiles `model` and writes its two files into `folder`; gives the report of the weights file."""
    import torch

    from . import in_background, plan, weights

    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    before = os.environ.get("TORCHNATIVE_KV_FLOAT16")
    os.environ["TORCHNATIVE_KV_FLOAT16"] = "0"                  # the library keeps the keys and values in float32
    try:
        with tempfile.TemporaryDirectory(dir=folder) as graphs, torch.no_grad():
            background = in_background(model, cache_dir=graphs).torchnative_compile["background"]
            background.wait()
            if background.error:
                raise RuntimeError(f"the model was not compiled: {background.error}")
            kept = sorted(pathlib.Path(graphs).rglob("*.bin"), key=lambda p: p.stat().st_size)
            if not kept:
                raise RuntimeError("the graphs of this model cannot be kept (the log says what is unknown), so no program can have them")
            plan.write_plan(kept[-1], folder / "model.tnplan")
            needs = weights.requirements(plan.describe(plan.read_kept(kept[-1])))
    finally:
        if before is None:
            del os.environ["TORCHNATIVE_KV_FLOAT16"]
        else:
            os.environ["TORCHNATIVE_KV_FLOAT16"] = before
    return weights.write_weights(model, needs, folder / "model.tnweights", packed=packed)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m torchnative.compile.program", description="Write the plan and the weights file of a "
                                     "model, for a program without Python.")
    parser.add_argument("model", help="a folder or a repository of the Hugging Face Hub")
    parser.add_argument("-o", "--output", type=pathlib.Path, required=True, metavar="FOLDER")
    parser.add_argument("--quantize", choices=("q8_0", "q4_0"), help="the format of the products' weights (default: float32)")
    parser.add_argument("--any-processor", action="store_true", help="do not order the weights for the kind of processor that this computer "
                        "has: the file then runs on every kind, and takes longer to open or to answer where one has such an order")
    args = parser.parse_args(argv)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ..quant import TorchnativeConfig

    given = {} if args.quantize is None else {"quantization_config": TorchnativeConfig(args.quantize)}
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, **given).eval()
    report = write_program(model, args.output, packed=not args.any_processor)
    names = ["model.tnplan", "model.tnweights"]
    try:
        words = AutoTokenizer.from_pretrained(args.model)
        backend = words.backend_tokenizer
    except (AttributeError, OSError, ValueError):
        words = backend = None
    # transformers makes a tokenizer without words for a model that has none
    if backend is not None and len(words) > len(words.added_tokens_decoder):
        backend.save(str(args.output / "model.tokenizer.json"))
        names.append("model.tokenizer.json")
    else:
        print("The model has no tokenizer.json: the program works with tokens, not with text.")
    for name in names:
        print(f"{args.output / name}: {(args.output / name).stat().st_size / 1e6:.1f} MB")
    if report["packed"]:
        print("The weights are ordered for the kind of processor that this computer has (--any-processor: for all).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
