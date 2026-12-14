"""Rewrite an F16 GGUF with its 2-D linear weights stored as F8_E4M3 (bytes from torch's float8_e4m3fn).

Neither llama-quantize nor convert_hf_to_gguf.py can write F8_E4M3 (checked 2026-12-14, llama.cpp 0f8f3d7), so
the bench makes the file itself, with gguf-py from the checkout in .caches/llama.cpp-latest (nothing is copied).
`token_embd.weight` stays F16: SmolLM2 ties it as the output matrix, so the embedding and lm_head are F16.

    python make_f8_gguf.py <in-F16.gguf> <out.gguf> <gguf-py dir>
"""
import sys
sys.path.insert(0, sys.argv[3])
import numpy as np, torch, gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as Q
src, dst = sys.argv[1], sys.argv[2]
r = GGUFReader(src)
arch = r.fields["general.architecture"].contents()
w = GGUFWriter(dst, arch)
for k, f in r.fields.items():
    if k.startswith("GGUF.") or k in ("general.architecture",):
        continue
    w.add_key_value(k, f.contents(), f.types[0] if f.types[0] != gguf.GGUFValueType.ARRAY else gguf.GGUFValueType.ARRAY,
                    sub_type=f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None)
n8 = 0
for t in r.tensors:
    shape = [int(x) for x in t.shape]
    if len(shape) == 2 and t.name.endswith(".weight") and t.name != "token_embd.weight" and t.tensor_type in (Q.F16, Q.F32):
        a = np.asarray(t.data).astype(np.float32).reshape(shape[::-1])
        b = torch.from_numpy(a).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
        w.add_tensor(t.name, b, raw_dtype=Q.F8_E4M3); n8 += 1
    else:
        w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("f8 tensors", n8)
