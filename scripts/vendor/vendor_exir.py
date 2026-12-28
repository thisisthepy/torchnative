#!/usr/bin/env python3
"""Vendor exir's passes (ExecuTorch v1.4.1's Python lowering path) without its serializer, or check them.

    python scripts/vendor/vendor_exir.py --source ET_CHECKOUT
        write torchnative/python/torchnative/_vendor/executorch/ from an
        ExecuTorch checkout at the pinned commit (needs `ruamel.yaml` or `yaml` in the
        running interpreter, to turn edge.yaml into edge.json)
    python scripts/vendor/vendor_exir.py --check
        verify the tree on disk against its MANIFEST.tsv (no checkout needed):
        every listed file present with its sha256 and size, nothing unlisted
    python scripts/vendor/vendor_exir.py --check --source ET_CHECKOUT
        the same, then regenerate the tree into a scratch directory inside the
        repository and compare every file byte for byte

`--source` may also come from TORCHNATIVE_ET_SRC.

Issue #423, step R5-V. Owner, 2026-11-21 (asked by the leader, option (c) of
decision 4): "Rust로 재구현": the serializer step is re-implemented in Rust
(R5-S1, `torchnative/export/et_serialize.py`) and only exir's passes are
vendored, so no executorch Python package goes into the wheel. The pin is the
one `vendor_executorch.py` uses for the runtime (tag v1.4.1, commit e4d02f41).
How the subset is chosen, where it lives and how it is changed are agent
proposals (ETDEVICE.md section 5), not the owner's words.

What is vendored. The import closure, read from the source with `ast` (nothing
is imported), of three entry modules: `executorch.exir`,
`executorch.backends.xnnpack.partition.xnnpack_partitioner` and
`executorch.backends.xnnpack.xnnpack_preprocess`. Every `import` statement
counts, including those inside functions, so a lazily imported module is in
the tree too. The closure stops at `CUT`: exir's serializer (the step R5-S1
replaced), devtools, the flat-tensor (`.ptd`) serializer, the LLM extension and
the pytree C++ bindings. Each import of a cut module from a vendored one is
either inside a `try/except ImportError` upstream already wrote, or is changed
by a `PATCHES` entry, or is replaced by an `AUTHORED` module; `--check` and
`tests/release/test_exir_vendor.py` hold the tree to that.

Since issue #21 the closure has three more entry modules, the Qualcomm (QNN)
back end's ahead-of-time half: `backends.qualcomm.partition.qnn_partitioner`,
`backends.qualcomm.qnn_preprocess` and `backends.qualcomm.utils.utils` (the
compile-spec helpers). They are Python only; the extension they call,
`backends/qualcomm/python/PyQnnManagerAdaptor`, is compiled per Python version
for Android from `torchnative/rust/vendor/executorch_qnn` (vendor_qnn.py) and is
not in this tree, so off Android these modules are files nothing imports. Cut
there: upstream's `backends/qualcomm/__init__.py` (it downloads the Qualcomm SDK
on import and requires py-cpuinfo; an empty package stands in), its `scripts`
package, and `_passes/seq_mse.py` with the quantizer observers behind it (they
need torchao, and no quantized graph is lowered here).

How the files are changed, in this order, and nothing else:

  rename   every `executorch.exir`, `executorch.backends`,
           `executorch.extension` and `executorch.devtools` becomes
           `torchnative._vendor.executorch.<same>`, in code and strings
           alike, so the tree never answers `import executorch` and never
           shadows an installed executorch, and the module names exir compares
           against (`serde`) stay consistent with `__module__`.
  patches  `PATCHES`: exact (old, new) replacements, each of which must occur
           the stated number of times, or the script refuses. They remove the
           third-party imports torchnative does not depend on (ruamel.yaml,
           tabulate, torchao, numpy, flatbuffers) and send the serializer to
           the Rust one.
  authored `AUTHORED`: modules written by torchnative in place of upstream's
           (`exir/_serialize/__init__.py`, `_program.py`, `_serialize.py`) and
           the package `__init__.py` files upstream has none of.
  generated `exir/dialects/edge/edge.json`: upstream's edge.yaml loaded with
           ruamel.yaml's safe loader, as exir loads it, and written as JSON.

MANIFEST.tsv lists every file with its kind (`upstream`: byte for byte the
checkout's; `renamed`; `patched`; `authored`; `generated`; `meta`), its
sha256 and size, and for the first three the upstream file's sha256.
"""

import argparse
import ast
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

REPO = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
PKG = REPO / "torchnative" / "python" / "torchnative" / "_vendor"
DEST = PKG / "executorch"
TAG = "v1.4.1"
COMMIT = "e4d02f41f7909e8ed5bf4a14ffc520d733453d9f"
MANIFEST = "MANIFEST.tsv"
PREFIX = "torchnative._vendor.executorch"

ENTRIES = [
    "executorch.exir",
    "executorch.backends.xnnpack.partition.xnnpack_partitioner",
    "executorch.backends.xnnpack.xnnpack_preprocess",
    # Issue #21: the Qualcomm (QNN) back end's partitioner, preprocess and spec helpers.
    "executorch.backends.qualcomm.partition.qnn_partitioner",
    "executorch.backends.qualcomm.qnn_preprocess",
    "executorch.backends.qualcomm.utils.utils",
]

#: Modules the closure stops at (a module and everything under it).
CUT = (
    "executorch.devtools",
    "executorch.extension.flat_tensor",
    "executorch.extension.llm",
    "executorch.extension.pytree.pybindings",
    "executorch.exir._serialize._program",
    "executorch.exir._serialize._serialize",
    "executorch.exir._serialize._flatbuffer",
    "executorch.exir._serialize._flatbuffer_program",
    "executorch.exir._serialize.generated",
    "executorch.exir._serialize.padding",
    "executorch.exir._serialize.generate_program",
    # Issue #21 (module docstring): the SDK downloader and the torchao-bound MSE search.
    "executorch.backends.qualcomm.scripts",
    "executorch.backends.qualcomm._passes.seq_mse",
)

#: Data files the vendored modules read (by `importlib.resources`), beside the
#: closure's `.py` files. edge.yaml is not copied: it becomes edge.json.
DATA = [
    # Issue #21: the schema of the Qualcomm back end's compile options, which
    # `qc_schema_serialize` hands to the linked flatbuffers parser.
    "backends/qualcomm/serialization/qc_compiler_spec.fbs",
]

RENAME = re.compile(r"(?<![\w.])executorch(?=\.(?:exir|backends|extension|devtools)\b)")

P = PREFIX

#: (path under executorch/, old, new, count). `old` is matched after the rename.
PATCHES = [
    # ruamel.yaml: not a torchnative dependency. edge.yaml is loaded once at
    # import; the vendor step converts it to JSON with ruamel's safe loader.
    ("exir/dialects/edge/_ops.py",
     "from ruamel.yaml import YAML\n",
     "import json  # torchnative: edge.json in place of ruamel.yaml (scripts/vendor/vendor_exir.py)\n",
     1),
    ("exir/dialects/edge/_ops.py",
     '    yaml = YAML(typ="safe")\n'
     '    edge_yaml = resources.read_text(edge_package, "edge.yaml", encoding="utf-8")\n'
     '    edge_dialect_yaml_info = yaml.load(edge_yaml)\n',
     '    edge_dialect_yaml_info = json.loads(\n'
     '        resources.read_text(edge_package, "edge.json", encoding="utf-8")\n'
     '    )\n',
     1),
    # tabulate: not a torchnative dependency; it formats one report string.
    ("exir/backend/utils.py",
     "from tabulate import tabulate\n",
     "try:\n"
     "    from tabulate import tabulate\n"
     "except ImportError:  # torchnative: tabulate is not a dependency\n"
     f"    from {P}._torchnative import tabulate\n",
     1),
    # torchao: not a torchnative dependency. Its two predicates, copied.
    ("backends/xnnpack/utils/utils.py",
     "from torchao.quantization.pt2e.utils import _is_conv_node, _is_conv_transpose_node\n",
     "try:\n"
     "    from torchao.quantization.pt2e.utils import _is_conv_node, _is_conv_transpose_node\n"
     "except ImportError:  # torchnative: torchao is not a dependency\n"
     f"    from {P}._torchnative import _is_conv_node, _is_conv_transpose_node\n",
     1),
    # torchao again: the partitioner asks every config for its original op
    # (`ops_to_not_decompose`), and the three affine q/dq configs import torchao
    # to answer. Without torchao no torchao op can be in the graph, so there is
    # nothing to keep from decomposition: None, the answer of a config with no op.
    ("backends/xnnpack/partition/config/quant_affine_configs.py",
     "        import torchao.quantization.quant_primitives  # noqa\n",
     "        try:\n"
     "            import torchao.quantization.quant_primitives  # noqa\n"
     "        except ImportError:  # torchnative: torchao is not a dependency\n"
     "            return None\n",
     3),
    # numpy: not a torchnative dependency; `np.isclose` on two scalars.
    ("backends/xnnpack/partition/config/generic_node_configs.py",
     "import numpy as np\n",
     "try:\n"
     "    import numpy as np\n"
     "except ImportError:  # torchnative: numpy is not a dependency\n"
     f"    from {P}._torchnative import numpy_isclose_only as np\n",
     1),
    # flatc: never started by torchnative. The payload is serialised by
    # torch._C._et_serialize_xnnpack (R5-S1).
    ("backends/xnnpack/serialization/xnnpack_graph_serialize.py",
     f"from {P}.exir._serialize._flatbuffer import _flatc_compile\n",
     f"from {P}._torchnative import flatc_refused as _flatc_compile\n",
     1),
    ("backends/xnnpack/serialization/xnnpack_graph_serialize.py",
     "def serialize_xnnpack_binary(\n",
     f"from {P}._torchnative import serialize_xnnpack_binary  # noqa: E402,F811\n"
     "\n"
     "\n"
     "def _upstream_serialize_xnnpack_binary(\n",
     1),
    # The .ptd serializer is not vendored: a stand-in that refuses by name.
    ("exir/program/_program.py",
     f"        from {P}.extension.flat_tensor.serialize.serialize import (\n"
     "            FlatTensorConfig,\n"
     "            FlatTensorSerializer,\n"
     "        )\n",
     f"        from {P}.exir._serialize._serialize import (  # torchnative: no .ptd serializer\n"
     "            FlatTensorConfig,\n"
     "            FlatTensorSerializer,\n"
     "        )\n",
     2),
    # Issue #443: exir deep-copies every partition (weights included) into one
    # list before preprocessing any; on the Flip4 that was 333 copies of
    # SmolLM2's partitions alive at once. Each is now copied as it is read.
    ("exir/backend/backend_api.py",
     'def lower_all_submodules_to_backend(\n',
     'class _DeepcopyOnRead:  # torchnative: issue #443\n    """The partitions of one method, each deep-copied when it is read, not all\n    up front: a backend\'s `preprocess` then holds one copy (weights included)\n    at a time instead of every partition\'s at once."""\n\n    def __init__(self, nodes):\n        self._nodes = nodes\n\n    def __len__(self):\n        return len(self._nodes)\n\n    def __iter__(self):\n        for node in self._nodes:\n            yield copy.deepcopy(node.meta["submodule_program"])\n\n    def __getitem__(self, i):\n        if isinstance(i, slice):\n            return [copy.deepcopy(n.meta["submodule_program"]) for n in self._nodes[i]]\n        return copy.deepcopy(self._nodes[i].meta["submodule_program"])\n\n\ndef lower_all_submodules_to_backend(\n',
     1),
    ("exir/backend/backend_api.py",
     '    method_to_partitioned_program = {\n        method_name: [\n            # perform deep copy here in case backends change graph inside preprocess method\n            copy.deepcopy(node.meta["submodule_program"])\n            for node in call_submodule_nodes\n        ]\n        for method_name, call_submodule_nodes in method_to_submodules_nodes.items()\n    }\n',
     '    method_to_partitioned_program = {\n        # perform deep copy here in case backends change graph inside preprocess method\n        # torchnative (#443): one partition at a time, as preprocess reads it\n        method_name: _DeepcopyOnRead(call_submodule_nodes)\n        for method_name, call_submodule_nodes in method_to_submodules_nodes.items()\n    }\n',
     1),
    # Issue #443: XNNPACK's preprocess copied each delegated weight into a
    # Python bytes twice (once to hash it, once for the named-data store): 540
    # MB of bytes for SmolLM2-135M float32, which the free-threaded build's
    # allocator kept resident on the Flip4 after they were freed. The store
    # now holds `TensorBytes`, the tensor's storage read in place.
    ("backends/xnnpack/operators/node_visitor.py",
     '        size = const_val.untyped_storage().nbytes()\n        array_type = ctypes.c_char * size\n        array = ctypes.cast(\n            const_val.untyped_storage().data_ptr(),\n            ctypes.POINTER(array_type),\n        ).contents\n\n        check_or_raise(\n            size > 0,\n            f"Serializing constant data node {tensor} but tensor value has no bytes",\n        )\n        sha256_hash = hashlib.sha256(bytes(array))\n        named_key = sha256_hash.hexdigest()\n\n        size = const_val.untyped_storage().nbytes()\n',
     '        # torchnative (#443): the weight is read where the tensor holds it,\n        # not copied into bytes (twice: once to hash, once to keep), and its\n        # storage is asked for once (the shim\'s is a snapshot on every call).\n        from torchnative.export.et_serialize import TensorBytes\n\n        array = TensorBytes(const_val)\n        size = len(array)\n\n        check_or_raise(\n            size > 0,\n            f"Serializing constant data node {tensor} but tensor value has no bytes",\n        )\n        sha256_hash = hashlib.sha256(array)\n        named_key = sha256_hash.hexdigest()\n\n',
     1),
    ("backends/xnnpack/operators/node_visitor.py",
     '        self._named_data_store.add_named_data(\n            named_key,\n            bytes(array),\n            alignment=CONSTANT_TENSOR_ALIGNMENT,\n',
     '        self._named_data_store.add_named_data(\n            named_key,\n            array,  # torchnative (#443)\n            alignment=CONSTANT_TENSOR_ALIGNMENT,\n',
     1),
    # Issue #443, the first call's time on the Flip4 (profiled 2026-12-12). Two XNNPACK
    # passes built the readable text of every delegate's graph as the argument of
    # a logger.debug nobody reads, four times per delegate. Under the shim on
    # Android that text's code path also retries an import that fails
    # (torch.distributed) for every node: 22% of the samples.
    ('backends/xnnpack/_passes/convert_to_sdpa.py',
     '        logger.debug(graph_module.print_readable(print_output=False))\n',
     '        if logger.isEnabledFor(logging.DEBUG):  # torchnative (#443)\n            logger.debug(graph_module.print_readable(print_output=False))\n',
     2),
    ('backends/xnnpack/_passes/convert_to_linear.py',
     '        logger.debug(graph_module.print_readable(print_output=False))\n',
     '        if logger.isEnabledFor(logging.DEBUG):  # torchnative (#443)\n            logger.debug(graph_module.print_readable(print_output=False))\n',
     2),
    # Issue #443: exir sorted the whole graph after every partition with a copy
    # of every node and a recompile (20% of the Flip4's samples).
    # `legalize_graph_in_place` (in `_torchnative.py`) gives the same order by
    # moving the nodes, and the module is recompiled once after the last one.
    ('exir/lowered_backend_module.py',
     '    if not skip_legalize_graph:\n        legalize_graph(gm)\n',
     '    if not skip_legalize_graph:\n        # torchnative (#443): the same order, with the nodes moved and not copied\n        from torchnative._vendor.executorch._torchnative import legalize_graph_in_place\n\n        legalize_graph_in_place(gm)\n',
     1),
    ('exir/backend/backend_api.py',
     '    created_submodule_nodes = {key: [] for key in backend_id_to_submodule_name.keys()}\n',
     '    # torchnative (#443): legalize_graph recompiled after every partition; once is enough\n    tagged_graph_module.recompile()\n\n    created_submodule_nodes = {key: [] for key in backend_id_to_submodule_name.keys()}\n',
     1),
    # Issue #443: the XNNPACK group partitioner walked each external user's
    # transitive closure in Python to look for the merged partition; that walk
    # was 57 of 354 profiled seconds of SmolLM2-135M's lowering (host,
    # 2026-12-09). `set.isdisjoint` gives the same answer, read in C, and the
    # emitted program is byte for byte the same (sha256 measured equal).
    ("exir/backend/canonical_partitioners/group_partitioner.py",
     "            if any(n in combined_nodes for n in downstream_nodes):\n",
     "            # torchnative (#443): a C-level set test, not a Python walk of the closure\n"
     "            if not combined_nodes.isdisjoint(downstream_nodes):\n",
     1),
    ("exir/program/_program.py",
     f"    from {P}.devtools.etrecord import ETRecord\n"
     "\n"
     "    return ETRecord()\n",
     f"    from {P}._torchnative import etrecord_refused\n"
     "\n"
     "    return etrecord_refused()\n",
     1),
    # ---------------------------------------------------------------- issue #21
    # The Qualcomm back end. torchao: not a torchnative dependency. Without it
    # no torchao operator can be in a graph, so the four places that name
    # `torchao.quantize_affine` / `dequantize_affine` name nothing.
    ("backends/qualcomm/builders/node_visitor.py",
     "        per_block_encoding = {\n"
     "            exir_ops.edge.torchao.quantize_affine.default,\n"
     "            exir_ops.edge.torchao.dequantize_affine.default,\n"
     "        }\n",
     "        per_block_encoding = set()  # torchnative: no torchao, so no torchao operator\n",
     1),
    ("backends/qualcomm/_passes/qnn_pass_manager.py",
     "        node_visitor.q_ops.add(exir_ops.edge.torchao.quantize_affine.default)\n"
     "        node_visitor.dq_ops.add(exir_ops.edge.torchao.dequantize_affine.default)\n",
     "        del node_visitor, exir_ops  # torchnative: no torchao, so no torchao operator to add\n",
     1),
    ("backends/qualcomm/partition/utils.py",
     "        torch.ops.torchao.quantize_affine.default,\n"
     "        torch.ops.torchao.dequantize_affine.default,\n",
     "",
     1),
    ("backends/qualcomm/_passes/convert_linear_to_conv2d.py",
     "        self.per_block_dq = torch.ops.torchao.dequantize_affine.default\n",
     "        self.per_block_dq = None  # torchnative: no torchao, so no node has this target\n",
     1),
    # The new node is `view_copy`, and upstream computes its value with
    # `Tensor.reshape`, a view. When the argument's value is a constant fake
    # tensor, the fake mode runs the real operator and converts the result,
    # and converting a real *view* asks the shim for its creation meta, which
    # the shim does not record for it (Galaxy Z Flip4, 2026-12-13: "Expected
    # meta != nullptr"). The node's own operator gives the same shape and
    # dtype and no view.
    ("backends/qualcomm/_passes/expand_broadcast_tensor_shape.py",
     '                            reshape_node.meta["val"] = reshape_node.meta["val"].reshape(\n'
     "                                new_rank\n"
     "                            )\n",
     '                            reshape_node.meta["val"] = torch.ops.aten.view_copy.default(\n'
     '                                reshape_node.meta["val"], new_rank\n'
     "                            )\n",
     1),
    # torchao's attribute-name helper, copied into _torchnative.py.
    *[(f"backends/qualcomm/_passes/{name}.py",
       "from torchao.quantization.pt2e.utils import get_new_attr_name_with_prefix\n",
       f"from {P}._torchnative import get_new_attr_name_with_prefix\n",
       1)
      for name in ("convert_linear_to_conv2d", "decompose_remainder", "decompose_var",
                   "lift_constant_scalar_operands")],
    # SeqMSE is cut (CUT): it searches quantization encodings with torchao.
    ("backends/qualcomm/_passes/__init__.py", "from .seq_mse import SeqMSE\n", "", 1),
    ("backends/qualcomm/_passes/__init__.py", "    SeqMSE,\n", "", 1),
    # tabulate again: one report table of `utils.draw_graph`'s sibling.
    ("backends/qualcomm/utils/utils.py",
     "from tabulate import tabulate\n",
     "try:\n"
     "    from tabulate import tabulate\n"
     "except ImportError:  # torchnative: tabulate is not a dependency\n"
     f"    from {P}._torchnative import tabulate\n",
     1),
    # `skip_annotation` quantizes a subgraph with torchao: guarded, by name.
    ("backends/qualcomm/utils/utils.py",
     "    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e\n",
     "    try:\n"
     "        from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e\n"
     "    except ImportError as exc:  # torchnative: torchao is not a dependency\n"
     "        raise ImportError(\"skip_annotation quantizes with torchao, which torchnative does not ship\") from exc\n",
     1),
    # `dump_context_from_pte` reads a .pte back; the reader is torchnative's.
    ("backends/qualcomm/utils/utils.py",
     f"    from {P}.exir._serialize._program import deserialize_pte_binary\n",
     f"    from {P}.exir._serialize._program import deserialize_pte_binary  # torchnative's (AUTHORED)\n",
     1),
    # The compile options go to flatbuffer and back through flatc upstream
    # (`_flatc_compile`, `_flatc_decompile`, two temporary directories). Here
    # both are the flatbuffers parser linked into torch._C, on the same schema
    # text: `_et_flatc_json_to_binary` is `flatc --binary`, and
    # `_et_flatc_binary_to_json` is `flatc --json --defaults-json --strict-json
    # --raw-binary` with the buffer verified first.
    ("backends/qualcomm/serialization/qc_schema_serialize.py",
     "import os\nimport tempfile\n\n",
     "\n",
     1),
    ("backends/qualcomm/serialization/qc_schema_serialize.py",
     f"from {P}.exir._serialize._flatbuffer import _flatc_compile, _flatc_decompile\n",
     "",
     1),
    ("backends/qualcomm/serialization/qc_schema_serialize.py",
     "def _convert_to_flatbuffer(obj, schema: str):\n"
     "    obj_json = json.dumps(obj, cls=_DataclassEncoder)\n"
     "    with tempfile.TemporaryDirectory() as d:\n"
     "        schema_path = os.path.join(d, f\"{schema}.fbs\")\n"
     "        with open(schema_path, \"wb\") as schema_file:\n"
     "            schema_file.write(\n"
     "                _resources.read_binary(serialization_package, f\"{schema}.fbs\")\n"
     "            )\n"
     "        json_path = os.path.join(d, f\"{schema}.json\")\n"
     "        with open(json_path, \"wb\") as json_file:\n"
     "            json_file.write(obj_json.encode(\"ascii\"))\n"
     "\n"
     "        _flatc_compile(d, schema_path, json_path)\n"
     "        output_path = os.path.join(d, f\"{schema}.bin\")\n"
     "        with open(output_path, \"rb\") as output_file:\n"
     "            return output_file.read()\n"
     "\n"
     "\n"
     "def _convert_to_object(flatbuffers: bytes, obj_type, schema: str):\n"
     "    with tempfile.TemporaryDirectory() as d:\n"
     "        json_path = os.path.join(d, f\"{schema}.json\")\n"
     "        schema_path = os.path.join(d, f\"{schema}.fbs\")\n"
     "        bin_path = os.path.join(d, f\"{schema}.bin\")\n"
     "        with open(schema_path, \"wb\") as schema_file:\n"
     "            schema_file.write(\n"
     "                _resources.read_binary(serialization_package, f\"{schema}.fbs\")\n"
     "            )\n"
     "        with open(bin_path, \"wb\") as bin_file:\n"
     "            bin_file.write(flatbuffers)\n"
     "\n"
     "        _flatc_decompile(d, schema_path, bin_path, [\"--raw-binary\"])\n"
     "        with open(json_path, \"rb\") as output_file:\n"
     "            return _json_to_dataclass(json.load(output_file), obj_type)\n",
     "def _schema_text(schema: str) -> str:\n"
     "    return _resources.read_binary(serialization_package, f\"{schema}.fbs\").decode(\"utf-8\")\n"
     "\n"
     "\n"
     "def _convert_to_flatbuffer(obj, schema: str):\n"
     "    # torchnative: the flatbuffers parser linked into torch._C, no flatc and no file.\n"
     "    import torch\n"
     "\n"
     "    obj_json = json.dumps(obj, cls=_DataclassEncoder)\n"
     "    return bytes(torch._C._et_flatc_json_to_binary(\n"
     "        _schema_text(schema), obj_json, f\"{schema}.fbs\", f\"{schema}.json\"))\n"
     "\n"
     "\n"
     "def _convert_to_object(flatbuffers: bytes, obj_type, schema: str):\n"
     "    import torch\n"
     "\n"
     "    text = torch._C._et_flatc_binary_to_json(_schema_text(schema), bytes(flatbuffers), f\"{schema}.fbs\")\n"
     "    return _json_to_dataclass(json.loads(text), obj_type)\n",
     1),
]

PKG_INIT = '''"""Upstream code vendored into torchnative (see each subpackage's README.md)."""
'''

ROOT_INIT = '''"""exir's passes from ExecuTorch v1.4.1, vendored by scripts/vendor/vendor_exir.py (issue #423, R5-V).

Not an `executorch` package: every module here is named
`torchnative._vendor.executorch.*`, so an installed executorch is never shadowed.
The serializer is torchnative's Rust one (`torchnative.export.et_serialize`).
README.md says what is in the tree and what was changed.
"""
'''

TORCHNATIVE_PY = '''"""What the vendored exir needs from torchnative in place of its third-party imports.

Written by scripts/vendor/vendor_exir.py (issue #423, R5-V). Each name stands in
for one import of a package torchnative does not depend on, or for a step
torchnative does not run; the PATCHES list of the script says which import.
"""

import torch


def tabulate(rows, headers=(), tablefmt=None, **_kwargs):
    """`tabulate.tabulate`'s plain layout, for exir's delegation report text.

    Columns are left-aligned and separated by two spaces, with a dashed rule
    under the headers. The text is not byte-equal to tabulate's own formats;
    it only feeds a human-readable report."""
    table = [[str(c) for c in headers]] if headers else []
    table += [[str(c) for c in row] for row in rows]
    if not table:
        return ""
    width = [max(len(r[i]) if i < len(r) else 0 for r in table) for i in range(max(len(r) for r in table))]
    lines = ["  ".join(c.ljust(width[i]) for i, c in enumerate(r)).rstrip() for r in table]
    if headers:
        lines.insert(1, "  ".join("-" * w for w in width))
    return "\\n".join(lines)


def get_new_attr_name_with_prefix(prefix):
    """torchao 0.18.0 `torchao/quantization/pt2e/utils.py::get_new_attr_name_with_prefix`,
    copied (issue #21: four passes of the Qualcomm back end name their new constants with it)."""
    prefix = prefix.replace(".", "_")

    def get_new_attr_name(module):
        def get_attr_name(i):
            return prefix + str(i)

        i = 0
        attr_name = get_attr_name(i)
        while hasattr(module, attr_name):
            i += 1
            attr_name = get_attr_name(i)
        return attr_name

    return get_new_attr_name


def _is_conv_node(n):
    """torchao 0.18.0 `torchao/quantization/pt2e/utils.py::_is_conv_node`, copied."""
    return n.op == "call_function" and n.target in [
        torch.ops.aten.conv1d.default,
        torch.ops.aten.conv1d.padding,
        torch.ops.aten.conv2d.default,
        torch.ops.aten.conv2d.padding,
        torch.ops.aten.conv3d.default,
        torch.ops.aten.conv3d.padding,
    ]


def _is_conv_transpose_node(n):
    """torchao 0.18.0 `torchao/quantization/pt2e/utils.py::_is_conv_transpose_node`, copied."""
    return n.op == "call_function" and n.target in [
        torch.ops.aten.conv_transpose1d,
        torch.ops.aten.conv_transpose1d.default,
        torch.ops.aten.conv_transpose2d,
        torch.ops.aten.conv_transpose2d.input,
    ]


class numpy_isclose_only:  # noqa: N801 - stands in for the module name `np`
    """`numpy.isclose` for two real scalars, numpy's formula and defaults:
    `abs(a - b) <= atol + rtol * abs(b)`, NaN never close (equal_nan=False),
    equal infinities close."""

    @staticmethod
    def isclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
        a, b = float(a), float(b)
        if a != a or b != b:
            return equal_nan and a != a and b != b
        if a in (float("inf"), float("-inf")) or b in (float("inf"), float("-inf")):
            return a == b
        return abs(a - b) <= atol + rtol * abs(b)


def flatc_refused(*_args, **_kwargs):
    raise NotImplementedError(
        "flatc: torchnative never starts flatc; the XNNPACK payload is serialised by "
        "torch._C._et_serialize_xnnpack (issue #423, R5-S1)")


def serialize_xnnpack_binary(xnnpack_graph, constant_data_bytes):
    """exir's `serialize_xnnpack_binary`, computed by torchnative's Rust serializer."""
    from torchnative.export import et_serialize

    return et_serialize.serialize_xnnpack_binary(xnnpack_graph, constant_data_bytes)


def etrecord_refused():
    raise NotImplementedError(
        "ETRecord: executorch.devtools is not part of torchnative's vendored exir (issue #423, R5-V)")


def legalize_graph_in_place(gm):
    """`torch.fx.passes.tools_common.legalize_graph`'s order, without its copy (issue #443).

    Upstream's function builds a new graph with a copy of every node and gives
    it to the module, which recompiles. exir calls it once per partition, on
    the whole graph: 215 times over about 5000 nodes for SmolLM2-135M. This
    computes the same order with the same queue and moves the nodes to it. Each
    node's users are then put in that order too, as the copy's would be, since
    the next call's order depends on it. The program emitted is byte for byte
    the same."""
    import collections
    import operator

    prioritized = [
        operator.add, operator.mul, operator.sub, operator.floordiv, operator.truediv, operator.mod,
        operator.le, operator.lt, operator.ge, operator.gt, operator.eq, operator.ne,
        torch.ops.aten.sym_constrain_range.default,
        torch.ops.aten.sym_constrain_range_for_size.default,
        torch.ops.aten._assert_async.msg,
        torch.ops.aten.scalar_tensor.default,
        torch.ops.aten._assert_scalar.default,
    ]
    graph = gm.graph
    nodes = list(graph.nodes)
    indeg = dict.fromkeys(nodes, 0)
    for node in nodes:
        for user in node.users:
            indeg[user] += 1
    queue = collections.deque(node for node in nodes if indeg[node] == 0)
    order = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for user in cur.users:
            indeg[user] -= 1
            if indeg[user] == 0:
                if user.op == "call_function" and user.target in prioritized:
                    queue.appendleft(user)
                else:
                    queue.append(user)
    if len(order) < len(nodes):
        raise RuntimeError(
            f"Input graph has cycles, unable to add {[node for node in indeg if indeg[node] != 0]}")
    position = {}
    root = graph._root
    for index, node in enumerate(order):
        root.prepend(node)
        position[node] = index
    for node in order:
        if len(node.users) > 1:
            users = sorted(node.users, key=position.__getitem__)
            node.users.clear()
            node.users.update(dict.fromkeys(users))
    return gm
'''

QNN_INIT = '''"""The Qualcomm (QNN) back end's ahead-of-time half (issue #21).

Written by scripts/vendor/vendor_exir.py in place of upstream's
`backends/qualcomm/__init__.py`, which downloads the Qualcomm AI Runtime SDK when
it is imported and requires py-cpuinfo. Nothing is downloaded here: the Qualcomm
libraries (libQnnHtp.so and the others) are found where the application put
them, and a build without them says so when the back end is asked for.
"""
'''

QNN_PYTHON_INIT = '''"""The package upstream's CMake builds `PyQnnManagerAdaptor` into (issue #21).

Here it holds one module of that name, written by scripts/vendor/vendor_exir.py,
which stands for the extension installed in `torchnative._qnn`.
"""
'''

QNN_ADAPTOR = '''"""`PyQnnManagerAdaptor`, the Qualcomm back end's pybind11 extension (issue #21).

Written by scripts/vendor/vendor_exir.py. Upstream builds the extension into this
package; torchnative builds it for Android, once per Python version
(scripts/vendor/build_qnn_adaptor.py), and installs it in `torchnative._qnn`, so
that this generated tree holds no binary. Importing this module gives that
extension itself: every `import ...python.PyQnnManagerAdaptor as PyQnnManager` of
the tree binds the extension module. Where the extension is not installed (every
platform but Android) the import raises ImportError, which
`torchnative.export.et_qnn.refusal` reports as the reason.
"""

import sys

from torchnative._qnn import PyQnnManagerAdaptor as _extension

sys.modules[__name__] = _extension
'''

SERIALIZE_INIT = f'''"""exir's `_serialize` package, as torchnative vendors it (issue #423, R5-V).

Upstream's `__init__.py` re-exports three names from `_program.py`; this one
does the same from torchnative's `_program.py`, whose serializer is the Rust one.
"""

from {P}.exir._serialize._program import (
    deserialize_pte_binary as _deserialize_pte_binary,
    PTEFile as _PTEFile,
    serialize_pte_binary as _serialize_pte_binary,
)

# Internal APIs that should not be used outside of exir.
__all__ = [
    "_deserialize_pte_binary",
    "_serialize_pte_binary",
    "_PTEFile",
]
'''

SERIALIZE_PROGRAM = f'''"""exir's `_serialize/_program.py`, as torchnative vendors it (issue #423, R5-V).

`PTEFile` is upstream's dataclass, copied. `serialize_pte_binary` keeps upstream's
signature and returns upstream's `Cord`; the bytes come from
`torch._C._et_serialize_pte` (R5-S1), which equals upstream's serializer byte for
byte (tests/export/test_et_serialize.py). Reading a program back
(`deserialize_pte_binary`) is not vendored and refuses by name.
"""

from dataclasses import dataclass
from typing import List, Optional

from {P}.exir._serialize._cord import Cord
from {P}.exir._serialize._named_data_store import NamedDataStoreOutput
from {P}.exir.schema import Buffer, Program


@dataclass
class PTEFile:
    """
    Wraps together the data required to serialize into a PTE file.
    """

    program: Program
    # TODO(lfq): add constant data (currently restored in the program)
    # TODO(lfq): update this to List[bytes]
    mutable_data: Optional[List[Buffer]] = None
    named_data: Optional[NamedDataStoreOutput] = None


def serialize_pte_binary(
    pte_file: PTEFile,
    *,
    extract_delegate_segments: bool = False,
    segment_alignment: int = 128,
    constant_tensor_alignment: Optional[int] = None,
    delegate_alignment: Optional[int] = None,
) -> Cord:
    from torchnative.export import et_serialize

    return Cord(
        et_serialize.serialize_pte_bytes(
            pte_file,
            extract_delegate_segments=extract_delegate_segments,
            segment_alignment=segment_alignment,
            constant_tensor_alignment=constant_tensor_alignment,
            delegate_alignment=delegate_alignment,
        )
    )


def deserialize_pte_binary(program_data):
    raise NotImplementedError(
        "deserialize_pte_binary: reading a program back is not part of torchnative's "
        "vendored exir (issue #423, R5-V)")
'''

SERIALIZE_SERIALIZE = f'''"""exir's `_serialize/_serialize.py`, as torchnative vendors it (issue #423, R5-V).

`serialize_for_executorch` keeps upstream's signature and its program half,
transcribed: the PTE file is the program, its mutable data and the named data
destined for it. The other half, external weights written to `.ptd` files by the
flat-tensor serializer, is not vendored: a program that has any refuses by name.
`FlatTensorConfig` and `FlatTensorSerializer` stand in for the names
`exir/program/_program.py` constructs; the serializer refuses if it is used.
"""

from typing import Dict, Optional, Tuple

from {P}.exir._serialize._cord import Cord
from {P}.exir._serialize._named_data_store import NamedDataStoreOutput
from {P}.exir._serialize._program import PTEFile, serialize_pte_binary
from {P}.exir._serialize.data_serializer import DataSerializer

_PTD = ("external weights (.ptd files, the flat-tensor serializer) are not part of "
        "torchnative's vendored exir (issue #423, R5-V)")


class FlatTensorConfig:
    def __init__(self, segment_alignment: int = 128, *args, **kwargs) -> None:
        self.segment_alignment = segment_alignment


class FlatTensorSerializer(DataSerializer):
    def __init__(self, config: Optional[FlatTensorConfig] = None) -> None:
        self.config = config

    def serialize(self, data):
        raise NotImplementedError("FlatTensorSerializer.serialize: " + _PTD)

    def deserialize(self, blob):
        raise NotImplementedError("FlatTensorSerializer.deserialize: " + _PTD)


def serialize_for_executorch(
    emitter_output,
    config,
    data_serializer: DataSerializer,
    named_data_store: Optional[NamedDataStoreOutput] = None,
) -> Tuple[Cord, Dict[str, Cord]]:
    """Serialize the output from Emitter into ExecuTorch artifacts; PTE and PTD files."""

    # Serialize PTE file.
    pte_named_data = None
    if (
        named_data_store is not None
        and len(named_data_store.buffers) > 0
        and len(named_data_store.pte_data) > 0
    ):
        # Create a separate NamedDataStoreOutput with only pte_data; exclude
        # external_data, which shouldn't be serialized with the PTE file.
        if len(named_data_store.external_data) == 0:
            pte_named_data = named_data_store
        else:
            pte_named_data = NamedDataStoreOutput(
                buffers=named_data_store.buffers,
                pte_data=named_data_store.pte_data,
                external_data={{}},
            )
    pte: Cord = serialize_pte_binary(
        pte_file=PTEFile(
            program=emitter_output.program,
            mutable_data=emitter_output.mutable_data,
            named_data=pte_named_data,
        ),
        extract_delegate_segments=config.extract_delegate_segments,
        segment_alignment=config.segment_alignment,
        constant_tensor_alignment=config.constant_tensor_alignment,
        delegate_alignment=config.delegate_alignment,
    )

    # Early exit if no external weights.
    if len(emitter_output.external_constant_map) == 0 and (
        named_data_store is None or len(named_data_store.external_data) == 0
    ):
        return pte, {{}}

    raise NotImplementedError("serialize_for_executorch: " + _PTD)
'''

README = f"""# exir's passes, vendored (torchnative)

ExecuTorch {TAG} (commit {COMMIT}), the Python modules its lowering path
imports, without its serializer. Written by `scripts/vendor/vendor_exir.py`;
never edit it by hand: change the script and re-run it, then
`python scripts/vendor/vendor_exir.py --check`.

Issue #423, step R5-V. The owner's direction (2026-11-21, option (c)): the
serializer step is re-implemented in Rust and only exir's passes are vendored,
so no executorch Python package goes into the wheel. How the subset is chosen and
changed is an agent proposal (docs/devices/ETDEVICE.md section 5).

* Package name: `torchnative._vendor.executorch`. `import executorch` is never
  answered from here.
* Serializer: `exir/_serialize/` holds upstream's `_cord.py`, `_dataclass.py`,
  `_named_data_store.py` and `data_serializer.py`, and torchnative's
  `__init__.py`, `_program.py` and `_serialize.py`, which call the Rust
  serializer (`torchnative/export/et_serialize.py`).
* Not vendored: devtools, the `.ptd` (flat-tensor) serializer, the LLM
  extension, the pytree C++ bindings, flatc. Each refuses by name if reached.
* Third-party imports removed: ruamel.yaml (`edge.yaml` is `edge.json`),
  tabulate, torchao, numpy and flatbuffers (`_torchnative.py` holds what
  replaces each).

MANIFEST.tsv lists every file, its kind, sha256 and size, and for files derived
from upstream the upstream sha256. LICENSE is upstream's.
"""


class Refusal(Exception):
    """A named refusal: printed as-is, exit code 2."""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git(src, *args):
    done = subprocess.run(["git", "-C", str(src), *args], capture_output=True)
    if done.returncode != 0:
        raise Refusal(f"vendor_exir: refusing: `git {' '.join(args)}` failed in {src}:\n"
                      f"{done.stderr.decode(errors='replace')}")
    return done.stdout.decode()


def verify_source(src):
    if not (src / "exir" / "__init__.py").is_file() or not (src / "backends" / "xnnpack").is_dir():
        raise Refusal(f"vendor_exir: refusing: {src} is not an ExecuTorch checkout (no exir/__init__.py)")
    head = git(src, "rev-parse", "HEAD").strip()
    if head != COMMIT:
        raise Refusal(f"vendor_exir: refusing: {src} is at commit {head}, not ExecuTorch {TAG} "
                      f"({COMMIT}). Nothing was written.")
    dirty = git(src, "status", "--porcelain", "--untracked-files=no").strip()
    if dirty:
        raise Refusal(f"vendor_exir: refusing: {src} has modified tracked files, so it is not "
                      f"{TAG} as published:\n{dirty}")


def is_cut(mod):
    return any(mod == c or mod.startswith(c + ".") for c in CUT)


def module_path(src, mod):
    """`executorch.a.b` -> the checkout's `a/b.py` or `a/b/__init__.py` (relative), or None."""
    parts = mod.split(".")[1:]
    if not parts:
        return None
    for rel in ("/".join(parts) + ".py", "/".join(parts) + "/__init__.py"):
        if (src / rel).is_file():
            return rel
    return None


def imports_of(mod, rel, text):
    """Every module an `import` statement in `text` names (absolute), with its line."""
    tree = ast.parse(text, filename=rel)
    pkg = mod if rel.endswith("__init__.py") else mod.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield node.lineno, a.name, False
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg.split(".")
                base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
                name = ".".join(base + ([node.module] if node.module else []))
            else:
                name = node.module or ""
            yield node.lineno, name, False
            for a in node.names:
                yield node.lineno, name + "." + a.name, True


def closure(src):
    """The relative paths of the closure, and the (file, line, module) edges into CUT."""
    seen, todo, edges = {}, list(ENTRIES), set()
    while todo:
        mod = todo.pop()
        if mod in seen or not mod.startswith("executorch") or is_cut(mod):
            continue
        rel = module_path(src, mod)
        if rel is None:
            continue
        seen[mod] = rel
        parts = mod.split(".")
        todo += [".".join(parts[:i]) for i in range(2, len(parts))]
        for line, name, maybe_attr in imports_of(mod, rel, (src / rel).read_text(encoding="utf-8")):
            if not name.startswith("executorch."):
                continue
            if is_cut(name):
                if not maybe_attr or module_path(src, name) is not None:
                    edges.add((rel, line, name))
            else:
                todo.append(name)
    return sorted(set(seen.values())), sorted(edges)


def rename(text):
    return RENAME.sub(PREFIX, text)


def apply_patches(rel, text):
    for path, old, new, count in PATCHES:
        if path != rel:
            continue
        found = text.count(old)
        if found != count:
            raise Refusal(f"vendor_exir: refusing: a patch for {rel} expects {count} occurrence(s) "
                          f"of {old.splitlines()[0]!r} and found {found}")
        text = text.replace(old, new)
    return text


def edge_json(src):
    """edge.yaml as JSON. exir loads it with ruamel.yaml's safe loader (YAML 1.2); where ruamel
    is absent PyYAML's safe loader (YAML 1.1) is used, and MANIFEST.tsv's sha256 of edge.json is
    what says the two read this file alike (`--check`, fetch_upstream.py)."""
    text = (src / "exir/dialects/edge/edge.yaml").read_text(encoding="utf-8")
    try:
        from ruamel.yaml import YAML
        data = YAML(typ="safe").load(text)
    except ImportError:
        try:
            import yaml
        except ImportError as exc:
            raise Refusal("vendor_exir: refusing: neither ruamel.yaml nor yaml (PyYAML) is importable in "
                          "this interpreter; edge.json is made from edge.yaml with one of them") from exc
        data = yaml.safe_load(text)
    return (json.dumps(data, indent=1, ensure_ascii=True) + "\n").encode()


def build(src):
    """{relative path under DEST: (kind, bytes, upstream sha or "")}."""
    verify_source(src)
    files, edges = closure(src)
    authored = {
        "__init__.py": ROOT_INIT,
        "_torchnative.py": TORCHNATIVE_PY,
        "exir/_serialize/__init__.py": SERIALIZE_INIT,
        "exir/_serialize/_program.py": SERIALIZE_PROGRAM,
        "exir/_serialize/_serialize.py": SERIALIZE_SERIALIZE,
        "backends/qualcomm/__init__.py": QNN_INIT,
        "backends/qualcomm/python/__init__.py": QNN_PYTHON_INIT,
        "backends/qualcomm/python/PyQnnManagerAdaptor.py": QNN_ADAPTOR,
    }
    out = {}
    patched_paths = {p[0] for p in PATCHES}
    for rel in files:
        if rel in authored:
            continue
        raw = (src / rel).read_bytes()
        text = raw.decode("utf-8")
        new = rename(text)
        kind = "upstream" if new == text else "renamed"
        if rel in patched_paths:
            new = apply_patches(rel, new)
            kind = "patched"
        out[rel] = (kind, new.encode("utf-8"), sha256(raw))
    unused = patched_paths - set(out)
    if unused:
        raise Refusal(f"vendor_exir: refusing: patches name files outside the closure: {sorted(unused)}")
    # Every edge into CUT must be handled: inside an upstream try/except, a
    # patched file, or a module torchnative authors.
    unhandled = [e for e in edges if e[0] not in authored and e[0] not in patched_paths
                 and not guarded(src, e)]
    if unhandled:
        raise Refusal("vendor_exir: refusing: imports of cut modules nothing handles:\n"
                      + "\n".join(f"  {f}:{ln} {m}" for f, ln, m in unhandled))
    for rel, text in authored.items():
        out[rel] = ("authored", text.encode("utf-8"), "")
    # Package directories upstream leaves without an __init__.py (namespace
    # packages) get an empty one, so setuptools' find_packages keeps them.
    dirs = {str(pathlib.PurePosixPath(r).parent) for r in out}
    for d in sorted(dirs):
        parts = pathlib.PurePosixPath(d).parts
        for i in range(1, len(parts) + 1):
            init = "/".join(parts[:i]) + "/__init__.py"
            if init not in out:
                out[init] = ("authored", b"", "")
    for rel in DATA:
        raw = (src / rel).read_bytes()
        out[rel] = ("upstream", raw, sha256(raw))
    out["exir/dialects/edge/edge.json"] = ("generated", edge_json(src),
                                           sha256((src / "exir/dialects/edge/edge.yaml").read_bytes()))
    lic = (src / "LICENSE").read_bytes()
    out["LICENSE"] = ("upstream", lic, sha256(lic))
    out["README.md"] = ("meta", README.encode("utf-8"), "")
    return out


def guarded(src, edge):
    """Whether the import at `edge` sits inside a `try` whose handler catches ImportError."""
    rel, line, _ = edge
    tree = ast.parse((src / rel).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and node.body[0].lineno <= line <= node.body[-1].end_lineno:
            for h in node.handlers:
                names = []
                if h.type is None:
                    return True
                for t in (h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]):
                    names.append(getattr(t, "id", getattr(t, "attr", "")))
                if {"ImportError", "ModuleNotFoundError", "Exception"} & set(names):
                    return True
    return False


def manifest_bytes(tree):
    lines = ["# kind\tsha256\tsize\tpath\tupstream_sha256"]
    for rel in sorted(tree):
        kind, data, up = tree[rel]
        lines.append(f"{kind}\t{sha256(data)}\t{len(data)}\t{rel}\t{up}")
    return ("\n".join(lines) + "\n").encode()


def write(tree, dest):
    if dest.exists():
        shutil.rmtree(dest)
    for rel, (_, data, _) in tree.items():
        p = dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (dest / MANIFEST).write_bytes(manifest_bytes(tree))
    init = dest.parent / "__init__.py"
    if not init.is_file() or init.read_text() != PKG_INIT:
        init.write_text(PKG_INIT)


def on_disk(dest):
    out = set()
    for root, dirs, names in os.walk(dest):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for n in names:
            if n.endswith((".pyc", ".pyo")) or n == ".DS_Store":
                continue
            out.add(pathlib.Path(root, n).relative_to(dest).as_posix())
    return out


def check(dest=DEST):
    """Problems with the tree at `dest` against its manifest, as a list of strings."""
    problems = []
    man = dest / MANIFEST
    if not man.is_file():
        return [f"{man} is missing"]
    listed = {}
    for ln in man.read_text().splitlines():
        if ln.startswith("#") or not ln.strip():
            continue
        kind, digest, size, rel, _up = ln.split("\t")
        listed[rel] = (kind, digest, int(size))
    for rel, (kind, digest, size) in sorted(listed.items()):
        p = dest / rel
        if not p.is_file():
            problems.append(f"missing: {rel}")
            continue
        data = p.read_bytes()
        if len(data) != size or sha256(data) != digest:
            problems.append(f"changed: {rel} (sha256 {sha256(data)[:12]}, {len(data)} bytes; "
                            f"manifest {digest[:12]}, {size} bytes)")
    extra = on_disk(dest) - set(listed) - {MANIFEST}
    problems += [f"not in the manifest: {rel}" for rel in sorted(extra)]
    pkg_init = dest.parent / "__init__.py"
    if not pkg_init.is_file() or pkg_init.read_text() != PKG_INIT:
        problems.append(f"{pkg_init} is missing or not the script's")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="verify instead of write")
    ap.add_argument("--source", default=os.environ.get("TORCHNATIVE_ET_SRC"),
                    help="ExecuTorch checkout at the pinned commit")
    ns = ap.parse_args(argv)
    try:
        if ns.check:
            problems = check()
            if problems:
                print("vendor_exir --check: FAILED\n  " + "\n  ".join(problems))
                return 1
            print(f"vendor_exir --check: {len(on_disk(DEST)) - 1} files match {MANIFEST}")
            if ns.source:
                tree = build(pathlib.Path(ns.source).resolve())
                scratch = REPO / ".scratch" / "vendor_exir_check"
                write(tree, scratch / "executorch")
                diffs = []
                for rel in sorted(on_disk(scratch / "executorch") | on_disk(DEST)):
                    a, b = scratch / "executorch" / rel, DEST / rel
                    if not a.is_file() or not b.is_file() or a.read_bytes() != b.read_bytes():
                        diffs.append(rel)
                shutil.rmtree(scratch)
                if diffs:
                    print("vendor_exir --check --source: regenerated tree differs:\n  " + "\n  ".join(diffs))
                    return 1
                print("vendor_exir --check --source: the regenerated tree is byte-identical")
            return 0
        if not ns.source:
            raise Refusal("vendor_exir: refusing: --source (or TORCHNATIVE_ET_SRC) is required to write")
        tree = build(pathlib.Path(ns.source).resolve())
        write(tree, DEST)
        kinds = {}
        for kind, _, _ in tree.values():
            kinds[kind] = kinds.get(kind, 0) + 1
        print(f"vendor_exir: wrote {len(tree)} files to {DEST.relative_to(REPO)}: "
              + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
        return 0
    except Refusal as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
