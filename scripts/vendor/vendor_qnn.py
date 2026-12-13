#!/usr/bin/env python3
"""Generate the Qualcomm (QNN) back end's source tree from the pinned ExecuTorch checkout.

    python scripts/vendor/vendor_qnn.py --source <executorch checkout> --flatc <flatc>
        write torchnative/rust/vendor/executorch_qnn/ and its MANIFEST.tsv
    python scripts/vendor/vendor_qnn.py --check
        say whether the tree on disk matches its manifest; exit 1 if not

scripts/vendor/fetch_upstream.py --only qnn runs this; nobody calls it by hand.

Issue #21. The tree is a build cache like the other upstream trees (AGENTS.md section
15.3, issue #498): git-ignored except MANIFEST.tsv, which pins every file by sha256. It is
a tree of its own and not part of torchnative/rust/vendor/executorch, so a build
without the QNN back end does not compile, fetch or check any of it.

What is in it, all from ExecuTorch at the commit vendor_executorch.py pins:

    executorch/backends/qualcomm/runtime/      the back end ExecuTorch registers as
                                               "QnnBackend": the sources upstream's CMake
                                               compiles for a target that is neither
                                               x86_64, Windows nor Hexagon
    executorch/backends/qualcomm/aot/wrappers/ the tensor and op wrappers both sides use
    executorch/backends/qualcomm/aot/python/   PyQnnManagerAdaptor, the pybind11 module
                                               that compiles a graph into a QNN context
    executorch/backends/qualcomm/qc_compiler_spec_generated.h
                                               made here by the pinned flatc from
                                               serialization/qc_compiler_spec.fbs, with
                                               the arguments upstream's CMake gives it
    the headers of backends/qualcomm those sources include

The paths keep upstream's `executorch/` prefix because the sources include each other as
`<executorch/backends/qualcomm/...>`: the tree's own directory is the include root.

What is not in it: ExecuTorch's core headers (torchnative/rust/vendor/executorch has
them; this script refuses by name if one the back end includes is missing there), the
Qualcomm SDK headers (`include/QNN`, fetched into the build cache by fetch_upstream.py),
and every SDK library (found on the device or in the app, owner 2026-11-13).
"""

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

import vendor_executorch as VE

DEST = VE.VENDOR / "executorch_qnn"
PREFIX = "executorch/"
QNN = "backends/qualcomm/"
SCHEMA = QNN + "serialization/qc_compiler_spec.fbs"
GENERATED = QNN + "qc_compiler_spec_generated.h"
PAL_INCLUDE = QNN + "runtime/pal/include/"
ADAPTOR = QNN + "aot/python/PyQnnManagerAdaptor.cpp"
# backends/qualcomm/CMakeLists.txt, the add_custom_command that makes the header.
FLATC_ARGS = ["--cpp", "--cpp-std", "c++11", "--scoped-enums"]
TITLE = f"# ExecuTorch {VE.TAG} ({VE.COMMIT}) Qualcomm back end for torchnative, issue #21."

# Directories of runtime/ that upstream compiles only for another target:
#   host/         runtime/backends/CMakeLists.txt sets `platform` to host only where
#                 CMAKE_SYSTEM_PROCESSOR matches x86_64|AMD64, else target
#   windows/      runtime/CMakeLists.txt, the WIN32 arm of qnn_pal
#   direct_mode/  the Hexagon DSP build
# What this tree changes in upstream's sources: (file, upstream text, our text, why). Each
# must match exactly once, or generation refuses. The files stay in the build cache; the
# change lives here (owner decision 2026-12-13: fetched upstream is a build cache, the
# repository holds our patches).
PATCHES = (
    (QNN + "aot/wrappers/TensorWrapper.cpp",
     "  char* static_data_buffer = new (std::nothrow) char[bytes_]; // NOLINT\n",
     "  // torchnative: zero-filled, see scripts/vendor/vendor_qnn.py PATCHES.\n"
     "  char* static_data_buffer = new (std::nothrow) char[bytes_](); // NOLINT\n",
     "QnnManager::AllocateTensor gives each mutable buffer the delegate took this memory and "
     "nothing ever writes its initial data: the buffer is not an argument of the delegate call. "
     "A KV cache read before it is written (every position past the current one, under the "
     "mask) must not be NaN or infinite, and torchnative only hands the delegate buffers that "
     "start as zeros (et_device._lower_cache), so zero-filling is their initial data."),
    (QNN + "runtime/QnnManager.cpp",
     "    if (mutable_buffer_id != -1) {\n"
     "      // Delegate maintains the memory for mutable buffer\n"
     "      tensor_wrapper->AllocateDataBuffer();\n"
     "      mutable_buffer_id_to_memory_map[mutable_buffer_id] =\n"
     "          tensor_wrapper->GetStaticTensorData();\n"
     "    }\n"
     "    input_tensors_[graph_name].emplace_back(std::move(tensor_wrapper));\n",
     "    if (mutable_buffer_id != -1) {\n"
     "      // torchnative: shared with the unit where it can be, see\n"
     "      // scripts/vendor/vendor_qnn.py PATCHES.\n"
     "      void* tn_shared = nullptr;\n"
     "      SharedBuffer& tn_pool = SharedBuffer::GetSharedBufferManager();\n"
     "      if (options_->shared_buffer() && tn_pool.GetInitialize() &&\n"
     "          backend_params_ptr_->qnn_mem_manager_ptr_ != nullptr) {\n"
     "        tn_shared = tn_pool.AllocMem(tensor_wrapper->GetBytes(), 4096);\n"
     "        if (tn_shared != nullptr) {\n"
     "          std::memset(tn_shared, 0, tensor_wrapper->GetBytes());\n"
     "          int32_t tn_fd = tn_pool.MemToFd(tn_shared);\n"
     "          if (tn_fd == -1 ||\n"
     "              backend_params_ptr_->qnn_mem_manager_ptr_->RegisterIonMem(\n"
     "                  tensor_wrapper, tn_fd, tn_shared) != Error::Ok) {\n"
     "            tn_pool.FreeMem(tn_shared);\n"
     "            tn_shared = nullptr;\n"
     "          }\n"
     "        }\n"
     "      }\n"
     "      if (tn_shared != nullptr) {\n"
     "        tn_hold(this, tn_shared);\n"
     "        mutable_buffer_id_to_memory_map[mutable_buffer_id] = tn_shared;\n"
     "        tn_shared_ids.insert(mutable_buffer_id);\n"
     "      } else {\n"
     "        tensor_wrapper->AllocateDataBuffer();\n"
     "        mutable_buffer_id_to_memory_map[mutable_buffer_id] =\n"
     "            tensor_wrapper->GetStaticTensorData();\n"
     "      }\n"
     "    }\n"
     "    input_tensors_[graph_name].emplace_back(std::move(tensor_wrapper));\n",
     "Held buffers shared with the unit (issue #520). Upstream gives each mutable buffer the "
     "delegate took one heap block, used as both the graph input and the graph output, so every "
     "execute copies every held buffer to the DSP and back: for a KV cache that is the whole "
     "cache per token (SmolLM2-135M at 512 positions: 90 buffers, 20 of an execute's 36 ms on "
     "the calling thread, Galaxy Z Flip4). With the shared_buffer option each held buffer gets "
     "two rpcmem blocks registered with the context, one on each side, and execute swaps their "
     "handles after a call, so what a call wrote is what the next one reads and nothing is "
     "copied on the CPU. Two blocks and not one: a block registers once, and one block on both "
     "sides would have the unit read and write the same memory. Where a block cannot be had "
     "(no libcdsprpc.so, no memory) the buffer stays upstream's heap block."),
    (QNN + "runtime/QnnManager.cpp",
     "      // Fill the same memory for I/O of mutable buffer\n"
     "      tensor_wrapper->FillDataBuffer(\n"
     "          mutable_buffer_id_to_memory_map[mutable_buffer_id]);\n",
     "      // Fill the same memory for I/O of mutable buffer\n"
     "      // torchnative: a second shared buffer for the output side; execute\n"
     "      // swaps the two after each call (vendor_qnn.py PATCHES).\n"
     "      void* tn_out = nullptr;\n"
     "      if (tn_shared_ids.count(mutable_buffer_id)) {\n"
     "        SharedBuffer& tn_pool = SharedBuffer::GetSharedBufferManager();\n"
     "        tn_out = tn_pool.AllocMem(tensor_wrapper->GetBytes(), 4096);\n"
     "        if (tn_out != nullptr) {\n"
     "          std::memset(tn_out, 0, tensor_wrapper->GetBytes());\n"
     "          int32_t tn_fd = tn_pool.MemToFd(tn_out);\n"
     "          if (tn_fd == -1 ||\n"
     "              backend_params_ptr_->qnn_mem_manager_ptr_->RegisterIonMem(\n"
     "                  tensor_wrapper, tn_fd, tn_out) != Error::Ok) {\n"
     "            tn_pool.FreeMem(tn_out);\n"
     "            tn_out = nullptr;\n"
     "          }\n"
     "        }\n"
     "      }\n"
     "      if (tn_out != nullptr) {\n"
     "        tn_hold(this, tn_out);\n"
     "      } else {\n"
     "        tensor_wrapper->FillDataBuffer(\n"
     "            mutable_buffer_id_to_memory_map[mutable_buffer_id]);\n"
     "      }\n",
     "The output side of the same change: the second block."),
    (QNN + "runtime/QnnManager.cpp",
     "  // Mapping memory address for the input and output of mutable buffer\n"
     "  std::unordered_map<int, const void*> mutable_buffer_id_to_memory_map;\n"
     "\n"
     "  for (auto& tensor : input_tensors) {\n",
     "  // Mapping memory address for the input and output of mutable buffer\n"
     "  std::unordered_map<int, const void*> mutable_buffer_id_to_memory_map;\n"
     "  std::set<int> tn_shared_ids;\n"
     "\n"
     "  for (auto& tensor : input_tensors) {\n",
     "The same change: which held buffers got their first block."),
    (QNN + "runtime/QnnManager.cpp",
     "  backend_params_ptr_.reset(new BackendConfigParameters());\n"
     "  backend_bundle_ptr_.reset(new QnnBackendBundle());\n"
     "}\n",
     "  backend_params_ptr_.reset(new BackendConfigParameters());\n"
     "  backend_bundle_ptr_.reset(new QnnBackendBundle());\n"
     "  // torchnative: the held buffers' blocks, after the context that had\n"
     "  // them registered is gone (vendor_qnn.py PATCHES).\n"
     "  std::vector<void*> tn_blocks;\n"
     "  {\n"
     "    std::lock_guard<std::mutex> lock(tn_held_mutex);\n"
     "    auto found = tn_held_blocks.find(this);\n"
     "    if (found != tn_held_blocks.end()) {\n"
     "      tn_blocks = std::move(found->second);\n"
     "      tn_held_blocks.erase(found);\n"
     "    }\n"
     "  }\n"
     "  for (void* block : tn_blocks) {\n"
     "    SharedBuffer::GetSharedBufferManager().FreeMem(block);\n"
     "  }\n"
     "}\n",
     "The same change: free the blocks."),
    (QNN + "runtime/QnnExecuTorchBackend.cpp",
     "      \"Fail to execute graph\");\n",
     "      \"Fail to execute graph\");\n"
     "  // torchnative: what this call wrote into a held buffer's output side is\n"
     "  // the next call's input (vendor_qnn.py PATCHES).\n"
     "  {\n"
     "    auto tn_id = [](const std::string& name) -> int {\n"
     "      size_t at = name.find(\"mutbuf_\");\n"
     "      return at == std::string::npos ? -1 : std::atoi(name.c_str() + at + 7);\n"
     "    };\n"
     "    std::unordered_map<int, TensorWrapper*> tn_in;\n"
     "    for (const auto& t : input_tensors) {\n"
     "      int id = tn_id(t->GetName());\n"
     "      if (id != -1 && t->GetMemType() == QNN_TENSORMEMTYPE_MEMHANDLE) {\n"
     "        tn_in[id] = t.get();\n"
     "      }\n"
     "    }\n"
     "    for (const auto& t : output_tensors) {\n"
     "      int id = tn_id(t->GetName());\n"
     "      auto found = id == -1 ? tn_in.end() : tn_in.find(id);\n"
     "      if (found != tn_in.end() &&\n"
     "          t->GetMemType() == QNN_TENSORMEMTYPE_MEMHANDLE) {\n"
     "        Qnn_MemHandle_t written = t->GetMemHandle();\n"
     "        t->SetMemHandle(found->second->GetMemHandle());\n"
     "        found->second->SetMemHandle(written);\n"
     "      }\n"
     "    }\n"
     "  }\n",
     "The same change: the swap."),
    (QNN + "runtime/QnnManager.cpp",
     "#include <unordered_map>\n",
     "#include <mutex>\n#include <set>\n#include <unordered_map>\n#include <vector>\n"
     "namespace {\n"
     "// torchnative: see scripts/vendor/vendor_qnn.py PATCHES.\n"
     "std::mutex tn_held_mutex;\n"
     "std::unordered_map<const void*, std::vector<void*>> tn_held_blocks;\n"
     "void tn_hold(const void* owner, void* block) {\n"
     "  std::lock_guard<std::mutex> lock(tn_held_mutex);\n"
     "  tn_held_blocks[owner].push_back(block);\n"
     "}\n"
     "} // namespace\n",
     "The same change: the blocks each manager allocated, to free them in Destroy."),
)

NOT_FOR_ARM_ANDROID = ("/host/", "/windows/", "/direct_mode/")

README = f"""# The Qualcomm (QNN) back end of ExecuTorch (torchnative build cache)

Generated by `scripts/vendor/vendor_qnn.py` from ExecuTorch {VE.TAG} ({VE.COMMIT}); see
that file for what is here and why. Not in git: only `MANIFEST.tsv` is tracked, and
`scripts/vendor/fetch_upstream.py --only qnn` makes the tree match it. Never edit a
file here.
"""


def runtime_sources(tracked):
    out = []
    for rel in sorted(tracked):
        if not rel.endswith(".cpp") or "/test" in rel:
            continue
        if rel.startswith(QNN + "aot/wrappers/"):
            out.append(rel)
        elif rel.startswith(QNN + "runtime/") and not any(part in rel for part in NOT_FOR_ARM_ANDROID):
            out.append(rel)
    return out


def check_against_cmake(src, sources):
    """Every source is named by a target_sources of upstream's CMake, and every .cpp
    those name for this target is a source: the glob above is checked, not trusted."""
    named = set()
    for cm in sorted((src / QNN).rglob("CMakeLists.txt")):
        if "tests" in cm.parts or "examples" in cm.parts:
            continue
        here = cm.parent.relative_to(src).as_posix()
        for name, args in VE.cmake_parse(cm.read_text(encoding="utf-8"), str(cm)):
            if name != "TARGET_SOURCES":
                continue
            for _, tok in args:
                tok = tok.replace("$<BUILD_INTERFACE:", "").rstrip(">")
                if tok.endswith(".cpp"):
                    named.add((here, tok.rsplit("/", 1)[-1]))
    names = {n for _, n in named}
    unnamed = [s for s in sources if s.rsplit("/", 1)[-1] not in names]
    if unnamed:
        raise VE.Refusal(f"vendor_qnn: no target_sources of backends/qualcomm names {unnamed}; the source "
                         "selection no longer follows upstream's CMake")
    have = {s.rsplit("/", 1)[-1] for s in sources} | {ADAPTOR.rsplit("/", 1)[-1]}
    missing = sorted(n for d, n in named if n not in have and "/tests" not in d)
    if missing:
        raise VE.Refusal(f"vendor_qnn: upstream's CMake compiles {missing}, which the source selection lacks")


def resolve(includer, quoted, name, tracked):
    """The tracked file under backends/qualcomm that an #include names, or None."""
    candidates = []
    if name.startswith(PREFIX + QNN):
        candidates.append(name[len(PREFIX):])
    if name.startswith("pal/"):
        candidates.append(PAL_INCLUDE + name)
    if quoted:
        candidates.append((pathlib.PurePosixPath(includer).parent / name).as_posix())
    for rel in candidates:
        if rel in tracked and rel.startswith(QNN):
            return rel
    return None


def select(src, tracked, generated_header):
    sources = runtime_sources(tracked)
    check_against_cmake(src, sources)
    if ADAPTOR not in tracked:
        raise VE.Refusal(f"vendor_qnn: {ADAPTOR} is not tracked at {VE.TAG}")
    tree, groups = {}, {"qnn_backend": sources, "qnn_adaptor": [ADAPTOR]}
    for group, files in groups.items():
        for rel in files:
            tree[rel] = ((src / rel).read_bytes(), group, rel)
    for rel, old, new, _why in PATCHES:
        data, group, origin = tree[rel]
        text = data.decode("utf-8")
        if text.count(old) != 1:
            raise VE.Refusal(f"vendor_qnn: the patch of {rel} matches {text.count(old)} times at "
                             f"{VE.TAG}, not once; upstream changed, re-derive the patch")
        tree[rel] = (text.replace(old, new).encode("utf-8"), group, origin)
    tree[GENERATED] = (VE.lf(generated_header), "generated", SCHEMA)
    tree[SCHEMA] = ((src / SCHEMA).read_bytes(), "inputs", SCHEMA)

    core_missing = set()
    queue = [r for r in tree if r.endswith(VE.SCAN_EXT)]
    seen = set(queue)
    while queue:
        rel = queue.pop()
        if rel not in tree:
            tree[rel] = ((src / rel).read_bytes(), "headers", rel)
        for quoted, name, _ in VE.scan_includes(tree[rel][0].decode("utf-8", errors="replace")):
            hit = resolve(rel, quoted, name, tracked)
            if hit:
                if hit not in seen:
                    seen.add(hit)
                    queue.append(hit)
            elif name.startswith(PREFIX) and name != PREFIX + GENERATED:
                # A core header: torchnative/rust/vendor/executorch must already have it.
                if not (VE.DEST / name[len(PREFIX):]).is_file():
                    core_missing.add(f"{name} (included by {rel})")
    if core_missing:
        raise VE.Refusal("vendor_qnn: the Qualcomm back end includes ExecuTorch headers that "
                         f"torchnative/rust/vendor/executorch does not have: {sorted(core_missing)}")

    # Read by torchnative/rust/executorch_rt/build.rs (the `qnn` feature) with the same
    # reader as the other trees, so only keys and flags that reader knows. The SDK's
    # include/QNN is not a directory of this tree: build.rs adds it from
    # TORCHNATIVE_QNN_HEADERS. The adaptor needs pybind11 and the target Python's
    # headers and is one extension per Python version, so it is not a group here.
    desc = {
        "schema": "torchnative-build-groups/1",
        "tree": "executorch_qnn",
        "upstream": {"repository": "https://github.com/pytorch/executorch", "tag": VE.TAG, "commit": VE.COMMIT},
        "generated_by": "scripts/vendor/vendor_qnn.py",
        "derived_from": ["backends/qualcomm/CMakeLists.txt", "backends/qualcomm/runtime/CMakeLists.txt",
                         "backends/qualcomm/runtime/backends/CMakeLists.txt",
                         "backends/qualcomm/aot/wrappers/CMakeLists.txt",
                         "backends/qualcomm/aot/python/CMakeLists.txt"],
        "evidence": "read from CMake by hand, not measured by running CMake; every source was compiled "
                    "by hand with the NDK compiler for aarch64-linux-android (issue #21, 2026-12-13). "
                    "Compiles against include/QNN of the Qualcomm AI Runtime SDK, which is in the build "
                    "cache (fetch_upstream.py --only qnn); no SDK library is linked: the back end loads "
                    "libQnnHtp.so and libQnnSystem.so at run time",
        "targets": ["aarch64-linux-android"],
        "build_type": {"name": "Release", "flags": ["-O3"], "defines": ["NDEBUG"]},
        # backends/qualcomm/CMakeLists.txt: qnn_logger links ${android_log}; the PAL's
        # DynamicLoading.cpp calls dlopen.
        "link_libraries_by_target": {"aarch64-linux-android": ["log", "dl"]},
        "groups": [
            {"name": "qnn_backend", "cmake_target": "qnn_executorch_backend",
             "files": [PREFIX + s for s in sources],
             "std": {"c++": "c++17"},
             # -frtti: QnnBackendFactory.cpp and QnnManager.cpp use dynamic_cast.
             "flags": ["-fPIC", "-fvisibility=hidden", "-frtti"],
             "defines": ["C10_USING_CUSTOM_GENERATED_MACROS"],
             "include_dirs": [".", "..", f"../executorch/{VE.C10_ROOT}", "../flatbuffers/include",
                              PREFIX + PAL_INCLUDE.rstrip("/")],
             "link": "whole-archive: QnnExecuTorchBackend.cpp registers the backend from a static "
                     "initializer; upstream links it with executorch_target_link_options_shared_lib"},
        ],
        "unbuilt": {PREFIX + ADAPTOR: "PyQnnManagerAdaptor: a pybind11 module, compiled as an extension "
                                      "of its own per Python version, with <pybind11>/include and the "
                                      "target Python's headers; not part of torch._C"},
    }
    out = {PREFIX + rel: entry for rel, entry in tree.items()}
    out[VE.BUILD_GROUPS] = (VE.build_groups_bytes(desc), "build", "torchnative")
    out["README.md"] = (README.encode(), "meta", "torchnative")
    out[".gitattributes"] = (VE.GITATTRIBUTES.encode(), "meta", "torchnative")
    out["LICENSE"] = ((src / "LICENSE").read_bytes(), "license", "LICENSE")
    return out


def generate_header(src, flatc):
    with tempfile.TemporaryDirectory() as work:
        done = subprocess.run([str(flatc), *FLATC_ARGS, "-o", work, str(src / SCHEMA)],
                              capture_output=True, text=True)
        out = pathlib.Path(work) / "qc_compiler_spec_generated.h"
        if done.returncode != 0 or not out.is_file():
            raise VE.Refusal(f"vendor_qnn: flatc failed on {SCHEMA} (exit {done.returncode}): "
                             f"{(done.stdout + done.stderr).strip()[-500:]}")
        return out.read_bytes()


def check():
    problems, _entries = VE.check_against_manifest(DEST, VE.COMMIT)
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", type=pathlib.Path, help="an ExecuTorch checkout at the pinned commit")
    ap.add_argument("--flatc", type=pathlib.Path, help="the pinned flatc")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.check:
            problems = check()
            for p in problems[:20]:
                print(f"vendor_qnn: {p}", file=sys.stderr)
            return 1 if problems else 0
        if not args.source or not args.flatc:
            raise VE.Refusal("vendor_qnn: --source and --flatc are both needed to generate")
        tracked = VE.verify_source(args.source)
        version = subprocess.run([str(args.flatc), "--version"], capture_output=True, text=True).stdout.strip()
        if version != VE.FLATC_VERSION:
            raise VE.Refusal(f"vendor_qnn: {args.flatc} is {version!r}, not the pinned {VE.FLATC_VERSION!r}")
        tree = select(args.source, tracked, generate_header(args.source, args.flatc))
        if DEST.exists():
            for p in sorted(DEST.rglob("*"), reverse=True):
                if p.is_file() and p.name != VE.MANIFEST:
                    p.unlink()
                elif p.is_dir():
                    try:
                        p.rmdir()
                    except OSError:
                        pass
        VE.write_tree(tree, DEST, TITLE)
        counts = {}
        for _, group, _ in tree.values():
            counts[group] = counts.get(group, 0) + 1
        print(f"vendor_qnn: wrote {len(tree)} files to {DEST.relative_to(VE.REPO)}: "
              + ", ".join(f"{g} {n}" for g, n in sorted(counts.items())))
        return 0
    except VE.Refusal as e:
        print(f"vendor_qnn: refusing: {e}" if not str(e).startswith("vendor_") else str(e), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
