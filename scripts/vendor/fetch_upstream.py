#!/usr/bin/env python3
"""Fetch the pinned upstream sources at build time and generate the trees the build compiles.

    python scripts/vendor/fetch_upstream.py
        make every tree below match its tracked MANIFEST.tsv; a tree that already
        matches is left alone (no network, nothing rewritten, so cargo sees no change)
    python scripts/vendor/fetch_upstream.py --check
        only say whether the trees match; exit 1 if one does not
    python scripts/vendor/fetch_upstream.py --only exir
        what every build needs: exir's passes (the Python tree every wheel carries) and
        the three flatbuffers schemas torch_c's serializer embeds (et_pte.rs
        `include_str!`). `--only runtime` is the seven trees a build with the
        `executorch` cargo feature compiles
    python scripts/vendor/fetch_upstream.py --only qnn
        what a build of the QNN back end needs beyond the runtime trees (issue #21): the
        Qualcomm AI Runtime headers (`include/QNN`) and the back end's own source tree,
        torchnative/rust/vendor/executorch_qnn/ (vendor_qnn.py). Prints the headers'
        directory last. Not part of the default set

No upstream source is in this repository (AGENTS.md section 15.3, issue #498). The owner,
2026-12-13, on fetching at build time: "내려받는 거는 괜찮지. 그럼 빌드 캐시잖아, 그거는.
그거는 해." So the trees are a build cache:

    torchnative/rust/vendor/{executorch,flatbuffers,xnnpack,cpuinfo,pthreadpool,fxdiv,fp16}/
    torchnative/python/torchnative/_vendor/executorch/

Each is git-ignored except its MANIFEST.tsv, which lists every file with its sha256. The
manifest is what pins the content: this script fetches the commits named in
vendor_executorch.py and vendor_exir.py (ExecuTorch v1.4.1, flatbuffers v24.3.25 and the five
XNNPACK third-party trees at the commits ExecuTorch pins), runs those two scripts, and then
refuses unless the result matches the tracked manifests byte for byte. What torchnative
changes in upstream's files is in vendor_exir.py (`PATCHES`, `AUTHORED`), with the reason
beside each change; the runtime trees are upstream's files unchanged.

Where things go, all git-ignored:
    <caches>/upstream/<name>-<commit12>/   the shallow checkouts (one commit each)
    <caches>/upstream/flatc-24.3.25/       flatc from flatbuffers' own release, sha256-pinned
    <caches>/upstream/qnn-headers-<version>/include/QNN/
                                           168 headers of the Qualcomm AI Runtime SDK, read out
                                           of Qualcomm's archive by byte range (about 2 MB of its
                                           1.35 GB), pinned by one sha256 over the set. No SDK
                                           library is fetched: those are found on the device or in
                                           the app (owner 2026-11-13, route (a))
`<caches>` is TORCHNATIVE_CACHES, else .caches of this checkout, else .caches of the main
checkout when this one is a worktree.

What generating needs:
    runtime  torch 2.13.0's `torchgen` and `yaml` in the interpreter that runs this script, or
             in TORCHNATIVE_ET_CODEGEN_PYTHON (upstream's own codegen makes the kernel
             registrations). vendor_executorch.py refuses by name when they are missing.
    exir     a YAML loader for edge.yaml. Where neither `ruamel.yaml` nor `yaml` is
             importable, the pinned PyYAML is installed into <caches>/upstream/pydeps with pip.
"""

import argparse
import hashlib
import io
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import time
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))

import vendor_executorch as VE  # noqa: E402
import vendor_exir as VX  # noqa: E402
import vendor_qnn as VQ  # noqa: E402

ET_URL = "https://github.com/pytorch/executorch"
FB_URL = "https://github.com/google/flatbuffers"
FLATC_RELEASE = f"{FB_URL}/releases/download/{VE.FB_TAG}/"
# flatbuffers' own release archives of v24.3.25: (file, sha256, member).
FLATC = {
    "Darwin": ("Mac.flatc.binary.zip",
               "277274f4e1037dbb57b1b95719721fe3d58c86983d634103284ad8c1d9cf19dd", "flatc"),
    "Linux": ("Linux.flatc.binary.clang++-15.zip",
              "e7ac9c277adbad6a80321108eacf264046d1fba47300a060a6d7d686e7e4d7be", "flatc"),
    "Windows": ("Windows.flatc.binary.zip",
                "6455f5b6272b908dad073721e21b11720a9fddbae06e28b5c75f8ec458e7fe30", "flatc.exe"),
}
# flatbuffers released no arm64 Linux flatc for v24.3.25: its Linux archive is x86-64 only
# (CI run 51269411854, "Exec format error"). ExecuTorch's own arm64 wheel carries the same
# version (`flatc version 24.3.25`), so that one is taken: (url, sha256 of the wheel, member).
FLATC_LINUX_ARM64 = (
    "https://files.pythonhosted.org/packages/10/92/664ab8a51bb8e93533724f86798da6faaa53ef6cc4d143bfd5f1c4e8ba7f/"
    "executorch-1.4.1-cp313-cp313-manylinux_2_28_aarch64.whl",
    "1e75cd3efb0ee7e804e29e50a0139a1f985ea7ff55e173f2cd332f3e1fbfdeb2", "executorch/data/bin/flatc")


class Failed(Exception):
    pass


def caches():
    env = os.environ.get("TORCHNATIVE_CACHES")
    if env:
        return pathlib.Path(env)
    here = REPO / ".caches"
    if here.is_dir():
        return here
    parts = REPO.parts
    if ".worktrees" in parts:
        main = pathlib.Path(*parts[: parts.index(".worktrees")]) / ".caches"
        if main.is_dir():
            return main
    return here


def run(cmd, **kw):
    done = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if done.returncode != 0:
        raise Failed(f"{' '.join(str(c) for c in cmd)} failed (exit {done.returncode}):\n"
                     f"{(done.stdout + done.stderr).strip()[-2000:]}")
    return done.stdout


def checkout(root, name, url, commit):
    """A shallow checkout of exactly `commit`, reused when it is already there and clean."""
    d = root / f"{name}-{commit[:12]}"
    if (d / ".git").exists():
        head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run(["git", "-C", str(d), "status", "--porcelain"], capture_output=True, text=True)
        if head.stdout.strip() == commit and not dirty.stdout.strip():
            return d
        shutil.rmtree(d)
    elif d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    print(f"fetch_upstream: fetching {url} at {commit[:12]}", flush=True)
    run(["git", "init", "-q", d])
    # The manifests are sha256 of upstream's bytes, on Windows too. autocrlf off is
    # not enough: flatbuffers and executorch carry a .gitattributes with `text=auto`,
    # which checks out CRLF where the native ending is CRLF (fork CI run
    # 49044268803). info/attributes outranks a tracked .gitattributes.
    run(["git", "-C", d, "config", "core.autocrlf", "false"])
    run(["git", "-C", d, "config", "core.eol", "lf"])
    (d / ".git" / "info").mkdir(exist_ok=True)
    (d / ".git" / "info" / "attributes").write_text("* -text\n", encoding="utf-8", newline="\n")
    fetch_with_retries(["git", "-C", d, "fetch", "-q", "--depth", "1", url, commit])
    run(["git", "-C", d, "checkout", "-q", "FETCH_HEAD"])
    return d


# Seconds waited before the second, third and fourth try of a fetch.
FETCH_WAITS = (5, 20, 60)


def fetch_with_retries(cmd, waits=FETCH_WAITS, sleep=time.sleep, run=None):
    """`run(cmd)`, tried again after each wait when it fails. A fetch from a host that answers
    403 or drops the connection for a moment failed a whole CI job on the first try (fork run
    49124009978: "The requested URL returned error: 403" from github.com); what is fetched is
    pinned by commit, so a later try gives the same bytes or fails the same way."""
    run = run or globals()["run"]
    for wait in (*waits, None):
        try:
            return run(cmd)
        except Failed as exc:
            if wait is None:
                raise
            print(f"fetch_upstream: a fetch failed, trying again in {wait} s: "
                  f"{str(exc).strip().splitlines()[-1][:200]}", flush=True)
            sleep(wait)


def flatc_source(system, machine):
    """(url, sha256, member) of the archive that holds a flatc this host can run."""
    if system == "Linux" and machine.lower() in ("aarch64", "arm64"):
        return FLATC_LINUX_ARM64
    if system not in FLATC:
        raise Failed(f"no flatc {VE.FB_TAG} release archive is known for {system}; set TORCHNATIVE_FLATC")
    archive, want, member = FLATC[system]
    return FLATC_RELEASE + archive, want, member


def flatc(root):
    url, want, member = flatc_source(platform.system(), platform.machine())
    archive = url.rsplit("/", 1)[1]
    d = root / f"flatc-{VE.FB_TAG.lstrip('v')}"
    exe = d / member
    if exe.is_file():
        return exe
    d.mkdir(parents=True, exist_ok=True)
    z = d / archive
    print(f"fetch_upstream: fetching {url}", flush=True)
    # curl, not urllib: a python.org interpreter on macOS has no CA bundle until its
    # "Install Certificates" step is run, and every runner has curl.
    run(["curl", "-fsSL", "--retry", "3", "-o", z, url])
    got = hashlib.sha256(z.read_bytes()).hexdigest()
    if got != want:
        z.unlink()
        raise Failed(f"{archive} has sha256 {got}, not the pinned {want}; nothing was unpacked")
    with zipfile.ZipFile(z) as zf:
        zf.extract(member, d)
    exe.chmod(0o755)
    return exe


# What torch_c embeds in every build, with or without the `executorch` feature
# (et_pte.rs `include_str!`): upstream's schema files, byte for byte. `--only exir`
# writes just these into the executorch tree; a full fetch writes the whole tree.
SCHEMAS = ("schema/scalar_type.fbs", "schema/program.fbs", "backends/xnnpack/serialization/schema.fbs")


def schema_problems():
    entries, problems = VE.read_manifest(VE.DEST, VE.COMMIT)
    if entries is None or problems:
        return problems or ["no manifest"]
    out = []
    for rel in SCHEMAS:
        path = VE.DEST / rel
        if rel not in entries:
            out.append(f"manifest does not list {rel}")
        elif not path.is_file():
            out.append(f"missing: {rel}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != entries[rel][1]:
            out.append(f"modified: {rel}")
    return out


def write_schemas(et):
    entries, _ = VE.read_manifest(VE.DEST, VE.COMMIT)
    for rel in SCHEMAS:
        data = (et / rel).read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if got != entries[rel][1]:
            raise Failed(f"{rel} at {VE.TAG} has sha256 {got}, not the manifest's {entries[rel][1]}")
        (VE.DEST / rel).parent.mkdir(parents=True, exist_ok=True)
        (VE.DEST / rel).write_bytes(data)
    print(f"fetch_upstream: wrote the {len(SCHEMAS)} schema files torch_c embeds", flush=True)


# The SDK version ExecuTorch v1.4.1 builds its Qualcomm back end against
# (backends/qualcomm/scripts/qnn_config.sh), from the URL its own
# download_qnn_sdk.py uses.
QNN_VERSION = "2.37.0.250724"
QNN_URL = ("https://softwarecenter.qualcomm.com/api/download/software/sdks/"
           f"Qualcomm_AI_Runtime_Community/All/{QNN_VERSION}/v{QNN_VERSION}.zip")
QNN_PREFIX = f"qairt/{QNN_VERSION}/include/QNN/"
QNN_HEADER_COUNT = 168
# sha256 over the sorted lines "<path under include/QNN>\t<sha256 of the file>".
QNN_HEADERS_SHA256 = "ac7c1c1ff16b8e4f6faf274d282b99205047ab70637bc3fc0f80ffce6cc06575"


class RangedFile(io.RawIOBase):
    """A read-only file over HTTP byte ranges, so zipfile can read a few members of a
    large remote archive without the archive. Blocks are kept, so the central directory
    and a run of neighbouring members cost a handful of requests."""

    BLOCK = 1 << 20

    def __init__(self, url):
        self.url, self.pos, self.blocks, self.fetched = url, 0, {}, 0
        # The size is in the answer to a one-byte range. A server that ignores the
        # range would send all 1.35 GB, so --max-filesize stops that.
        done = subprocess.run(["curl", "-sSL", "--retry", "3", "--max-filesize", "65536", "-r", "0-0",
                               "-o", os.devnull, "-D", "-", url], capture_output=True, text=True)
        total = ""
        for line in done.stdout.splitlines():
            if line.lower().startswith("content-range:"):
                total = line.rpartition("/")[2].strip()
        if done.returncode != 0 or not total.isdigit():
            raise Failed(f"{url} did not answer a byte range (curl exit {done.returncode}: "
                         f"{done.stderr.strip()[-300:]}); cannot read the headers out of the archive "
                         "without all of it. TORCHNATIVE_QNN_SDK_ZIP can name the archive on disk")
        self.size = int(total)

    def _block(self, n):
        if n not in self.blocks:
            first = n * self.BLOCK
            last = min(first + self.BLOCK, self.size) - 1
            # curl, not urllib, for the reason flatc() gives.
            done = subprocess.run(["curl", "-fsSL", "--retry", "3", "-r", f"{first}-{last}", self.url],
                                  capture_output=True)
            if done.returncode != 0 or len(done.stdout) != last - first + 1:
                raise Failed(f"bytes {first}-{last} of {self.url}: curl exit {done.returncode}, "
                             f"{len(done.stdout)} bytes: {done.stderr.decode(errors='replace').strip()[-300:]}")
            self.blocks[n] = done.stdout
            self.fetched += len(done.stdout)
        return self.blocks[n]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.pos + n, self.size)
        out = bytearray()
        while self.pos < end:
            block, at = divmod(self.pos, self.BLOCK)
            piece = self._block(block)[at:at + end - self.pos]
            if not piece:
                break
            out += piece
            self.pos += len(piece)
        return bytes(out)


def qnn_headers_digest(d):
    base = d / "include" / "QNN"
    files = sorted(p for p in base.rglob("*") if p.is_file()) if base.is_dir() else []
    lines = sorted(f"{p.relative_to(base).as_posix()}\t{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in files)
    return len(files), hashlib.sha256("\n".join(lines).encode()).hexdigest()


def qnn_headers(root):
    """`<root>/qnn-headers-<version>`, holding `include/QNN` exactly as pinned.

    Read from TORCHNATIVE_QNN_SDK_ZIP when that names the SDK archive on disk, else from
    Qualcomm's server by byte range. Either way the result must be the pinned set.
    """
    d = root / f"qnn-headers-{QNN_VERSION}"
    if qnn_headers_digest(d) == (QNN_HEADER_COUNT, QNN_HEADERS_SHA256):
        return d
    if d.exists():
        shutil.rmtree(d)
    local = os.environ.get("TORCHNATIVE_QNN_SDK_ZIP")
    if local:
        print(f"fetch_upstream: reading the QNN headers from {local}", flush=True)
        source = open(local, "rb")
    else:
        print(f"fetch_upstream: fetching the QNN headers of {QNN_URL} by byte range", flush=True)
        source = RangedFile(QNN_URL)
    tmp = root / f"qnn-headers-{QNN_VERSION}.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    with source, zipfile.ZipFile(source) as z:
        members = sorted((i for i in z.infolist() if i.filename.startswith(QNN_PREFIX) and not i.is_dir()),
                         key=lambda i: i.header_offset)
        for info in members:
            rel = pathlib.PurePosixPath(info.filename[len(QNN_PREFIX):])
            if rel.is_absolute() or ".." in rel.parts:
                raise Failed(f"the QNN archive names a header outside include/QNN: {info.filename}")
            out = tmp / "include" / "QNN" / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(info))
    got = qnn_headers_digest(tmp)
    if got != (QNN_HEADER_COUNT, QNN_HEADERS_SHA256):
        shutil.rmtree(tmp)
        raise Failed(f"the QNN headers are not the pinned set: {got[0]} files with digest {got[1]}, "
                     f"pinned {QNN_HEADER_COUNT} files with digest {QNN_HEADERS_SHA256}")
    tmp.rename(d)
    if not local:
        print(f"fetch_upstream: read {source.fetched} of {source.size} bytes of the archive", flush=True)
    return d


PYYAML = "pyyaml==6.0.3"  # .github/scripts/gate-requirements.txt pins the same


def yaml_env(root):
    """The environment vendor_exir.py runs in: with a YAML loader on its path."""
    probe = "import importlib.util as u, sys; sys.exit(0 if u.find_spec('ruamel.yaml') or u.find_spec('yaml') else 1)"
    try:
        have = subprocess.run([sys.executable, "-c", probe], capture_output=True).returncode == 0
    except OSError:
        have = False
    if have:
        return None
    deps = root / "pydeps"
    if not (deps / "yaml").is_dir():
        print(f"fetch_upstream: installing {PYYAML} into {deps}", flush=True)
        run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
             "--target", deps, PYYAML])
    old = os.environ.get("PYTHONPATH")
    return dict(os.environ, PYTHONPATH=str(deps) + (os.pathsep + old if old else ""))


def matches(only=None):
    """The trees that do not match their tracked manifests, by name."""
    bad = []
    if only in (None, "runtime"):
        trees = [("executorch", VE.DEST, VE.COMMIT), ("flatbuffers", VE.FB_DEST, VE.FB_COMMIT)]
        trees += [(n, VE.VENDOR / n, s["commit"]) for n, s in VE.THIRD_PARTY.items()]
        for name, root, commit in trees:
            problems, entries = VE.check_against_manifest(root, commit)
            if not problems and name != "flatbuffers":
                problems += VE.check_build_groups(root, entries)
            if problems:
                bad.append((name, problems[0]))
    if only in (None, "exir"):
        problems = VX.check()
        if problems:
            bad.append(("exir", problems[0]))
    if only == "exir":
        problems = schema_problems()
        if problems:
            bad.append(("schemas", problems[0]))
    return bad


def tracked_manifests_changed():
    roots = [VE.DEST, VE.FB_DEST, VX.DEST] + [VE.VENDOR / n for n in VE.THIRD_PARTY]
    paths = [str(r / VE.MANIFEST) for r in roots]
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a, "--", *paths],  # noqa: E731
                                    capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    changed = git("status", "--porcelain").strip()
    if not changed:
        return ""
    # Which lines, and how git reads the files' line endings: a refusal that only names
    # the manifest cannot be judged from a CI log (fork run 49038675668, Windows).
    diff = [ln for ln in git("diff", "--no-color", "-U0").splitlines() if ln[:1] in "+-"][:40]
    return "\n".join([changed, *diff, git("ls-files", "--eol").strip()])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="only report; exit 1 if a tree does not match")
    ap.add_argument("--only", choices=["exir", "runtime", "qnn"], help="one group of trees instead of all")
    args = ap.parse_args()
    if args.only == "qnn":
        root = caches() / "upstream"
        if args.check:
            d = root / f"qnn-headers-{QNN_VERSION}"
            bad = VQ.check()
            if bad:
                print(f"fetch_upstream: executorch_qnn does not match its manifest: {bad[0]}", file=sys.stderr)
                return 1
            if qnn_headers_digest(d) == (QNN_HEADER_COUNT, QNN_HEADERS_SHA256):
                print(f"fetch_upstream: the QNN tree matches its manifest and the QNN headers their pin: {d}")
                return 0
            print(f"fetch_upstream: the QNN headers in {d} do not match their pin", file=sys.stderr)
            return 1
        try:
            root.mkdir(parents=True, exist_ok=True)
            if VQ.check():
                # The back end includes the core tree's headers, so that one comes first.
                if any(name == "executorch" for name, _ in matches("runtime")):
                    raise Failed("torchnative/rust/vendor/executorch does not match its manifest; run "
                                 "fetch_upstream.py (or --only runtime) first: the QNN tree is checked against it")
                et = checkout(root, "executorch", ET_URL, VE.COMMIT)
                made = run([sys.executable, HERE / "vendor_qnn.py", "--source", et,
                            "--flatc", os.environ.get("TORCHNATIVE_FLATC") or flatc(root)]).strip()
                print(made, flush=True)
                changed = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--",
                                          str(VQ.DEST / VE.MANIFEST)], capture_output=True, text=True).stdout.strip()
                if changed.startswith(("M", " M")) or VQ.check():
                    raise Failed("the generated QNN tree does not match its tracked manifest, so this is "
                                 f"not the pinned content: {changed or VQ.check()[:3]}")
            print(qnn_headers(root))
        except (Failed, VE.Refusal, OSError, zipfile.BadZipFile) as e:
            print(f"fetch_upstream: refusing: {e}", file=sys.stderr)
            return 2
        return 0
    what = {None: "every upstream tree", "exir": "the exir tree and the embedded schemas",
            "runtime": "every runtime tree"}[args.only]
    bad = matches(args.only)
    if not bad:
        print(f"fetch_upstream: {what}: the manifests match; nothing to do")
        return 0
    if args.check:
        for name, why in bad:
            print(f"fetch_upstream: {name} does not match its manifest: {why}", file=sys.stderr)
        return 1
    try:
        root = caches() / "upstream"
        root.mkdir(parents=True, exist_ok=True)
        et = checkout(root, "executorch", ET_URL, VE.COMMIT)
        names = {n for n, _ in bad}
        runtime = names - {"exir", "schemas"}
        # torch_c embeds the schema files, and cargo rebuilds on their mtime. A build
        # after `--only exir` followed by a full fetch (install_shim.sh, then tests/run.sh
        # on a host without the executorch feature) would rebuild torch_c over the same
        # bytes, and run.sh then finds the installed artefact stale (fork CI run
        # 49049746538, Windows). Where the bytes are unchanged, so is the mtime.
        kept = {}
        for rel in SCHEMAS:
            path = VE.DEST / rel
            if path.is_file():
                st = path.stat()
                kept[rel] = (hashlib.sha256(path.read_bytes()).hexdigest(), st.st_atime_ns, st.st_mtime_ns)
        if runtime:
            # Only the trees that do not match are written, so cargo rebuilds only what changed.
            cmd = [sys.executable, HERE / "vendor_executorch.py"]
            if "executorch" in runtime:
                cmd += ["--source", et, "--flatc", os.environ.get("TORCHNATIVE_FLATC") or flatc(root)]
                if os.environ.get("TORCHNATIVE_ET_CODEGEN_PYTHON"):
                    cmd += ["--codegen-python", os.environ["TORCHNATIVE_ET_CODEGEN_PYTHON"]]
            if "flatbuffers" in runtime:
                cmd += ["--flatbuffers-source", checkout(root, "flatbuffers", FB_URL, VE.FB_COMMIT)]
            for n, spec in VE.THIRD_PARTY.items():
                if n in runtime:
                    cmd += [f"--{n}-source", checkout(root, n, spec["url"], spec["commit"])]
            print(run(cmd).strip(), flush=True)
        if "exir" in names:
            print(run([sys.executable, HERE / "vendor_exir.py", "--source", et], env=yaml_env(root)).strip(),
                  flush=True)
        if "schemas" in names:
            write_schemas(et)
        for rel, (digest, atime, mtime) in kept.items():
            path = VE.DEST / rel
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
                os.utime(path, ns=(atime, mtime))
        changed = tracked_manifests_changed()
        if changed:
            raise Failed("the generated trees do not match the tracked manifests, so this is not the pinned "
                         f"content:\n{changed}")
        left = matches(args.only)
        if left:
            raise Failed(f"after generating, these still do not match: {left}")
    except (Failed, VE.Refusal, VX.Refusal) as e:
        print(f"fetch_upstream: refusing: {e}", file=sys.stderr)
        return 2
    print(f"fetch_upstream: generated {what}; the manifests match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
