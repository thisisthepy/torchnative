"""`rsync -a [--delete] [--exclude PATTERN]... SRC/ DEST/` for hosts without rsync.

Git bash on Windows ships no rsync (build-cuda-wheel run 46366208029 stopped at
`vendor_torch.sh: line 60: rsync: command not found`). vendor_torch.sh calls this
only when rsync is missing, with the same arguments, so the exclude lists are
written once.

It implements only the rsync rules those calls use:
- A pattern that starts with `/` is anchored at the transfer root (it may have
  inner `/`, such as `/nn/modules/test_time.py`).
- A pattern that ends with `/` matches directories only.
- A pattern without `/` matches a name at any depth, with shell globs.
- `--delete` removes destination entries that the source lacks, and never
  touches an excluded path. That is rsync's default protection, which keeps
  our add-hooks and our `_C.abi3.so`.

Anything else (other options, an unanchored pattern with an inner `/`) is refused by name
rather than guessed.
"""

import fnmatch
import os
import shutil
import sys


def _parse(argv):
    delete, excludes, paths = False, [], []
    it = iter(argv)
    for a in it:
        if a == "-a":
            continue
        if a == "--delete":
            delete = True
        elif a == "--exclude":
            excludes.append(next(it))
        elif a.startswith("--exclude="):
            excludes.append(a[len("--exclude="):])
        elif a.startswith("-"):
            raise SystemExit(f"sync_tree.py: option {a!r} is not implemented (only -a, --delete, --exclude)")
        else:
            paths.append(a)
    if len(paths) != 2 or not all(p.endswith("/") for p in paths):
        raise SystemExit(f"sync_tree.py: expected SRC/ DEST/ (both with a trailing slash), got {paths}")
    for e in excludes:
        if not e.startswith("/") and "/" in e.rstrip("/"):
            raise SystemExit(f"sync_tree.py: unanchored exclude {e!r} has an inner '/', which is not implemented")
    return delete, excludes, paths[0], paths[1]


def _excluded(rel, is_dir, excludes):
    name = rel.rsplit("/", 1)[-1]
    for pat in excludes:
        dir_only = pat.endswith("/")
        core = pat.rstrip("/")
        if dir_only and not is_dir:
            continue
        if core.startswith("/"):
            if fnmatch.fnmatchcase(rel, core[1:]):
                return True
        elif fnmatch.fnmatchcase(name, core):
            return True
    return False


def sync(src, dst, excludes, delete):
    os.makedirs(dst, exist_ok=True)
    for root, dirs, files in os.walk(src):
        rel_root = os.path.relpath(root, src).replace(os.sep, "/")
        rel_root = "" if rel_root == "." else rel_root + "/"
        dirs[:] = [d for d in dirs if not _excluded(rel_root + d, True, excludes)]
        for d in dirs:
            os.makedirs(os.path.join(dst, rel_root, d), exist_ok=True)
        for f in files:
            if not _excluded(rel_root + f, False, excludes):
                shutil.copy2(os.path.join(root, f), os.path.join(dst, rel_root, f))
    if not delete:
        return
    for root, dirs, files in os.walk(dst, topdown=True):
        rel_root = os.path.relpath(root, dst).replace(os.sep, "/")
        rel_root = "" if rel_root == "." else rel_root + "/"
        keep = []
        for d in dirs:
            rel = rel_root + d
            if _excluded(rel, True, excludes):
                continue  # protected, and not descended into
            if not os.path.isdir(os.path.join(src, rel)):
                shutil.rmtree(os.path.join(root, d))
            else:
                keep.append(d)
        dirs[:] = keep
        for f in files:
            rel = rel_root + f
            if not _excluded(rel, False, excludes) and not os.path.isfile(os.path.join(src, rel)):
                os.remove(os.path.join(root, f))


def main(argv):
    delete, excludes, src, dst = _parse(argv)
    if not os.path.isdir(src):
        raise SystemExit(f"sync_tree.py: source {src!r} is not a directory")
    sync(src, dst, excludes, delete)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
