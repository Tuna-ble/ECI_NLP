"""Download EventStoryLine (ESC) v1.5 and v0.9 into data/raw/ and verify SHA256 checksums.

The ESC repository (github.com/tommasoc80/EventStoryLine) is fetched with git (partial, sparse clone) at a pinned
commit; only the CAT-XML folders are copied:

    annotated_data/v1.5/  ->  data/raw/esc_v1.5/
    annotated_data/v0.9/  ->  data/raw/esc_v0.9/

Usage (from the ECI_NLP root):
    python -m data.scripts.download_esc --version all
    python -m data.scripts.download_esc --version v0.9 --update-checksums   # TV4 only: rewrite RAW_SHA256SUMS

Requires: git >= 2.25 on PATH. Python 3.7+, standard library only.
"""
import argparse
import hashlib
import logging
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Dict, List

ESC_REPO_URL = "https://github.com/tommasoc80/EventStoryLine.git"
ESC_COMMIT = "46edefee5e82e0917b823abe0a18bf8c7770f15c"  # HEAD of master on 2026-11-08
VERSIONS = {"v1.5": "annotated_data/v1.5", "v0.9": "annotated_data/v0.9"}
SKIP_NAMES = {".DS_Store"}  # macOS metadata shipped in the ESC repo; not data

log = logging.getLogger("download_esc")


def run_git(args, cwd=None):
    # type: (List[str], str) -> None
    cmd = ["git"] + args
    log.debug("run: %s", " ".join(cmd))
    try:
        subprocess.run(cmd, cwd=cwd, check=True)
    except FileNotFoundError:
        sys.exit("git not found on PATH; install git >= 2.25")
    except subprocess.CalledProcessError as exc:
        sys.exit("git command failed (exit %d): %s" % (exc.returncode, " ".join(cmd)))


def _force_remove(func, path, _exc_info):
    # git object files are read-only on Windows; make them writable and retry
    os.chmod(path, stat.S_IWRITE)
    func(path)


def remove_tree(path):
    # type: (str) -> None
    if os.path.isdir(path):
        shutil.rmtree(path, onerror=_force_remove)


def fetch_esc(clone_dir, repo_url, commit, versions):
    # type: (str, str, str, List[str]) -> None
    """Sparse, blob-less clone of ESC checked out at `commit` with only the requested version folders."""
    run_git(["clone", "--quiet", "--filter=blob:none", "--no-checkout",
             "--config", "core.autocrlf=false", "--config", "core.eol=lf",
             repo_url, clone_dir])
    run_git(["sparse-checkout", "init", "--cone"], cwd=clone_dir)
    run_git(["sparse-checkout", "set"] + [VERSIONS[v] for v in versions], cwd=clone_dir)
    run_git(["checkout", "--quiet", commit], cwd=clone_dir)


def copy_version(clone_dir, version, raw_dir):
    # type: (str, str, str) -> str
    src = os.path.join(clone_dir, *VERSIONS[version].split("/"))
    if not os.path.isdir(src):
        sys.exit("folder %s not found in ESC repo at the pinned commit" % VERSIONS[version])
    dst = os.path.join(raw_dir, "esc_" + version)
    remove_tree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*SKIP_NAMES))
    return dst


def sha256_file(path):
    # type: (str) -> str
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_tree(raw_dir, version):
    # type: (str, str) -> Dict[str, str]
    """Map 'esc_<version>/<relative path>' (forward slashes) -> sha256 for every file of one version."""
    base = os.path.join(raw_dir, "esc_" + version)
    out = {}  # type: Dict[str, str]
    for root, dirs, files in os.walk(base):
        dirs.sort()
        for name in sorted(files):
            if name in SKIP_NAMES:
                continue
            full = os.path.join(root, name)
            rel = os.path.relpath(full, raw_dir).replace(os.sep, "/")
            out[rel] = sha256_file(full)
    return out


def read_checksums(path):
    # type: (str) -> Dict[str, str]
    """Read a sha256sum-style file: '<hex>  <path>' per line; '#' lines are comments."""
    out = {}  # type: Dict[str, str]
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("  ", 1)
            if len(parts) != 2 or len(parts[0]) != 64:
                sys.exit("%s:%d: malformed checksum line" % (path, lineno))
            out[parts[1]] = parts[0]
    return out


def write_checksums(path, sums, commit):
    # type: (str, Dict[str, str], str) -> None
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# SHA256 of data/raw/ produced by data/scripts/download_esc.py\n")
        f.write("# source: %s @ %s\n" % (ESC_REPO_URL, commit))
        for rel in sorted(sums):
            f.write("%s  %s\n" % (sums[rel], rel))


def verify(version, actual, expected):
    # type: (str, Dict[str, str], Dict[str, str]) -> bool
    prefix = "esc_%s/" % version
    exp = {k: v for k, v in expected.items() if k.startswith(prefix)}
    if not exp:
        log.error("%s: no entries in checksum file; run with --update-checksums first (TV4)", version)
        return False
    missing = sorted(set(exp) - set(actual))
    extra = sorted(set(actual) - set(exp))
    changed = sorted(k for k in exp if k in actual and actual[k] != exp[k])
    for kind, items in (("missing", missing), ("unexpected", extra), ("checksum mismatch", changed)):
        for k in items[:10]:
            log.error("%s: %s", kind, k)
        if len(items) > 10:
            log.error("... and %d more %s files", len(items) - 10, kind)
    ok = not (missing or extra or changed)
    log.info("%s: %d files, checksum %s", version, len(actual), "OK" if ok else "FAILED")
    return ok


def main(argv=None):
    # type: (List[str]) -> int
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--version", choices=["v1.5", "v0.9", "all"], default="all")
    p.add_argument("--raw-dir", default=os.path.join("data", "raw"), help="output folder (default: data/raw)")
    p.add_argument("--checksums", default=os.path.join("data", "RAW_SHA256SUMS"))
    p.add_argument("--repo-url", default=ESC_REPO_URL)
    p.add_argument("--commit", default=ESC_COMMIT)
    p.add_argument("--update-checksums", action="store_true",
                   help="rewrite the checksum entries of the downloaded versions instead of verifying (TV4 only)")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")

    versions = ["v1.5", "v0.9"] if args.version == "all" else [args.version]
    if not os.path.isdir(args.raw_dir):
        os.makedirs(args.raw_dir)

    tmp = tempfile.mkdtemp(prefix=".esc_clone_", dir=args.raw_dir)
    try:
        clone_dir = os.path.join(tmp, "EventStoryLine")
        log.info("fetching %s @ %s", args.repo_url, args.commit[:10])
        fetch_esc(clone_dir, args.repo_url, args.commit, versions)
        for v in versions:
            dst = copy_version(clone_dir, v, args.raw_dir)
            log.info("%s -> %s", VERSIONS[v], dst)
    finally:
        remove_tree(tmp)

    expected = read_checksums(args.checksums)
    actual = {}  # type: Dict[str, str]
    for v in versions:
        actual[v] = hash_tree(args.raw_dir, v)

    if args.update_checksums:
        merged = {k: h for k, h in expected.items() if not any(k.startswith("esc_%s/" % v) for v in versions)}
        for v in versions:
            merged.update(actual[v])
        write_checksums(args.checksums, merged, args.commit)
        log.info("wrote %d entries to %s", len(merged), args.checksums)
        return 0

    ok = all([verify(v, actual[v], expected) for v in versions])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
