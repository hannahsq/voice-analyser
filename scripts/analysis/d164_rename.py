"""D-164 amendment 3: rename vocal-synth -> voice-analyser-synth and voice-bench -> voice-analyser-bench, and check that
a rename commit does nothing else.

The substitution maps vocal_synth, vocal-synth, voice_bench, voice-bench and VOICE_BENCH (as in VOICE_BENCH_ADAPTER) to
the new names, in file contents and path components. A name preceded by a letter, digit, "_" or "-" is left alone, so
other projects' names (e.g. chimera-vocal-synth) are untouched.

    python scripts/analysis/d164_rename.py apply REPO [PATH ...]        # rewrite tracked files (all, or only PATHs) in place; git mv renamed paths
    python scripts/analysis/d164_rename.py check REPO OLD NEW [PATH ...] # NEW's tree == OLD's tree with the substitution (all files, or only PATHs)

`check` exits 1 on any difference.
"""

from __future__ import annotations

import re
import subprocess
import sys

MAP = {"VOICE_BENCH": "VOICE_ANALYSER_BENCH", "voice_bench": "voice_analyser_bench", "voice-bench": "voice-analyser-bench",
       "vocal_synth": "voice_analyser_synth", "vocal-synth": "voice-analyser-synth"}
PAT = re.compile(r"(?<![\w-])(" + "|".join(MAP) + r")")


def subst(s: str) -> str:
    return PAT.sub(lambda m: MAP[m.group(1)], s)


def subst_bytes(b: bytes) -> bytes:
    if b"\0" in b:
        return b  # binary
    return subst(b.decode("utf-8")).encode("utf-8")


def _git(repo: str, *args: str) -> bytes:
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True).stdout


def _files(repo: str, ref: str | None) -> list[str]:
    """Tracked paths, without submodules (gitlinks)."""
    blobs = {f for f, oid in _tree(repo, ref or "HEAD").items() if " " not in oid}
    return sorted(blobs) if ref else [f for f in _git(repo, "ls-files").decode("utf-8").splitlines() if f in blobs]


def _tree(repo: str, ref: str) -> dict[str, str]:
    """{path: blob id} for blobs; submodules map to "commit <id>"."""
    out = {}
    for ln in _git(repo, "ls-tree", "-r", "--full-tree", ref).decode("utf-8").splitlines():
        meta, path = ln.split("	", 1)
        mode, kind, oid = meta.split()
        out[path] = oid if kind == "blob" else f"{kind} {oid}"
    return out


def _selected(path: str, only: list[str]) -> bool:
    return not only or any(path == p or path.startswith(p.rstrip("/") + "/") for p in only)


def apply(repo: str, only: list[str]) -> None:
    from pathlib import Path

    for f in _files(repo, None):
        if not _selected(f, only):
            continue
        p = Path(repo) / f
        b = p.read_bytes()
        nb = subst_bytes(b)
        if nb != b:
            p.write_bytes(nb)
            print("edited", f)
        nf = subst(f)
        if nf != f:
            (Path(repo) / nf).parent.mkdir(parents=True, exist_ok=True)
            _git(repo, "mv", f, nf)
            print("moved", f, "->", nf)


def check(repo: str, old: str, new: str, only: list[str]) -> int:
    to, tn = _tree(repo, old), _tree(repo, new)
    expect = {}
    for f, oid in to.items():
        sel = _selected(f, only)
        nf = subst(f) if sel else f
        if " " in oid:  # a submodule: its pinned commit must not change
            expect[nf] = oid
        else:
            blob = _git(repo, "cat-file", "blob", oid)
            expect[nf] = subst_bytes(blob) if sel else blob
    bad = [f"missing in {new}: {f}" for f in sorted(set(expect) - set(tn))]
    bad += [f"extra in {new}: {f}" for f in sorted(set(tn) - set(expect))]
    for f in sorted(set(expect) & set(tn)):
        got = tn[f] if " " in tn[f] else _git(repo, "cat-file", "blob", tn[f])
        if got != expect[f]:
            bad.append(f"differs: {f}")
    print(f"{repo}: {old} -> {new}: {len(expect)} files; " + ("the rename and nothing else" if not bad else f"{len(bad)} problems"))
    for b in bad:
        print("  " + b)
    return 1 if bad else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "apply" and len(a) >= 2:
        apply(a[1], a[2:])
    elif a and a[0] == "check" and len(a) >= 4:
        raise SystemExit(check(a[1], a[2], a[3], a[4:]))
    else:
        raise SystemExit(__doc__)
