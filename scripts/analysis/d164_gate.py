"""D-164 phase 4: the reproduction gate. Compares bench v1.0's re-scoring of D-163 (a gate directory made by
chains/d164_gate.sh) with D-163's committed reports, line by line, after dropping the lines the bench does not produce
(amendment 1: the dropped-formant lines of d163.txt and the B2 section of reported.txt). Also, as diagnostics that
decide nothing: the gold-set predictions, suite metrics, probe scores and closed-phase columns against D-163's caches.

    python scripts/analysis/d164_gate.py GATE_DIR               -> reports/analysis/d164/gate.{txt,json}
    python scripts/analysis/d164_gate.py GATE_DIR --tolerance   -> reports/analysis/d164/gate_tolerance.txt (amendment 3)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D163 = ROOT / "reports/analysis/d163"
OUT = ROOT / "reports/analysis/d164"
MODELS = ("d040_5b_s1_b20k", "d040_5b_s2_b20k", "teacher_v2_d16k", "teacher_v2s1_d16k")
NUM = re.compile(r"[-+]?\d+\.\d+|[-+]?\d+|nan")


def _d163_reading() -> list[str]:
    """d163.txt without its dropped-formant block (from "Dropped formant" to the blank line after it)."""
    out, skip = [], False
    for ln in (D163 / "d163.txt").read_text(encoding="utf-8").splitlines():
        if ln.startswith("Dropped formant"):
            skip = True
            continue
        if skip:
            if ln == "":
                skip = False
            continue
        out.append(ln)
    return out


def _d163_reported() -> list[str]:
    """reported.txt up to its B2 section (the blank line before "Dropped-F2 share by B2")."""
    lines = (D163 / "reported.txt").read_text(encoding="utf-8").splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("Dropped-F2 share by B2"))
    return lines[:i - 1]


def _compare(name: str, got: list[str], want: list[str]) -> dict:
    diffs = []
    for k in range(max(len(got), len(want))):
        a = got[k] if k < len(got) else None
        b = want[k] if k < len(want) else None
        if a == b:
            continue
        d = {"line": k + 1, "bench": a, "d163": b}
        if a is not None and b is not None:
            na, nb = NUM.findall(a), NUM.findall(b)
            if len(na) == len(nb) and NUM.sub("#", a) == NUM.sub("#", b):
                d["max_abs_diff"] = max(abs(float(x) - float(y)) for x, y in zip(na, nb) if x != "nan" and y != "nan")
        diffs.append(d)
    return {"file": name, "lines": len(want), "identical": not diffs, "diffs": diffs}


def _within(x: str, y: str) -> bool:
    """Amendment 3: 3 significant figures, or one unit of the last printed decimal where that is coarser."""
    if x == "nan" or y == "nan":
        return x == y
    a, b = float(x), float(y)
    unit = 10.0 ** -(len(y.split(".")[1]) if "." in y else 0)
    big = max(abs(a), abs(b))
    sig = 10.0 ** (np.floor(np.log10(big)) - 2) if big > 0 else 0.0
    return abs(a - b) <= max(unit, sig) * (1 + 1e-9)


def tolerance(G: Path) -> None:
    """Amendment 3's check on a gate directory -> reports/analysis/d164/gate_tolerance.txt."""
    out_dir = G / "work/out"
    pairs = [("gold_dev.txt", (D163 / "gold_dev.txt").read_text(encoding="utf-8").splitlines()),
             ("gold_semi.txt", (D163 / "gold_semi.txt").read_text(encoding="utf-8").splitlines()),
             ("reading.txt", _d163_reading()), ("reported.txt", _d163_reported())]
    L = ["D-164 phase 4 under amendment 3's tolerance: each printed number within 3 significant figures of D-163's "
         "(or one unit of its last printed decimal where coarser), and every line's text otherwise identical", ""]
    ok = True
    for name, want in pairs:
        got = (out_dir / name).read_text(encoding="utf-8").splitlines()
        bad, n_diff = [], 0
        if len(got) != len(want):
            bad.append(f"    {len(got)} lines against {len(want)}")
        for k, (a, b) in enumerate(zip(got, want)):
            if a == b:
                continue
            n_diff += 1
            na, nb = NUM.findall(a), NUM.findall(b)
            if len(na) != len(nb) or NUM.sub("#", a) != NUM.sub("#", b):
                bad.append(f"    line {k + 1}: text differs")
            else:
                bad += [f"    line {k + 1}: {x} against {y} outside the tolerance"
                        for x, y in zip(na, nb) if x != y and not _within(x, y)]
        ok &= not bad
        L.append(f"  {name:14s} {len(want):3d} lines, {n_diff} differ: " + ("WITHIN TOLERANCE" if not bad else "OUTSIDE"))
        L += bad
    L += ["", f"Gate under amendment 3: {'PASSES' if ok else 'FAILS'}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate_tolerance.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def _leaves(x, pre=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, f"{pre}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _leaves(v, f"{pre}[{i}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield pre, float(x)


def _json_diff(a: dict, b: dict) -> dict:
    la, lb = dict(_leaves(a)), dict(_leaves(b))
    common = sorted(set(la) & set(lb))
    d = [abs(la[k] - lb[k]) for k in common if np.isfinite(la[k]) and np.isfinite(lb[k])]
    return {"n": len(common), "only_bench": len(set(la) - set(lb)), "only_d163": len(set(lb) - set(la)),
            "n_differ": int(sum(x > 0 for x in d)), "max_abs_diff": float(max(d)) if d else 0.0}


def _arr_diff(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return {"shape": [list(a.shape), list(b.shape)]}
    fa, fb = np.isfinite(a), np.isfinite(b)
    both = fa & fb
    d = np.abs(a[both] - b[both])
    return {"n": int(a.size), "nan_mismatch": int((fa != fb).sum()), "n_differ": int((d > 0).sum()),
            "max_abs_diff": float(d.max()) if d.size else 0.0}


def main() -> None:
    G = Path(sys.argv[1]).resolve()
    out_dir, cache, probes = G / "work/out", G / "work/cache", G / "work/reports/probes"
    res: dict = {"gate_dir": str(G), "files": []}
    pairs = [("gold_dev.txt", "gold_dev.txt", None), ("gold_semi.txt", "gold_semi.txt", None),
             ("reading.txt", "d163.txt", _d163_reading), ("reported.txt", "reported.txt", _d163_reported)]
    for mine, theirs, filt in pairs:
        p = out_dir / mine
        want = filt() if filt else (D163 / theirs).read_text(encoding="utf-8").splitlines()
        if not p.exists():
            res["files"].append({"file": f"{mine} vs d163/{theirs}", "lines": len(want), "identical": False,
                                 "missing": True, "diffs": []})
            continue
        res["files"].append(_compare(f"{mine} vs d163/{theirs}", p.read_text(encoding="utf-8").splitlines(), want))
    res["pass"] = all(f["identical"] for f in res["files"])

    diag: dict = {"gold": {}, "suite": {}, "probes": {}, "closed_phase": {}}
    for f in sorted(cache.glob("*__*__*.npz")):
        ref = ROOT / "cache/d163" / f.name
        if ref.exists():
            a, b = np.load(f, allow_pickle=True), np.load(ref, allow_pickle=True)
            diag["gold"][f.stem] = {k: _arr_diff(a[k], b[k]) for k in ("est", "prob") if k in a.files and k in b.files}
    for m in MODELS:
        p, q = cache / f"suite_{m}.json", ROOT / f"cache/d163/suite_{m}.json"
        if p.exists() and q.exists():
            diag["suite"][m] = _json_diff(json.loads(p.read_text(encoding="utf-8")), json.loads(q.read_text(encoding="utf-8")))
    for pdir in sorted(x for x in probes.iterdir() if x.is_dir()) if probes.exists() else []:
        for m in MODELS:
            p, q = pdir / f"{m}.json", ROOT / "reports/probes" / pdir.name / f"{m}.json"
            if p.exists() and q.exists():
                diag["probes"][f"{pdir.name}/{m}"] = _json_diff(json.loads(p.read_text(encoding="utf-8")),
                                                                json.loads(q.read_text(encoding="utf-8")))
    cp = cache / "closed_phase.npz"
    if cp.exists():
        a, b = np.load(cp), np.load(ROOT / "cache/m3w/ptdb_egg_sub.npz", allow_pickle=True)
        diag["closed_phase"] = {m: _arr_diff(a[m], b[m]) for m in MODELS if m in a.files}
    res["diagnostics"] = diag

    L = ["D-164 phase 4, the reproduction gate: bench v1.0rc1's re-scoring of D-163 against D-163's reports, to the "
         "printed decimal (amendment 1's scope)", ""]
    for f in res["files"]:
        L.append(f"  {f['file']:40s} {f['lines']:3d} lines: " + ("MISSING" if f.get("missing") else "IDENTICAL" if f["identical"] else f"{len(f['diffs'])} differ"))
        for d in f["diffs"]:
            L += [f"    line {d['line']}" + (f" (max |diff| {d['max_abs_diff']:g})" if "max_abs_diff" in d else ""),
                  f"      bench: {d['bench']}", f"      d163:  {d['d163']}"]
    L += ["", f"Gate: {'PASSES' if res['pass'] else 'FAILS: find the cause before release (D-164 phase 4)'}", "",
          "Diagnostics (deciding nothing): largest |difference| from D-163's caches"]
    for kind, d in diag.items():
        for k, v in d.items():
            vs = v.values() if kind in ("gold",) else [v]
            for x in vs:
                if x.get("n_differ") or x.get("nan_mismatch") or x.get("only_bench") or x.get("only_d163") or "shape" in x:
                    L.append(f"  {kind:12s} {k}: {x}")
        n_same = sum(1 for v in d.values() for x in (v.values() if kind == "gold" else [v])
                     if not (x.get("n_differ") or x.get("nan_mismatch") or x.get("only_bench") or x.get("only_d163") or "shape" in x))
        L.append(f"  {kind:12s} {n_same} of {sum(len(v) if kind == 'gold' else 1 for v in d.values())} identical")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT / "gate.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--tolerance" in sys.argv:
        tolerance(Path(next(a for a in sys.argv[1:] if a != "--tolerance")).resolve())
    else:
        main()
