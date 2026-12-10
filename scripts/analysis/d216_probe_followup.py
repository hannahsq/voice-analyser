"""D-216: D-211's arms on the low-f0 F1 probes (D-130, D-131) and the length-head probes (D-132, D-134, D-135), against
v3.1's recipe (5b). Descriptive; informs the B-or-v3.1 call, decides nothing on its own.

Scoring uses each probe's own script (chain: scripts/analysis/chains/d216.sh). Then:
    python scripts/analysis/d216_probe_followup.py analyse   -> reports/analysis/d216/d216.txt, d216.json, full_*.txt
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/analysis/d216"
REF = ("d040_5b_s1_b20k", "d040_5b_s2_b20k")
ARMS = {"B": ("d211_b_s1_b20k", "d211_b_s2_b20k"), "B+I": ("d211_bi_s1_b20k", "d211_bi_s2_b20k")}
NB = 1000


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/analysis/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _within_slope(x, y, cell):
    """Fixed-effects slope of y on x within cells (D-132's)."""
    dx, dy = x.astype(float).copy(), y.astype(float).copy()
    for c in np.unique(cell):
        m = cell == c
        dx[m] -= dx[m].mean()
        dy[m] -= dy[m].mean()
    ok = np.isfinite(dy)
    return float((dx[ok] * dy[ok]).sum() / (dx[ok] ** 2).sum())


def _compare(label, unit, ideal, per_model, resample, n_units, rng):
    """per_model(name, idx) -> value on resampled units idx. Group = seed mean. Paired bootstrap of arm - 5b."""
    allx = np.arange(n_units)
    ref_each = [per_model(n, allx) for n in REF]
    out = {"measure": label, "unit": unit, "ideal": ideal, "5b": float(np.mean(ref_each)), "5b_each": ref_each, "arms": {}}
    lines = [f"{label} ({unit}{'' if ideal is None else f'; ideal {ideal:g}'})",
             f"  5b   {np.mean(ref_each):+8.3f}  (seeds {ref_each[0]:+.3f}, {ref_each[1]:+.3f})"]
    boots = {a: [] for a in ARMS}
    for _ in range(NB):
        idx = resample(rng)
        r = np.mean([per_model(n, idx) for n in REF])
        for a, names in ARMS.items():
            boots[a].append(np.mean([per_model(n, idx) for n in names]) - r)
    for a, names in ARMS.items():
        each = [per_model(n, allx) for n in names]
        d = float(np.mean(each) - np.mean(ref_each))
        lo, hi = np.percentile(boots[a], [2.5, 97.5])
        beyond = (min(each) > max(ref_each)) if d > 0 else (max(each) < min(ref_each))
        real = bool((lo > 0 or hi < 0) and beyond)
        toward = None
        if ideal is not None:
            toward = bool(abs(np.mean(each) - ideal) < abs(np.mean(ref_each) - ideal))
        out["arms"][a] = {"value": float(np.mean(each)), "each": each, "diff": d, "ci": [float(lo), float(hi)],
                          "seeds_beyond": bool(beyond), "real": real, "toward_ideal": toward}
        tag = "REAL" if real else "not real"
        if real and toward is not None:
            tag += ", towards ideal" if toward else ", away from ideal"
        lines.append(f"  {a:4s} {np.mean(each):+8.3f}  (seeds {each[0]:+.3f}, {each[1]:+.3f}); minus 5b {d:+.3f} "
                     f"[{lo:+.3f}, {hi:+.3f}]; {tag}")
    return out, lines


def cmd_analyse() -> None:
    rng = np.random.default_rng(216)
    d130, d131, d132, d134, d135 = (_mod(n) for n in ("d130_sweep", "d131_context", "d132_length_f0",
                                                    "d134_vowel_length", "d135_chimera"))
    models = REF + sum(ARMS.values(), ())
    res, lines = [], ["D-216: D-211's arms (B, B+I) against 5b on the low-f0 F1 and length-head probes. Values are seed means; "
                      "differences arm - 5b with a paired 95 % bootstrap; REAL = interval excludes 0 and both of the arm's seeds "
                      "lie beyond both 5b seeds (registered rule).", ""]

    def add(r):
        res.append(r[0])
        lines.extend(r[1] + [""])

    # ---- P1: the low-f0 F1 overread (D-131's measure: median signed F1 error, cents; frames inside Story's box,
    #      p(sonorant) > 0.5, true F1 >= f0; clean, slow sweeps)
    lines.append("P1, the low-f0 F1 overread")
    base_items = d131._d130_items()
    base = {n: np.load(d130.RAW / f"{n}_raw.npz") for n in models}
    jit_items = json.loads((d131.CACHE / "jit" / "meta.json").read_text())["items"]
    jit = {n: np.load(d131.RAW / f"{n}_jit_raw.npz") for n in models}
    for f0 in d131.F0S:
        for tag, items, cache, get in (
                ("D-130 clips", [it for it in base_items if it["f0"] == f0], d130.CACHE,
                 lambda n: lambda it: (base[n][f"{it['name']}|clean|F"], base[n][f"{it['name']}|clean|son"])),
                ("D-131 J clips (speech-like source)", [it for it in jit_items if it["f0"] == f0], d131.CACHE / "jit",
                 lambda n: lambda it: (jit[n][f"{it['name']}|F"], jit[n][f"{it['name']}|son"]))):
            errs = {n: d131._errors(items, cache, get(n)) for n in models}
            k = len(items)
            add(_compare(f"F1 median signed error, f0 {f0:g} Hz, {tag}, {k} clips", "cents", 0.0,
                         lambda n, idx, errs=errs: float(np.median(np.concatenate([errs[n][i] for i in idx]))),
                         lambda r, k=k: r.integers(0, k, k), k, rng))

    # ---- D-132's clips: F1 pitch slope (P1, secondary) and the length head (P2)
    items = json.loads((d132.CACHE / "meta.json").read_text())["items"]
    est = {n: np.load(d132.RAW / f"{n}.npz")["est"] for n in models}
    L = np.log2([it["length"] for it in items])
    x = np.log2([it["f0"] for it in items])
    lcell = np.array([f"{it['length']}_{it['vowel']}" for it in items])
    fcell = np.array([f"{it['vowel']}_{it['f0']}_{it['seed']}" for it in items])

    def by_cells(cell):
        cells = np.unique(cell)
        idx = [np.flatnonzero(cell == c) for c in cells]
        return (lambda r: np.concatenate([idx[i] for i in r.integers(0, len(cells), len(cells))])), len(items)

    rs, n = by_cells(lcell)
    add(_compare("F1 pitch slope within (length, vowel) cells, D-132's clips", "cents per octave of f0", 0.0,
                 lambda m, i: _within_slope(x[i], 1200 * est[m][i, 2], lcell[i]), rs, n, rng))
    lines.append("P2, the length head")
    add(_compare("Length pitch slope within (length, vowel) cells, D-132's clips", "cm per octave of f0", 0.0,
                 lambda m, i: _within_slope(x[i], 2 ** est[m][i, 0], lcell[i]), rs, n, rng))
    rs, n = by_cells(fcell)
    add(_compare("Length scaling: slope of log estimate on log true length within (vowel, f0, seed) cells, D-132's "
                 "cascade clips", "log/log", 1.0, lambda m, i: _within_slope(L[i], est[m][i, 0], fcell[i]), rs, n, rng))
    add(_compare("Length bias, D-132's cascade clips", "cm, median estimate - truth", 0.0,
                 lambda m, i: float(np.median(2 ** est[m][i, 0] - 2 ** L[i])), rs, n, rng))

    kitems = json.loads((d134.CACHE / "meta.json").read_text())["items"]
    kest = {m: np.load(d134.RAW / f"{m}.npz")["est"] for m in models}
    kL = np.log2([it["length"] for it in kitems])
    kcell = np.array([f"{it['vowel']}_{it['f0']}_{it['seed']}" for it in kitems])
    kc = np.unique(kcell)
    kidx = [np.flatnonzero(kcell == c) for c in kc]
    krs = lambda r: np.concatenate([kidx[i] for i in r.integers(0, len(kc), len(kc))])  # noqa: E731
    add(_compare("Length scaling on KL renders (D-134 arm B), within (vowel, f0, seed) cells", "log/log", 1.0,
                 lambda m, i: _within_slope(kL[i], kest[m][i, 0], kcell[i]), krs, len(kitems), rng))
    add(_compare("Length bias on KL renders (D-134 arm B)", "cm, median estimate - truth", 0.0,
                 lambda m, i: float(np.median(2 ** kest[m][i, 0] - 2 ** kL[i])), krs, len(kitems), rng))

    pitems = json.loads((d135.CACHE / "posture" / "meta.json").read_text())["items"]
    ok = np.array([it["min_area_cm2"] >= 0.1 for it in pitems])
    pL = np.log2([it["length_cm"] for it, k in zip(pitems, ok) if k])
    pest = {m: np.load(d135.RAW / f"{m}.npz")["posture"][ok] for m in models}
    one = np.zeros(len(pL), int)
    np_ = len(pL)
    add(_compare(f"Length scaling on CHIMERA's own postures (D-135 arm 2, {np_} open)", "log/log", 1.0,
                 lambda m, i: _within_slope(pL[i], pest[m][i, 0], one[i]), lambda r: r.integers(0, np_, np_), np_, rng))
    add(_compare(f"Length bias on CHIMERA's own postures (D-135 arm 2)", "cm, mean estimate - truth", 0.0,
                 lambda m, i: float(np.mean(2 ** pest[m][i, 0] - 2 ** pL[i])), lambda r: r.integers(0, np_, np_), np_, rng))
    sitems = json.loads((d135.CACHE / "story" / "meta.json").read_text())["items"]
    sL = np.array([it["length_cm"] for it in sitems])
    sest = {m: np.load(d135.RAW / f"{m}.npz")["story"] for m in models}
    ns = len(sitems)
    add(_compare("Length bias, Story's shapes through CHIMERA (D-135 arm 1)", "cm, mean estimate - truth", 0.0,
                 lambda m, i: float(np.mean(2 ** sest[m][i, 0] - sL[i])), lambda r: r.integers(0, ns, ns), ns, rng))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "d216.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "d216.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines), flush=True)
    _full(d130, d132, d134, d135)


def _full(d130, d132, d134, d135) -> None:
    """Supplementary: each probe's own report with the arms in place of D-128's students, unchanged otherwise."""
    import contextlib
    import io

    d130.OUT = OUT / "full_d130"
    with contextlib.redirect_stdout(io.StringIO()):
        d130.cmd_analyse(list(REF), [(a, list(n)) for a, n in ARMS.items()])
    for mod, name, src in ((d132, "d132", "d132_v2.txt"), (d134, "d134", "d134_v2.txt"), (d135, "d135", "d135.txt")):
        for a, names in ARMS.items():
            mod.OUT = OUT / "tmp"
            mod.STUDENTS = names
            with contextlib.redirect_stdout(io.StringIO()):
                mod.cmd_analyse()
            txt = (mod.OUT / src).read_text(encoding="utf-8")
            txt = (txt.replace("students (mean of four)", f"{a} (seed mean)".ljust(23)).replace("teacher (seed mean)", "5b (seed mean)     ")
                   .replace("teacher seed mean / students", f"5b seed mean / {a}").replace("teacher / students", f"5b / {a}"))
            (OUT / f"full_{name}_{a.replace('+', '')}.txt").write_text(txt, encoding="utf-8")
            (mod.OUT / src).unlink()
    (OUT / "tmp").rmdir()


if __name__ == "__main__":
    if sys.argv[1] == "analyse":
        cmd_analyse()
