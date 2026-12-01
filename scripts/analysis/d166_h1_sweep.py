"""D-166: does a source whose H1 dominates more than training covers make the F1 head read a phantom low peak, shifting the
formant chain down (F2 reading the true F1)? Synthetic women's vowels with aspiration, the LF source swept along Fant's
line to its end (Rd 2.7) and past it (Rk raised from Rd 2.7), read by v3.1 and D-160. CPU, inference only.

    python scripts/analysis/d166_h1_sweep.py run [MODEL ...]   -> cache/d166/<model>.json (one process per model)
    python scripts/analysis/d166_h1_sweep.py report            -> reports/analysis/d166/d166.{txt,json}
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports/analysis/d166"
CACHE = ROOT / "cache/d166"
FS = 16000
FAMILIES = {"v3.1": ("d040_5b_s1_b20k", "d040_5b_s2_b20k"), "D-160": ("d160_s1", "d160_s2")}
# Peterson & Barney (1952), women's means, F1-F3; F4 fixed
VOWELS = {"i": (310.0, 2790.0, 3310.0), "ɪ": (430.0, 2480.0, 3070.0), "u": (370.0, 950.0, 2670.0),
          "ɛ": (610.0, 2330.0, 2990.0), "ɑ": (850.0, 1220.0, 2810.0)}
CLOSE = ("i", "ɪ", "u")
F4 = 4300.0
BWS = (90.0, 110.0, 150.0, 200.0)
F0S = (200.0, 230.0)
HNR_DB = 15.0
SEEDS = (20, 21, 22)
ON_LINE = (1.0, 1.5, 2.0, 2.5, 2.7)
RK_FACTORS = (1.08, 1.15)  # from Rd 2.7
PHANTOM, SHIFT = 0.8, 0.1
EDGE, NONE = 0.10, 0.05
N_BOOT = 2000


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/analysis/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sources():
    """[(label, (ra, rk, rg))]: on Fant's line, then Rk raised from Rd 2.7."""
    d158 = _mod("d158_lf_offline")
    out = [(f"Rd {rd:g}", d158._line(rd)) for rd in ON_LINE]
    ra, rk, rg = d158._line(2.7)
    out += [(f"Rd 2.7 Rk x{f:g}", (ra, rk * f, rg)) for f in RK_FACTORS]
    assert all(d158._valid(*p) for _, p in out)
    return out


def _h(coefs):
    d = 20 * np.log10(np.abs(coefs))
    return float(d[0] - d[1]), float(d[0] - d[3])


def _audio(F, f0, seed, coefs):
    """D-158's clip (`_audio`) with the vowel's F1-F4 and bandwidths, and aspiration at HNR_DB."""
    from vocal_analysis.synth import sampler, tract, voice

    orig = voice.source_coefficients
    voice.source_coefficients = lambda rd, k_max=len(coefs): np.broadcast_to(coefs[:k_max], np.shape(rd) + (k_max,)).copy()
    try:
        C = int(3.0 * FS / voice.CTRL) + 1
        tc = np.arange(C) * voice.CTRL / FS
        pf = np.full((C, tract.N_POLES), np.nan)
        pb = pf.copy()
        pf[:, :4], pb[:, :4] = (*F, F4), BWS
        rng = np.random.default_rng(int(1660 + 1000 * seed + f0 + F[0]))
        tr = voice.Trajectories(f0=f0 * 2 ** sampler._smooth_noise(rng, C, 150, 0.3 / 12), rd=np.full(C, 1.0),
                                voice_amp=np.clip(np.minimum(tc, tc[-1] - tc) / .02, 0, 1), whisper_amp=np.zeros(C),
                                fric_amp=np.zeros(C), poles_f=pf, poles_b=pb, zeros_f=np.zeros((C, 0)), zeros_b=np.zeros((C, 0)))
        y = voice.synthesize(tr, rng, jitter=0.01, shimmer_db=0.5, hnr_db=HNR_DB)["total"]
    finally:
        voice.source_coefficients = orig
    return 0.5 * y / np.abs(y).max()


def _keys():
    return [(src, v, f0, sd) for src, _ in sources() for v in VOWELS for f0 in F0S for sd in SEEDS]


def _key(k):
    return f"{k[0]}|{k[1]}|f{k[2]:.0f}|s{k[3]}"


def _score(r, F):
    n = len(r["voiced_p"])
    i = np.arange(int(0.2 * n), int(0.8 * n))
    i = i[(r["voiced_p"][i] > 0.5) & np.all(np.isfinite(r["formants"][i, :3]), 1)]
    if len(i) < 10:
        return None
    R = r["formants"][i, :3]
    d3 = np.abs(np.diff(np.log2(R[:, 2]))) * 1200
    return {"n": int(len(i)), "phantom": float(np.mean(R[:, 0] < PHANTOM * F[0])),
            "shift": float(np.mean(np.abs(np.log(R[:, 1] / F[0])) < np.log(1 + SHIFT))),
            "e1": float(np.median(np.log2(R[:, 0] / F[0])) * 1200), "f3_jump": float(np.median(d3))}


def cmd_run(models: list[str]) -> None:
    import torch

    from vocal_analysis.models.infer import analyse, load_teacher

    d158 = _mod("d158_lf_offline")
    torch.set_num_threads(6)
    dev = torch.device("cpu")
    CACHE.mkdir(parents=True, exist_ok=True)
    coefs = {lab: d158._coefs(p) for lab, p in sources()}
    for m in models:
        out = CACHE / f"{m}.json"
        if out.exists():
            continue
        md = load_teacher(str(ROOT / f"runs/{m}/ckpt_last.pt"), dev)[0]
        res = {}
        for k in _keys():
            F = VOWELS[k[1]]
            y = _audio(F, k[2], k[3], coefs[k[0]]).astype(np.float32)
            s = _score(analyse(md, y, dev), F)
            if s is not None:
                res[_key(k)] = s
        out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        print(m, len(res), flush=True)


def cmd_check() -> None:
    """Mechanics only, before registering: each source's H1-H2 and H1-H4, and one clip's length and finiteness."""
    d158 = _mod("d158_lf_offline")
    for lab, p in sources():
        print(f"{lab:16s} Ra {p[0]:.3f} Rk {p[1]:.3f} Rg {p[2]:.3f}  H1-H2 {_h(d158._coefs(p))[0]:5.1f}  H1-H4 {_h(d158._coefs(p))[1]:5.1f} dB")
    y = _audio(VOWELS["i"], 230.0, 20, d158._coefs(sources()[-1][1]))
    print("clip", len(y), "samples, finite:", bool(np.all(np.isfinite(y))))


def cmd_report() -> None:
    rng = np.random.default_rng(166)
    d158 = _mod("d158_lf_offline")
    srcs = sources()
    labs = [lab for lab, _ in srcs]
    sc = {m: json.loads((CACHE / f"{m}.json").read_text(encoding="utf-8")) for ms in FAMILIES.values() for m in ms}
    cells = [(v, f0, sd) for v in VOWELS for f0 in F0S for sd in SEEDS]

    def val(m, lab, cell, q="phantom"):
        x = sc[m].get(_key((lab, *cell)))
        return np.nan if x is None else x[q]

    def contrast(m, hi_labs, lo_lab, sel=lambda c: True):
        """Paired over cells: mean over hi_labs minus lo_lab; mean and bootstrap interval over cells."""
        d = np.array([np.nanmean([val(m, h, c) for h in hi_labs]) - val(m, lo_lab, c) for c in cells if sel(c)])
        d = d[np.isfinite(d)]
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)]
        return float(d.mean()), *map(float, np.percentile(b, [2.5, 97.5]))

    L = [f"D-166: women's vowels (Peterson & Barney 1952), f0 {', '.join(f'{f:g}' for f in F0S)} Hz, aspiration "
         f"{HNR_DB:g} dB HNR, LF along Fant's line and past its end; v3.1 and D-160",
         f"phantom F1: read F1 < {PHANTOM} x true F1; chain shift: read F2 within {SHIFT:.0%} of true F1; "
         "F3 jump: median frame-to-frame |change| (cents)", ""]
    L.append("Sources: " + "; ".join(f"{lab} (H1-H2 {_h(d158._coefs(p))[0]:.1f} dB)" for lab, p in srcs))
    L.append("")
    for q, name in (("phantom", "phantom-F1 share"), ("shift", "chain-shift share"), ("e1", "F1 error (median, cents)"),
                    ("f3_jump", "F3 jump (cents)")):
        L.append(f"{name}, mean over cells, per source (close vowels / others):")
        for fam, ms in FAMILIES.items():
            for m in ms:
                row = []
                for lab in labs:
                    c = np.nanmean([val(m, lab, cl, q) for cl in cells if cl[0] in CLOSE])
                    o = np.nanmean([val(m, lab, cl, q) for cl in cells if cl[0] not in CLOSE])
                    row.append(f"{c:6.2f}/{o:6.2f}" if q in ("phantom", "shift") else f"{c:+6.0f}/{o:+6.0f}")
                L.append(f"  {m:18s} " + "  ".join(row))
        L.append("")
    js, readings = {}, {}
    off = [lab for lab in labs if "Rk" in lab]
    for fam, ms in FAMILIES.items():
        for rule, hi, lo in (("R1 past the edge (off-line mean - Rd 2.7)", off, "Rd 2.7"),
                             ("R2 within range (Rd 2.7 - Rd 1)", ["Rd 2.7"], "Rd 1")):
            res = {m: contrast(m, hi, lo) for m in ms}
            js[f"{fam}|{rule}"] = res
            up = all(r[0] >= EDGE and r[1] > 0 for r in res.values())
            flat = all(abs(r[0]) < NONE for r in res.values())
            readings[f"{fam}: {rule}"] = "more phantom F1" if up else "no effect" if flat else "mixed"
            L.append(f"{fam} {rule}: " + "; ".join(f"{m} {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]" for m, r in res.items())
                     + f" -> {readings[f'{fam}: {rule}']}")
            for grp, sel in (("close", lambda c: c[0] in CLOSE), ("others", lambda c: c[0] not in CLOSE)):
                g = {m: contrast(m, hi, lo, sel) for m in ms}
                L.append(f"    {grp}: " + "; ".join(f"{m} {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]" for m, r in g.items()))
    peak = max(np.nanmean([val(m, lab, c) for c in cells]) for ms in FAMILIES.values() for m in ms for lab in labs)
    if peak < NONE:
        readings["overall"] = "not reproduced by the source alone (phantom share < 0.05 in every source and model)"
    L += ["", "Readings:"] + [f"  {k}: {v}" for k, v in readings.items()]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "d166.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "d166.json").write_text(json.dumps({"contrasts": js, "readings": readings, "scores": sc}, indent=1,
                                              ensure_ascii=False), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    if a and a[0] == "run":
        cmd_run(a[1:] or [m for ms in FAMILIES.values() for m in ms])
    elif a == ["check"]:
        cmd_check()
    elif a == ["report"]:
        cmd_report()
    else:
        raise SystemExit(__doc__)
