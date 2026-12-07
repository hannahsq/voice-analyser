"""D-210: does a no-ripple prior (the area's harmonic energy on the load impedance's peaks, 1-7 kHz) pick the true area
pulse out of D-209's family of exact solutions? Against a nominal-glottis convention. CPU only; needs D-209's cache.

    python scripts/analysis/d210_ripple_prior.py all [--d209 cache/d209] [--out cache/d210] [--report reports/analysis/d210]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BAND = (1000.0, 7000.0)
MIN_HARM = 4
NOMINAL_P = 7750.0
N_BOOT = 1000
WORKERS = int(os.environ.get("D210_WORKERS", "12"))
FIELDS = ("gap", "oq", "sq", "shape")


def ripple_score(cy: np.ndarray, f0: float, W_of) -> float:
    A = np.fft.rfft(cy) / len(cy)
    k = np.arange(len(A))
    band = (k >= 1) & (k * f0 >= BAND[0]) & (k * f0 <= BAND[1])
    if band.sum() < MIN_HARM:
        return np.nan
    P = np.abs(A[band]) ** 2
    W = W_of(k[band] * f0)
    W = W / W.mean()
    return float(np.sum(W * P) / np.sum(P))


def _clip(args):
    k, i, status, d209 = args
    import d209_area_ambiguity as m
    from d202_resynth_source import nominal_glottis
    from voice_analyser_synth.synth import interactive as isrc
    d = m._draw(int(i))
    area, y, resp, g, shape = m.make_clip(d)
    ug = m.glottal_flow(y, resp)
    sl = slice(int(m.WIN[0] * m.FS), int(m.WIN[1] * m.FS))
    f0 = d["f0"]

    def W_of(f):
        z, _ = isrc.tract_frequency_responses(shape, f, sub_scale=g.sub_scale, sub_gain=1.0)
        return np.abs(z) ** 2
    nl, npr = len(m.LEVELS), len(m.PRESSURES)
    score = np.full((nl, npr), np.nan)
    peak = np.full((nl, npr), np.nan)
    for li in range(nl):
        for pi in range(npr):
            if status[li, pi] != 0:
                continue
            a = m.invert(ug * m.LEVELS[li], resp, g, m.PRESSURES[pi], sl)
            peak[li, pi] = a.max()
            score[li, pi] = ripple_score(m.cycle(a, f0, m.WIN[0]), f0, W_of)
    s_true = ripple_score(m.cycle(area[sl], f0, m.WIN[0]), f0, W_of)
    return k, score, peak, s_true, nominal_glottis(d["L"]).peak_area_cm2


def cmd_scores(d209: Path, out: Path):
    p = out / "scores.npz"
    if p.exists():
        return
    import d209_area_ambiguity as m
    assert np.isclose(m.PRESSURES, NOMINAL_P).sum() == 1, "the nominal pressure must be a grid point"
    z = dict(np.load(d209 / "clips.npz"))
    keep = np.flatnonzero(z["exact"] < m.EXACT_TOL)
    S = np.full(z["status"].shape, np.nan)
    PK = np.full(z["status"].shape, np.nan)
    st = np.full(len(z["i"]), np.nan)
    nom = np.full(len(z["i"]), np.nan)
    jobs = [(int(k), int(z["i"][k]), z["status"][k], d209) for k in keep]
    with ProcessPoolExecutor(WORKERS) as ex:
        for k, s, pk, s_t, npk in ex.map(_clip, jobs, chunksize=2):
            S[k], PK[k], st[k], nom[k] = s, pk, s_t, npk
    np.savez(p, keep=keep, score=S, peak=PK, s_true=st, nominal_peak=nom)


def _boot(x, rng):
    m = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(N_BOOT)]
    return float(np.median(x)), np.percentile(m, [2.5, 97.5])


def cmd_report(d209: Path, out: Path, rep: Path):
    import d209_area_ambiguity as m
    rep.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([m.SEED, 210])
    z = dict(np.load(d209 / "clips.npz"))
    s = dict(np.load(out / "scores.npz"))
    keep = s["keep"]
    pi_nom = int(np.flatnonzero(np.isclose(m.PRESSURES, NOMINAL_P))[0])
    truth = {f: z[f"truth_{f}"] for f in ("gap", "oq", "sq")}
    rows = []
    for k in keep:
        S = s["score"][k]
        if not np.isfinite(S).any():
            rows.append(None)
            continue
        sel = np.unravel_index(np.nanargmin(S), S.shape)
        col = s["peak"][k][:, pi_nom]
        conv = (int(np.nanargmin(np.abs(col - s["nominal_peak"][k]))), pi_nom) if np.isfinite(col).any() else None
        fam = {f: np.nanmedian(np.where(z["status"][k] == 0, z[f"M_{f}"][k], np.nan)) for f in FIELDS}
        r = {"k": int(k), "sel": sel, "conv": conv,
             "pct_true": float(np.mean(S[np.isfinite(S)] < s["s_true"][k])) if np.isfinite(s["s_true"][k]) else np.nan}
        for name, idx in (("sel", sel), ("conv", conv)):
            for f in FIELDS:
                if idx is None:
                    r[f"{name}_{f}"] = np.nan
                elif f == "shape":
                    r[f"{name}_{f}"] = float(z["M_shape"][k][idx])
                else:
                    r[f"{name}_{f}"] = abs(float(z[f"M_{f}"][k][idx]) - float(truth[f][k]))
        for f in FIELDS:
            r[f"fam_{f}"] = float(fam[f]) if f == "shape" else abs(float(fam[f]) - float(truth[f][k]))
        rows.append(r)
    skipped = sum(r is None for r in rows)
    R = [r for r in rows if r is not None]
    both = [r for r in R if r["conv"] is not None and np.isfinite(r["sel_gap"]) and np.isfinite(r["conv_gap"])]
    diff = np.array([r["sel_gap"] - r["conv_gap"] for r in both])
    md, ci = _boot(diff, rng)
    pct = np.array([r["pct_true"] for r in R])
    low_q = float(np.nanmean(pct < 0.25))
    useful = bool(np.median([r["sel_gap"] for r in both]) < np.median([r["conv_gap"] for r in both]) and ci[1] < 0)
    cand = useful and low_q >= 0.5
    res = {"kept": int(len(keep)), "skipped_no_harmonics": int(skipped), "paired": len(both), "useful": useful,
           "candidate": cand, "gap_diff_median": md, "gap_diff_ci": list(map(float, ci)), "truth_lowest_quarter": low_q}
    lines = [f"D-210: the no-ripple prior on D-209's family. {len(keep)} clips (D-209's exact ones); {skipped} skipped "
             f"(fewer than {MIN_HARM} harmonics in {BAND[0]:.0f}-{BAND[1]:.0f} Hz); {len(both)} paired with the convention "
             f"(nominal pressure {NOMINAL_P:.0f} dyn/cm^2, peak area nearest the nominal glottis's).", "",
             "Median |error| against the truth   ripple prior   convention   family median"]
    res["errors"] = {}
    for f in FIELDS:
        a_, b_, c_ = (np.nanmedian([r[f"{n}_{f}"] for r in both]) for n in ("sel", "conv", "fam"))
        res["errors"][f] = [float(a_), float(b_), float(c_)]
        lab = "shape RMS vs the truth's cycle" if f == "shape" else f"{f} |error|"
        lines.append(f"  {lab:32s} {a_:8.3f}       {b_:8.3f}     {c_:8.3f}")
    lines += ["", f"gap/peak, prior minus convention (paired median): {md:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]",
              f"the truth's score in the lowest quarter of its family: {100 * low_q:.1f} % of clips "
              f"(median percentile {np.nanmedian(pct):.2f})"]
    lv = np.array([m.LEVELS[r["sel"][0]] for r in R])
    pr = np.array([m.PRESSURES[r["sel"][1]] for r in R])
    lines.append(f"selected members: level x{np.percentile(lv, 5):.2f}-x{np.percentile(lv, 95):.2f} (median x{np.median(lv):.2f}); "
                 f"pressure {np.percentile(pr, 5):.0f}-{np.percentile(pr, 95):.0f} dyn/cm^2 (median {np.median(pr):.0f})")
    res["selected_level_median"], res["selected_pressure_median"] = float(np.median(lv)), float(np.median(pr))
    lines += ["", "By group (median |gap/peak error|: prior / convention; truth in lowest quarter)"]
    res["by"] = {}
    for gname, f_ in {**{f"family {f}": (lambda r, f=f: z["family"][r["k"]] == f) for f in m.FAMILIES},
                      "f0 < 180": lambda r: z["f0"][r["k"]] < 180,
                      "f0 180-350": lambda r: 180 <= z["f0"][r["k"]] < 350,
                      "f0 >= 350": lambda r: z["f0"][r["k"]] >= 350}.items():
        g = [r for r in both if f_(r)]
        gq = [r for r in R if f_(r)]
        if not g:
            continue
        v = [float(np.median([r["sel_gap"] for r in g])), float(np.median([r["conv_gap"] for r in g])),
             float(np.nanmean([r["pct_true"] < 0.25 for r in gq]))]
        res["by"][gname] = v + [len(g)]
        lines.append(f"  {gname:14s} n {len(g):3d}: {v[0]:.3f} / {v[1]:.3f}; {100 * v[2]:.0f} %")
    lines += ["", "Decision rule: " + ("useful" if useful else "not useful") + " (prior beats the convention on gap/peak)"
              + ("; a candidate for A2's convention (truth in the lowest quarter on >= half the clips)" if cand
                 else ("; not a candidate (truth in the lowest quarter on < half the clips)" if useful else ""))
              + (" -> A2 takes a stated convention; the criterion is dropped" if not cand else "")]
    (rep / "d210.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (rep / "d210.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("scores", "report", "all"))
    ap.add_argument("--d209", type=Path, default=Path("cache/d209"))
    ap.add_argument("--out", type=Path, default=Path("cache/d210"))
    ap.add_argument("--report", type=Path, default=Path("reports/analysis/d210"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd in ("scores", "all"):
        cmd_scores(a.d209, a.out)
    if a.cmd in ("report", "all"):
        cmd_report(a.d209, a.out, a.report)


if __name__ == "__main__":
    main()
