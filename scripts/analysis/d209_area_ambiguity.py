"""D-209: the family of glottal area pulses that re-render a coupled-tube clip exactly, given the true tract.

Each clip is rendered through the coupled loop (`interactive.render`) from a known area; the loop is then inverted
(lip flow -> glottal flow by deconvolution, load pressure z * U, area per sample from the loop's cubic) at every
(level, lung pressure) on a grid. CPU only.

    python scripts/analysis/d209_area_ambiguity.py all [--out cache/d209] [--report reports/analysis/d209] [--n N]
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

SEED = int(os.environ.get("D209_SEED", 5209))  # registered: 5209 (smoke tests set another)
N_CLIPS = 400
FS = 16000.0
DUR = 0.4
WIN = (0.15, 0.35)  # validity window
MEAS = (0.25, 0.35)  # measures
FAMILIES = ("rosenberg", "lf", "chimera")
LEVELS = np.exp(np.linspace(np.log(0.4), np.log(2.5), 25))
PRESSURES = np.linspace(3500.0, 12000.0, 9)
PEAK_RANGE = (0.05, 0.22)  # cm^2 at 17.5 cm (`sample_glottis`)
BINS = 200
EXACT_TOL = 1e-6
DECIDE = ("oq", "gap", "close")
MEASURES = ("oq", "sq", "gap", "close")
RATIO_MAX = 0.5
RHO, MU, KT = 1.14e-3, 1.86e-4, 1.0
WORKERS = int(os.environ.get("D209_WORKERS", "12"))


def _check_constants():
    from voice_analyser_synth.synth import coupling
    from voice_analyser_synth.synth import interactive as isrc
    from voice_analyser_synth.synth import tube
    assert (tube.RHO, tube.MU, isrc.KT) == (RHO, MU, KT), "the loop's constants changed"
    assert coupling.REF_L_CM == 17.5


# ---------------------------------------------------------------- clips

def _draw(i: int) -> dict:
    from voice_analyser_synth.synth import tube
    from d202_resynth_source import BREATH, TENSION
    rng = np.random.default_rng([SEED, i])
    while True:
        q1, q2 = rng.uniform(*tube.Q1_RANGE), rng.uniform(*tube.Q2_RANGE)
        if tube.vowel_areas(q1, q2).min() >= 0.1:
            break
    d = {"i": i, "family": FAMILIES[i % 3], "q1": float(q1), "q2": float(q2), "L": float(rng.uniform(10.0, 20.0)),
         "f0": float(np.exp(rng.uniform(np.log(80.0), np.log(600.0)))), "rd": float(rng.uniform(0.3, 2.7)),
         "sq": float(rng.uniform(0.9, 2.0)), "closure": float(np.exp(rng.uniform(0.0, np.log(3.0)))),
         "ret": bool(rng.random() < 0.5), "tension": float(rng.choice(TENSION)), "breath": float(rng.choice(BREATH)),
         "chim_seed": int(rng.integers(2**31 - 1))}
    d["glottis_rng"] = [SEED, i, 1]
    return d


def make_clip(d: dict):
    """The truth area, the audio (radiated pressure), the responses and the glottis."""
    from voice_analyser_synth.synth import coupling, tube
    from voice_analyser_synth.synth import interactive as isrc
    from voice_analyser_synth.synth.voice import CTRL
    import d207_source_labels as d7
    L = d["L"]
    shape = tube.build_shape(d["q1"], d["q2"], L, area_scale=(L / tube.STORY_LENGTH_CM) ** 2)
    g = coupling.sample_glottis(np.random.default_rng(d["glottis_rng"]), L)
    resp = isrc.tract_responses(shape, FS, sub_scale=g.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
    n = int(DUR * FS)
    c = n // CTRL + 1
    traj = d7._traj(d["f0"], c, d["rd"])
    rng = np.random.default_rng([SEED, d["i"], 2])
    if d["family"] == "rosenberg":
        area = isrc.glottal_area_track(traj, g, d["sq"], rng, closure=d["closure"], ret=d["ret"])["area"]
    elif d["family"] == "lf":
        area = isrc.glottal_area_track(traj, g, None, rng)["area"]
    else:
        from voice_analyser_synth.synth import chimera_source
        from voice_analyser_synth.synth.chimera_source import CM_H2O, ChimeraSource
        from voice_analyser_synth.synth.kl_set import chimera_body_scale
        src = ChimeraSource.from_voice(g.pressure / CM_H2O, breathiness=d["breath"], tension=d["tension"],
                                       body_scale=chimera_body_scale(L)).steady()
        area = chimera_source.area_track(np.full(n, d["f0"]), g.pressure, src, FS, seed=d["chim_seed"])["area"]
    area = np.asarray(area, float)[:n]
    r = isrc.render(area, [resp], np.zeros(c, np.int64), np.zeros(c), g, CTRL, FS, True)
    return area, r["pressure"][:n], resp, g, shape


# ---------------------------------------------------------------- inversion

def glottal_flow(pressure: np.ndarray, resp) -> np.ndarray:
    ul = np.cumsum(pressure)
    n = len(ul)
    nf = 1 << int(np.ceil(np.log2(n + len(resp.h))))
    return np.fft.irfft(np.fft.rfft(ul, nf) / np.fft.rfft(resp.h, nf), nf)[:n]


def invert(ug: np.ndarray, resp, g, p_lung: float, sl: slice) -> np.ndarray:
    """Area per sample over sl (NaN where no non-negative area solves the loop, or the transglottal pressure <= 0)."""
    load = np.convolve(ug, resp.z)[: len(ug)]
    du = np.diff(ug, prepend=0.0) * FS
    u, pt, du = ug[sl], p_lung - load[sl], du[sl]
    d, l = g.depth_cm, g.length_cm
    out = np.full(len(u), np.nan)
    tiny = np.abs(u) < 1e-6
    out[tiny & (pt > 0)] = 0.0
    m = ~tiny & (pt > 0)
    if m.any():
        # monic cubic: a^3 + b a^2 + c a + e = 0
        b = -RHO * d * du[m] / pt[m]
        cc = -KT * RHO * u[m] * np.abs(u[m]) / 2 / pt[m]
        e = -12 * MU * d * l * l * u[m] / pt[m]
        comp = np.zeros((m.sum(), 3, 3))
        comp[:, 0, :] = np.stack([-b, -cc, -e], 1)
        comp[:, 1, 0] = 1.0
        comp[:, 2, 1] = 1.0
        r = np.linalg.eigvals(comp)
        real = np.abs(r.imag) <= 1e-9 * np.maximum(np.abs(r), 1e-30)
        rr = np.where(real & (r.real >= 0), r.real, -np.inf).max(1)
        out[m] = np.where(np.isfinite(rr), rr, np.nan)
    return out


def cycle(a: np.ndarray, f0: float, t0: float) -> np.ndarray:
    """Period-synchronous average over the measures window, rotated so the minimum comes first, normalised to its peak."""
    n0, n1 = int(MEAS[0] * FS), int(MEAS[1] * FS)
    x = a[n0 - int(t0 * FS): n1 - int(t0 * FS)]
    ph = (f0 * (np.arange(n0, n1) / FS)) % 1.0
    k = np.minimum((ph * BINS).astype(int), BINS - 1)
    cy = np.bincount(k, x, BINS) / np.maximum(np.bincount(k, None, BINS), 1)
    return cy


def measures(cy: np.ndarray, rot: int) -> dict:
    y = np.roll(cy, -rot)
    mx = y.max()
    if not mx > 0:
        return {m: np.nan for m in MEASURES}
    y = y / mx
    lo = y.min()
    above = y > lo + 0.1 * (1.0 - lo)
    idx = np.flatnonzero(above)
    ip = int(np.argmax(y))
    t_open, t_close = idx[0], idx[-1] + 1
    return {"oq": float(above.mean()), "sq": float((ip - t_open) / max(t_close - ip, 1)), "gap": float(lo),
            "close": float(-np.min(np.diff(np.r_[y, y[0]])) * BINS)}


def _clip(i: int) -> dict:
    d = _draw(i)
    area, y, resp, g, shape = make_clip(d)
    ug = glottal_flow(y, resp)
    sl = slice(int(WIN[0] * FS), int(WIN[1] * FS))
    a_true = area[sl]
    a0 = invert(ug, resp, g, g.pressure, sl)
    exact = float(np.sqrt(np.nanmean((a0 - a_true) ** 2)) / np.sqrt(np.mean(a_true ** 2))) if np.all(np.isfinite(a0)) else np.inf
    cy_t = cycle(a_true, d["f0"], WIN[0])
    rot = int(np.argmin(cy_t))
    mt = measures(cy_t, rot)
    norm_t = np.roll(cy_t, -rot) / cy_t.max()
    s = (d["L"] / 17.5) ** 2
    pr = (PEAK_RANGE[0] * s, PEAK_RANGE[1] * s)
    M = {m: np.full((len(LEVELS), len(PRESSURES)), np.nan) for m in MEASURES + ("shape",)}
    status = np.zeros((len(LEVELS), len(PRESSURES)), np.int8)  # 0 valid, 1 inversion failed, 2 peak out of range
    for li, lv in enumerate(LEVELS):
        u = ug * lv
        for pi, p in enumerate(PRESSURES):
            a = invert(u, resp, g, p, sl)
            if not np.all(np.isfinite(a)):
                status[li, pi] = 1
                continue
            if not (pr[0] <= a.max() <= pr[1]):
                status[li, pi] = 2
            cy = cycle(a, d["f0"], WIN[0])
            mm = measures(cy, rot)
            for m in MEASURES:
                M[m][li, pi] = mm[m]
            M["shape"][li, pi] = float(np.sqrt(np.mean((np.roll(cy, -rot) / cy.max() - norm_t) ** 2)))
    return {"i": i, "family": d["family"], "f0": d["f0"], "L": d["L"], "exact": exact, "truth": mt,
            "true_peak": float(a_true.max()), "peak_range": pr, "true_pressure": g.pressure, "status": status,
            **{f"M_{m}": v for m, v in M.items()}}


def cmd_clips(out: Path, n: int):
    p = out / "clips.npz"
    if p.exists():
        return
    _check_constants()
    rows = []
    with ProcessPoolExecutor(WORKERS) as ex:
        for k, r in enumerate(ex.map(_clip, range(n), chunksize=2), 1):
            rows.append(r)
            if k % 50 == 0:
                print(f"clips {k}/{n}", flush=True)
    rows.sort(key=lambda r: r["i"])
    z = {"i": np.array([r["i"] for r in rows]), "family": np.array([r["family"] for r in rows]),
         "f0": np.array([r["f0"] for r in rows]), "L": np.array([r["L"] for r in rows]),
         "exact": np.array([r["exact"] for r in rows]), "true_peak": np.array([r["true_peak"] for r in rows]),
         "peak_lo": np.array([r["peak_range"][0] for r in rows]), "peak_hi": np.array([r["peak_range"][1] for r in rows]),
         "true_pressure": np.array([r["true_pressure"] for r in rows]), "status": np.stack([r["status"] for r in rows])}
    for m in MEASURES:
        z[f"truth_{m}"] = np.array([r["truth"][m] for r in rows])
    for m in MEASURES + ("shape",):
        z[f"M_{m}"] = np.stack([r[f"M_{m}"] for r in rows])
    np.savez(p, **z)


# ---------------------------------------------------------------- report

def _amb(z, m, sel_members):
    """Per clip: 5th-95th percentile range of measure m over the selected valid members (NaN if fewer than 2)."""
    out = np.full(len(z["i"]), np.nan)
    for k in range(len(out)):
        v = z[f"M_{m}"][k][sel_members[k]]
        v = v[np.isfinite(v)]
        if len(v) >= 2:
            out[k] = np.percentile(v, 95) - np.percentile(v, 5)
    return out


def cmd_report(out: Path, rep: Path):
    rep.mkdir(parents=True, exist_ok=True)
    z = dict(np.load(out / "clips.npz"))
    n = len(z["i"])
    ok = z["exact"] < EXACT_TOL
    valid = (z["status"] == 0)
    lv = np.abs(20 * np.log10(LEVELS)) <= 3.0
    near = valid & lv[None, :, None]
    res: dict = {"n": n, "exact_fail": int((~ok).sum()), "exact_max": float(np.max(z["exact"][ok])) if ok.any() else None}
    keep = ok
    lines = [f"D-209: the area pulse's ambiguity given the audio and the true tract. Seed {SEED}, {n} clips; "
             f"{int((~ok).sum())} failed the exactness check (relative error >= {EXACT_TOL:g}; max among the rest "
             f"{res['exact_max']:.1e}). Grid: level x{LEVELS[0]:.1f}-x{LEVELS[-1]:.1f} ({len(LEVELS)}), lung pressure "
             f"{PRESSURES[0]:.0f}-{PRESSURES[-1]:.0f} dyn/cm^2 ({len(PRESSURES)}).", ""]
    nv = valid.reshape(n, -1).sum(1)
    fail = (z["status"] == 1).reshape(n, -1).mean(1)
    outr = (z["status"] == 2).reshape(n, -1).mean(1)
    truth_out = (z["true_peak"] < z["peak_lo"]) | (z["true_peak"] > z["peak_hi"])
    lines += [f"Valid members per clip: median {np.median(nv[keep]):.0f} of {len(LEVELS) * len(PRESSURES)} "
              f"(5th-95th pct {np.percentile(nv[keep], 5):.0f}-{np.percentile(nv[keep], 95):.0f}); "
              f"inversion failed on {100 * fail[keep].mean():.1f} % of members, peak out of range on {100 * outr[keep].mean():.1f} %; "
              f"{int(truth_out[keep].sum())} truths outside the peak range themselves.", ""]
    res.update(valid_median=float(np.median(nv[keep])), member_fail=float(fail[keep].mean()),
               member_peak_out=float(outr[keep].mean()), truth_out=int(truth_out[keep].sum()))
    amb = {m: _amb(z, m, valid) for m in MEASURES + ("shape",)}
    amb3 = {m: _amb(z, m, near) for m in MEASURES + ("shape",)}
    spread = {m: float(np.nanstd(z[f"truth_{m}"][keep])) for m in MEASURES}
    lines.append("Measure      label SD   median ambiguity (ratio)   within +-3 dB of the true level (ratio)")
    res["measures"] = {}
    for m in MEASURES + ("shape",):
        a, a3 = np.nanmedian(amb[m][keep]), np.nanmedian(amb3[m][keep])
        sd = spread.get(m)
        res["measures"][m] = {"sd": sd, "amb": float(a), "amb3": float(a3), "ratio": float(a / sd) if sd else None,
                              "ratio3": float(a3 / sd) if sd else None}
        if sd:
            lines.append(f"  {m:9s}  {sd:8.3f}   {a:8.3f} ({a / sd:.2f})                {a3:8.3f} ({a3 / sd:.2f})")
        else:
            lines.append(f"  {m:9s}  {'-':>8s}   {a:8.3f} (shape RMS, no SD)       {a3:8.3f}")
    lines.append("")
    # breakdowns
    groups = {**{f"family {f}": z["family"] == f for f in FAMILIES},
              "f0 < 180": z["f0"] < 180, "f0 180-350": (z["f0"] >= 180) & (z["f0"] < 350), "f0 >= 350": z["f0"] >= 350}
    t = np.percentile(z["L"], [100 / 3, 200 / 3])
    groups.update({"length short": z["L"] < t[0], "length mid": (z["L"] >= t[0]) & (z["L"] < t[1]), "length long": z["L"] >= t[1]})
    res["by"] = {}
    lines.append("Median ambiguity / label SD by group (" + ", ".join(DECIDE) + "; shape RMS)")
    for gname, gm in groups.items():
        sel = gm & keep
        r = {m: float(np.nanmedian(amb[m][sel]) / spread[m]) for m in DECIDE}
        r["shape"] = float(np.nanmedian(amb["shape"][sel]))
        r["n"] = int(sel.sum())
        res["by"][gname] = r
        lines.append(f"  {gname:14s} n {r['n']:3d}: " + "  ".join(f"{m} {r[m]:.2f}" for m in DECIDE) + f"  shape {r['shape']:.3f}")
    ratios = {m: res["measures"][m]["ratio"] for m in DECIDE}
    passed = all(r < RATIO_MAX for r in ratios.values())
    res["decision"] = {"ratios": ratios, "identifiable": passed}
    lines += ["", "Decision rule: median ambiguity / label SD under " + f"{RATIO_MAX} for " + ", ".join(DECIDE) + ": "
              + ", ".join(f"{m} {r:.2f}" for m, r in ratios.items())
              + (" -> identifiable enough: A2 probes with the true area pulses as labels" if passed
                 else " -> not identifiable enough: the labels need a convention; A2/A3 judged on re-rendered audio")]
    (rep / "d209.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (rep / "d209.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("clips", "report", "all"))
    ap.add_argument("--out", type=Path, default=Path("cache/d209"))
    ap.add_argument("--report", type=Path, default=Path("reports/analysis/d209"))
    ap.add_argument("--n", type=int, default=N_CLIPS)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd in ("clips", "all"):
        cmd_clips(a.out, a.n)
    if a.cmd in ("report", "all"):
        cmd_report(a.out, a.report)


if __name__ == "__main__":
    main()
