r"""D-205: which inverse filter should resynthesis use at each f0: IAIF, QCP-FB or the tracks? See decisions.md D-205.

    python d205_inverse_filters.py clips OUT    (CPU: 1,800 cascade vowels, clean and with variation, with their truths)
    python d205_inverse_filters.py track OUT    (GPU in short bursts: the stores' tracker on every clip)
    python d205_inverse_filters.py invert OUT   (CPU: every arm's recovered source and its measures -> OUT/rows.csv)
    python d205_inverse_filters.py real OUT     (CPU, reported: tract_left and ripple by method on D-202's recordings)
    python d205_inverse_filters.py report OUT   (the rule per f0 -> OUT/d205.txt, d205.json)

Arms: IAIF (the stores'); QCP-FB (D-046 arm B's weight, SEDREAMS closures, IAIF's order, DC normalisation and
overlap-add); the tracks method on the stores' tracker's smoothed formants. Reported: QCP-FB with ideal closures, QCP-FB
at the published weight 0.7, the tracks method with the true poles.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SEED = int(os.environ.get("D205_SEED", 5205))  # registered: 5205 (smoke tests set another through the environment)
F0S = (110, 140, 180, 220, 250, 280, 320, 360, 420, 500)
N_VOWELS = int(os.environ.get("D205_N_VOWELS", 30))
RDS = (0.6, 1.1, 1.8)
CONDS = ("clean", "variation")
L_RANGE = (13.0, 18.0)
DUR = 0.6
FS, HOP = 16000, 160
TRACKER = "runs/teacher_v2_d16k/ckpt_last.pt"  # the stores' tracker (index "teacher", sha256 bd90516ef923d592)
ARMS = ("iaif", "qcp", "tracks")
REPORTED = ("qcp_ideal", "qcp_07", "tracks_true")
CURRENT_SWITCH = 250.0  # D-016: IAIF up to 250 Hz, the tracks above
GOOD_MEDIAN, GOOD_P90 = 2.0, 5.0
N_BOOT = 2000
QC_F_MAX = 4000.0


# ---------------------------------------------------------------- clips

def _cid(fi, vi, ri, ci):
    return ((fi * 100 + vi) * 10 + ri) * 10 + ci


def _clip(args):
    fi, vi, ri, ci, out = args
    dst = out / "clips" / f"{_cid(fi, vi, ri, ci)}.npz"
    if dst.exists():
        return
    import d059_realness as d9
    from voice_analyser_synth.synth.tract import bandwidth_prior, sample_formants, tube_resonances
    from voice_analyser_synth.synth.voice import CTRL, Trajectories, synthesize
    cfg2 = d9.synth_config()
    f0, rd = float(F0S[fi]), float(RDS[ri])
    gv = np.random.default_rng([SEED, fi, vi])  # the vowel: shared by every Rd and condition at this f0
    L = float(gv.uniform(*L_RANGE))
    F = sample_formants(gv, L, cfg2.p_uniform_formants, cfg2.p_cluster)
    f = np.r_[np.sort(F[:3]), tube_resonances(L)[3:]]  # F1-F3 from the sampler, the poles above from the tube length
    f[f > 7600] = np.nan
    b = bandwidth_prior(f, f0)
    c = int(DUR * FS / CTRL) + 1
    gs = np.random.default_rng([SEED, fi, vi, ri, ci, 1])
    var = CONDS[ci] == "variation"
    jit = float(gs.uniform(*cfg2.jitter)) if var else 0.0
    shim = float(gs.uniform(*cfg2.shimmer_db)) if var else 0.0
    hnr = float(gs.uniform(*cfg2.hnr_db)) if var else None
    kw = dict(jitter=jit, shimmer_db=shim, hnr_db=hnr, asp_tilt_db_oct=cfg2.asp_tilt_db_oct)

    def traj(poles):
        pf = np.tile(f, (c, 1)) if poles else np.zeros((c, 0))
        pb = np.tile(b, (c, 1)) if poles else np.zeros((c, 0))
        return Trajectories(np.full(c, f0), np.full(c, rd), np.ones(c), np.zeros(c), np.zeros(c), pf, pb,
                            np.zeros((c, 0)), np.zeros((c, 0)))

    comps = synthesize(traj(True), np.random.default_rng([SEED, fi, vi, ri, ci, 2]), **kw)
    src = synthesize(traj(False), np.random.default_rng([SEED, fi, vi, ri, ci, 2]), **kw)["voiced"]
    cyc = np.asarray(comps["cycles"], float)
    k = np.floor(cyc).astype(int)
    gci = np.array([np.flatnonzero(k == j)[np.argmin(src[k == j])] for j in np.unique(k) if np.sum(k == j) > 4])
    np.savez(dst, audio=comps["total"].astype(np.float64), f=f, b=b, f0=f0, rd=rd, L=L, gci=gci, jitter=jit,
             shimmer=shim, hnr=np.nan if hnr is None else hnr)


def cmd_clips(out: Path):
    (out / "clips").mkdir(parents=True, exist_ok=True)
    jobs = [(fi, vi, ri, ci, out) for fi in range(len(F0S)) for vi in range(N_VOWELS) for ri in range(len(RDS))
            for ci in range(len(CONDS))]
    with ProcessPoolExecutor(int(os.environ.get("D205_WORKERS", "12"))) as ex:
        list(ex.map(_clip, jobs, chunksize=8))
    print(f"clips: {len(jobs)}", flush=True)


# ---------------------------------------------------------------- the stores' tracker

def cmd_track(out: Path):
    import torch
    from vocal_analysis.device import setup_device
    from vocal_analysis.models.infer import analyse, load_teacher
    from vocal_analysis.resynth.corpus import ANALYSIS_KEYS
    ad = out / "analysis"
    ad.mkdir(parents=True, exist_ok=True)
    todo = [p for p in sorted((out / "clips").glob("*.npz")) if not (ad / p.name).exists()]
    if not todo:
        return
    dev = setup_device()
    model, _ = load_teacher(TRACKER, dev)
    for k, p in enumerate(todo, 1):
        x = np.load(p)["audio"]
        n = len(x) // HOP + 1
        xp = np.pad(x, (0, FS - len(x) % FS if len(x) % FS else 0)).astype(np.float32)  # whole seconds (MIOpen)
        res = analyse(model, xp, dev)
        np.savez(ad / p.name, **{key: np.asarray(res[key])[:n] for key in ANALYSIS_KEYS})
        if k % 200 == 0:
            print(f"track {k}/{len(todo)}", flush=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- QCP-FB as an inverse filter

def qcp_inverse(x, f0_mean, fs=FS, order=None, dq=0.3, frame_s=0.030, preemph=0.97, gci=None):
    """The flow derivative by QCP-FB: per 10 ms frame, the weighted forward-backward predictor (D-046's `fb_wlp`) of
    the pre-emphasised speech over a 30 ms frame, weights from the closures (SEDREAMS from f0_mean, or given); then
    IAIF's DC normalisation and overlap-add on the 40 Hz high-passed speech. Returns (source, polys)."""
    from scipy.signal import butter, sosfiltfilt
    from voice_analyser_bench.eval.qcp import fb_wlp, qcp_weights, sedreams
    from voice_analyser_synth.resynth import inverse
    order = order or int(fs / 1000) + 2  # IAIF's
    x = sosfiltfilt(butter(2, 40.0, "highpass", fs=fs, output="sos"), np.asarray(x, float))
    if gci is None:
        gci = sedreams(x, fs, f0_mean)
    w = qcp_weights(len(x), np.asarray(gci, int), fs, dq=dq)
    xp = np.r_[x[0], x[1:] - preemph * x[:-1]]
    n_frames = len(x) // HOP + 1
    half = int(round(frame_s * fs / 2))
    pad = np.pad(xp, (half, half + HOP))
    wp = np.pad(w, (half, half + HOP), constant_values=float(w.min()) if len(w) else 1e-5)
    polys = np.zeros((n_frames, order + 1))
    polys[:, 0] = 1.0
    energy = np.zeros(n_frames)
    for i in range(n_frames):
        c = i * HOP + half
        seg, ws = pad[c - half:c + half], wp[c - half:c + half]
        energy[i] = float(seg @ seg)
        if energy[i] > 0:
            a = fb_wlp(seg, ws, order)
            if a is not None and np.all(np.isfinite(a)):
                polys[i, 1:] = a
    active = energy > 1e-3 * energy.max() if energy.max() > 0 else np.zeros(n_frames, bool)
    polys = inverse._dc_normalise(polys, active)
    return inverse.ola_fir(x, polys), polys


# ---------------------------------------------------------------- measures

def _steady(n):
    return np.r_[np.zeros(5, bool), np.ones(n - 10, bool), np.zeros(5, bool)]


def measures(s, f0, f, true_h, n):
    """|dH1-H2|, level error (RMS over H2-H8 below 4 kHz of levels re H1 minus the true ones), beta and ripple."""
    from voice_analyser_synth.backend.harmonics import harmonic_amplitudes
    from voice_analyser_synth.resynth.render import source_qc
    t = np.arange(n) * HOP / FS
    h = harmonic_amplitudes(s, FS, t[10:-10], np.full(n - 20, f0), 8)
    h = np.nanmedian(h, axis=0)
    rel, trel = h - h[0], true_h - true_h[0]
    k = np.arange(2, 9)
    use = (k * f0 < QC_F_MAX) & np.isfinite(rel[1:])
    lvl = float(np.sqrt(np.mean((rel[1:][use] - trel[1:][use]) ** 2))) if use.any() else np.nan
    q = source_qc(s, np.full(n, f0), _steady(n), np.tile(f[:4], (n, 1)))
    return {"dh12": float((h[0] - h[1]) - (true_h[0] - true_h[1])), "level_err": lvl,
            "beta": float(np.nanmedian(q["tract_left"])), "ripple": float(np.nanmedian(q["ripple_db"]))}


def _invert(p: Path):
    from voice_analyser_synth.resynth import inverse
    from voice_analyser_synth.resynth.render import ResynthConfig, smooth_tracks
    from voice_analyser_synth.synth.glottal import source_h_db
    z = dict(np.load(p))
    an = dict(np.load(p.parent.parent / "analysis" / p.name))
    x, f0, f, b = z["audio"], float(z["f0"]), z["f"], z["b"]
    n = len(x) // HOP + 1
    true_h = source_h_db(np.array([float(z["rd"])]), 8)[0]
    cfg = ResynthConfig()
    voiced = an["voiced_p"] > cfg.voiced_threshold
    son = (an["sonorant_p"] > cfg.sonorant_threshold) | voiced
    tr = smooth_tracks(an["formants"], son, cfg.smooth_median_frames, cfg.smooth_sigma_frames)
    srcs = {
        "iaif": inverse.iaif(x)[0],
        "qcp": qcp_inverse(x, f0)[0],
        "tracks": inverse.track_inverse(x, tr, an["bandwidths"]),
        "qcp_ideal": qcp_inverse(x, f0, gci=z["gci"])[0],
        "qcp_07": qcp_inverse(x, f0, dq=0.7)[0],
        "tracks_true": inverse.track_inverse(x, np.tile(f, (n, 1)), np.tile(b, (n, 1)), upper=False),
    }
    cid = int(p.stem)
    ci = cid % 10
    ri = (cid // 10) % 10
    vi = (cid // 100) % 100
    fi = cid // 10000
    trk_err = float(np.nanmedian(np.abs(1200 * np.log2(tr[10:-10, :3] / f[None, :3])))) if np.isfinite(tr).any() else np.nan
    rows = []
    for arm, s in srcs.items():
        m = measures(s, f0, f, true_h, n)
        rows.append({"cid": cid, "f0": f0, "fi": fi, "vowel": vi, "rd": float(z["rd"]), "cond": CONDS[ci], "arm": arm,
                     "L": float(z["L"]), "F1": float(f[0]), "F2": float(f[1]), "F3": float(f[2]),
                     "f1_near_h2": bool(abs(f[0] - 2 * f0) < 0.5 * f0), "track_err_cents": trk_err, **m})
    return rows


def cmd_invert(out: Path):
    clips = sorted((out / "clips").glob("*.npz"))
    rows = []
    with ProcessPoolExecutor(int(os.environ.get("D205_WORKERS", "12"))) as ex:
        for k, r in enumerate(ex.map(_invert, clips, chunksize=4), 1):
            rows += r
            if k % 300 == 0:
                print(f"invert {k}/{len(clips)}", flush=True)
    with open(out / "rows.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- real voices (reported)

def _real_one(args):
    material, fi = args
    import d202_resynth_source as d2
    from voice_analyser_synth.resynth import inverse
    from voice_analyser_synth.resynth.audio import _analysis_name, load_audio
    from voice_analyser_synth.resynth.render import smooth_tracks, source_qc
    ix, cfg, root, adir = d2._store(material)
    path = ix["files"][fi]
    x = load_audio(root / path)
    with np.load(adir / _analysis_name(path)) as zz:
        an = {k: zz[k] for k in zz.files}
    n = min(len(x) // HOP + 1, len(an["f0"]))
    an = {k: np.asarray(v)[:n] for k, v in an.items()}
    f0 = an["f0"].astype(float)
    voiced = an["voiced_p"] > cfg.voiced_threshold
    son = (an["sonorant_p"] > cfg.sonorant_threshold) | voiced
    tr = smooth_tracks(an["formants"], son, cfg.smooth_median_frames, cfg.smooth_sigma_frames)
    v = voiced & son & np.isfinite(f0) & (f0 > 0)
    if v.sum() < 10:
        return []
    srcs = {"iaif": inverse.iaif(x)[0][: len(x)], "qcp": qcp_inverse(x, float(np.median(f0[v])))[0][: len(x)],
            "tracks": inverse.track_inverse(x, tr, an["bandwidths"])[: len(x)]}
    rows = []
    for arm, s in srcs.items():
        q = source_qc(s, f0, v, tr)
        for lo, hi in ((0, 250), (250, 350), (350, 2000)):
            m = v & (f0 >= lo) & (f0 < hi) & np.isfinite(q["tract_left"])
            if m.sum() >= 5:
                rows.append({"material": material, "file_index": fi, "arm": arm, "band": f"{lo}-{hi}",
                             "n": int(m.sum()), "abs_beta": float(np.median(np.abs(q["tract_left"][m]))),
                             "ripple": float(np.nanmedian(q["ripple_db"][m]))})
    return rows


def cmd_real(out: Path):
    import d202_resynth_source as d2
    jobs = [(m, i) for m in d2.MATERIALS for i in d2.picks(m)]
    rows = []
    with ProcessPoolExecutor(int(os.environ.get("D205_WORKERS", "12"))) as ex:
        for r in ex.map(_real_one, jobs, chunksize=2):
            rows += r
    with open(out / "real.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["material", "file_index", "arm", "band", "n", "abs_beta", "ripple"])
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- the rule

def _load(out):
    rows = list(csv.DictReader(open(out / "rows.csv", encoding="utf-8")))
    for r in rows:
        for k in ("f0", "rd", "L", "F1", "F2", "F3", "dh12", "level_err", "beta", "ripple", "track_err_cents"):
            r[k] = float(r[k])
        r["vowel"] = int(r["vowel"])
    return rows


def _arm_stats(rs):
    a = np.abs([r["dh12"] for r in rs])
    le = np.array([r["level_err"] for r in rs])
    return {"n": len(rs), "med_abs_dh12": float(np.nanmedian(a)), "p90_abs_dh12": float(np.nanpercentile(a, 90)),
            "med_level_err": float(np.nanmedian(le)), "med_beta": float(np.nanmedian([r["beta"] for r in rs])),
            "med_ripple": float(np.nanmedian([r["ripple"] for r in rs]))}


def _boot_diff(rows_a, rows_b, rng):
    """Median level error of a minus b, bootstrap over vowels (95 %)."""
    va = {}
    for r in rows_a:
        va.setdefault(r["vowel"], [[], []])[0].append(r["level_err"])
    for r in rows_b:
        va.setdefault(r["vowel"], [[], []])[1].append(r["level_err"])
    vs = sorted(va)
    est = float(np.nanmedian([x for v in vs for x in va[v][0]]) - np.nanmedian([x for v in vs for x in va[v][1]]))
    bs = []
    for _ in range(N_BOOT):
        pick = rng.choice(vs, len(vs))
        a = [x for v in pick for x in va[v][0]]
        b = [x for v in pick for x in va[v][1]]
        bs.append(np.nanmedian(a) - np.nanmedian(b))
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def cmd_report(out: Path):
    rows = _load(out)
    rng = np.random.default_rng([SEED, 99])
    lines = [f"D-205: inverse filters on {len({r['cid'] for r in rows})} synthetic cascade vowels (seed {SEED}).",
             f"Good enough: median |dH1-H2| <= {GOOD_MEDIAN} dB and 90th percentile <= {GOOD_P90} dB (the 'variation' "
             "condition); then the smallest median level error, ties (95 % interval of the difference including 0) to "
             f"the current method (IAIF up to {CURRENT_SWITCH:.0f} Hz, the tracks above).", ""]
    res = {"per_f0": {}, "choice": {}}
    for cond in ("variation", "clean"):
        lines.append(f"Condition: {cond}")
        lines.append(f"{'f0':>5} | " + " | ".join(f"{a:^30}" for a in ARMS + REPORTED))
        lines.append(f"{'':>5} | " + " | ".join(f"{'med|dH12| p90  lvl  beta':^30}" for _ in ARMS + REPORTED))
        for f0 in F0S:
            cells, st = [], {}
            for a in ARMS + REPORTED:
                rs = [r for r in rows if r["f0"] == f0 and r["cond"] == cond and r["arm"] == a]
                st[a] = _arm_stats(rs)
                s = st[a]
                good = "*" if a in ARMS and s["med_abs_dh12"] <= GOOD_MEDIAN and s["p90_abs_dh12"] <= GOOD_P90 else " "
                cells.append(f"{s['med_abs_dh12']:6.1f} {s['p90_abs_dh12']:5.1f} {s['med_level_err']:5.1f} "
                             f"{s['med_beta']:+5.2f}{good}")
            lines.append(f"{f0:5d} | " + " | ".join(f"{c:^30}" for c in cells))
            res["per_f0"][f"{cond}_{f0}"] = st
        lines.append("")
    lines.append("The rule (variation condition):")
    for f0 in F0S:
        st = res["per_f0"][f"variation_{f0}"]
        good = [a for a in ARMS if st[a]["med_abs_dh12"] <= GOOD_MEDIAN and st[a]["p90_abs_dh12"] <= GOOD_P90]
        cur = "iaif" if f0 <= CURRENT_SWITCH else "tracks"
        if not good:
            choice, why = cur, "no method good enough: unrecoverable, the current method kept"
        else:
            best = min(good, key=lambda a: st[a]["med_level_err"])
            if best == cur or cur not in good:
                choice, why = best, ("the current method, best" if best == cur else
                                     f"the current method ({cur}) isn't good enough")
            else:
                ra = [r for r in rows if r["f0"] == f0 and r["cond"] == "variation" and r["arm"] == best]
                rb = [r for r in rows if r["f0"] == f0 and r["cond"] == "variation" and r["arm"] == cur]
                est, lo, hi = _boot_diff(ra, rb, rng)
                if hi < 0:
                    choice, why = best, f"beats {cur} on level error by {est:+.2f} dB [{lo:+.2f}, {hi:+.2f}]"
                else:
                    choice, why = cur, f"{best} vs {cur} level error {est:+.2f} dB [{lo:+.2f}, {hi:+.2f}]: a tie, kept"
        res["choice"][str(f0)] = {"good": good, "choice": choice, "why": why}
        lines.append(f"  {f0:4d} Hz: good enough {good or '-'} -> {choice.upper()} ({why})")
    lines.append("")
    lines.append("Reported: by Rd and by F1 near H2 (variation condition; median |dH1-H2| per arm)")
    for f0 in F0S:
        parts = []
        for a in ARMS:
            for near in (True, False):
                rs = [r for r in rows if r["f0"] == f0 and r["cond"] == "variation" and r["arm"] == a
                      and (r["f1_near_h2"] == str(near))]
                parts.append(f"{a}{'@F1~H2' if near else ''} {np.nanmedian(np.abs([r['dh12'] for r in rs])) if rs else np.nan:5.1f}"
                             f" (n {len(rs)})")
        lines.append(f"  {f0:4d}: " + "; ".join(parts))
    for rd in RDS:
        parts = []
        for a in ARMS:
            rs = [r for r in rows if r["rd"] == rd and r["cond"] == "variation" and r["arm"] == a]
            parts.append(f"{a} {np.nanmedian(np.abs([r['dh12'] for r in rs])):5.1f}")
        lines.append(f"  Rd {rd}: " + "; ".join(parts) + " (all f0)")
    te = [r["track_err_cents"] for r in rows if r["arm"] == "tracks" and r["cond"] == "variation"]
    lines.append(f"  the tracker's median |F1-F3 error| on these clips: {np.nanmedian(te):.0f} cents")
    rp = out / "real.csv"
    if rp.exists():
        rr = list(csv.DictReader(open(rp, encoding="utf-8")))
        lines += ["", "Real voices (D-202's validation recordings; per-recording medians, then the median; no ground truth):"]
        for m in sorted({r["material"] for r in rr}):
            for band in ("0-250", "250-350", "350-2000"):
                parts = []
                for a in ARMS:
                    sel = [r for r in rr if r["material"] == m and r["band"] == band and r["arm"] == a]
                    if sel:
                        parts.append(f"{a} |beta| {np.median([float(r['abs_beta']) for r in sel]):.2f} ripple "
                                     f"{np.median([float(r['ripple']) for r in sel]):.1f} dB (n {len(sel)})")
                if parts:
                    lines.append(f"  {m} {band} Hz: " + "; ".join(parts))
    (out / "d205.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d205.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("\n".join(lines))


def main():
    cmd, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    {"clips": cmd_clips, "track": cmd_track, "invert": cmd_invert, "real": cmd_real, "report": cmd_report}[cmd](out)


if __name__ == "__main__":
    main()
