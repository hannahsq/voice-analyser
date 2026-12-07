"""D-208: invert a Story tube shape (q1, q2, L, pharynx ratio) from F1-F4 and compare its upper poles and transfer
function with today's uniform-tube shortcut. CPU only; reads D-203's cache (labels, v3.1 readings), renders nothing.

    python scripts/analysis/d208_tract_inversion.py all [--out cache/d208] [--report reports/analysis/d208]

Steps (each skips if its output exists): grid -> truth -> fit (per arm) -> report.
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

D203 = Path("cache/d203")
N_Q1, N_Q2 = 25, 25
PR = np.linspace(0.65, 1.30, 14)  # pharynx ratio
MIN_AREA = 0.1  # the sampler's open-tract rule, at Story's size
SECOND_DIST = 0.25  # a second solution: at least this far from the first in the normalised (q1, q2) box
SECOND_CENTS = 10.0
F_UP_MAX = 7600.0  # the labels' range
F_SEARCH = 9000.0  # tube.F_SEARCH_MAX_HZ
TF_F = np.arange(50.0, 5000.0 + 1e-6, 10.0)
EPI = 6
N_BOOT = 1000
CEILING = {"q1": 0.919, "q2": 0.929, "phar": 0.966}  # D-203 probe 1
R2_TOL = 0.05
WORKERS = int(os.environ.get("D208_WORKERS", "12"))
ARMS = {"a": "closed poles", "b": "acoustic (coupled)", "c": "v3.1 s2 on U", "d": "v3.1 s2 on C",
        "c1": "v3.1 s1 on U", "d1": "v3.1 s1 on C"}


def _q_axes():
    from voice_analyser_synth.synth import tube
    return np.linspace(*tube.Q1_RANGE, N_Q1), np.linspace(*tube.Q2_RANGE, N_Q2)


# ---------------------------------------------------------------- grid

def _grid_one(args):
    i, j, r = args
    from voice_analyser_synth.synth import tube
    q1s, q2s = _q_axes()
    q1, q2 = q1s[i], q2s[j]
    if tube.vowel_areas(q1, q2).min() < MIN_AREA:
        return i, j, r, np.full(4, np.nan)
    try:
        f, _ = tube.poles(tube.build_shape(q1, q2, tube.STORY_LENGTH_CM, pharynx_ratio=PR[r]))
    except RuntimeError:
        return i, j, r, np.full(4, np.nan)
    return i, j, r, (np.log(f[:4]) if len(f) >= 4 else np.full(4, np.nan))


def cmd_grid(out: Path):
    p = out / "grid.npz"
    if p.exists():
        return
    G = np.full((N_Q1, N_Q2, len(PR), 4), np.nan)
    jobs = [(i, j, r) for i in range(N_Q1) for j in range(N_Q2) for r in range(len(PR))]
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, j, r, g in ex.map(_grid_one, jobs, chunksize=20):
            G[i, j, r] = g
    q1s, q2s = _q_axes()
    np.savez(p, G=G, q1=q1s, q2=q2s, pr=PR)
    print(f"grid: {np.isfinite(G[..., 0]).sum()} of {G[..., 0].size} shapes open", flush=True)


# ---------------------------------------------------------------- true shapes (D-203's draws, captured before rendering)

class _Got(Exception):
    pass


def _truth_one(k: int):
    import d203_tract_probe as d
    from voice_analyser_synth.synth import sampler, tube
    cfg = d._cfgs()["C"]
    orig = tube.sample_target
    rows = []
    for t in range(d.TARGETS_PER):
        def steady(rng, spk, n_poles, f_max_hz, p_constrict=0.15, **kw):
            v = orig(np.random.default_rng([d.SEED, k, 203, t]), spk, n_poles, f_max_hz, p_constrict,
                     q_draw=kw.get("q_draw"))
            raise _Got(spk, v)
        tube.sample_target = steady
        try:
            sampler.generate(k, cfg, d.SEED, labels=False)
            raise RuntimeError("sample_target was not called")
        except _Got as e:
            spk, (freqs, _bws, info) = e.args
        finally:
            tube.sample_target = orig
        shape = sampler._target_shape(spk, info)
        a = shape.areas
        tf = 20 * np.log10(np.abs(tube.transfer(TF_F, shape)))
        rows.append({"j": d.TARGETS_PER * k + t, "q1": info["q1"], "L": float(shape.lengths.sum()), "F4": freqs[:4],
                     "epi": float(a[:EPI].mean()), "epi_rel": float(a[:EPI].mean() / a.mean()),
                     "pr": spk.pharynx_ratio, "tf": tf - tf.mean()})
    return rows


def cmd_truth(out: Path):
    p = out / "truth.npz"
    if p.exists():
        return
    import d203_tract_probe as d
    lab = d.load_labels(D203)
    n = len(lab["q1"])
    T = {"epi": np.full(n, np.nan), "epi_rel": np.full(n, np.nan), "pr": np.full(n, np.nan),
         "tf": np.full((n, len(TF_F)), np.nan)}
    with ProcessPoolExecutor(WORKERS) as ex:
        for rows in ex.map(_truth_one, range(n // d.TARGETS_PER), chunksize=10):
            for r in rows:
                j = r["j"]
                assert abs(r["q1"] - lab["q1"][j]) < 1e-12 and abs(r["L"] - lab["L"][j]) < 1e-9, f"draw {j} differs"
                assert np.allclose(r["F4"], lab["F"][j, :4], rtol=1e-9, equal_nan=True), f"poles {j} differ"
                for key in T:
                    T[key][j] = r[key]
    np.savez(p, **T)
    print(f"truth: {n} shapes rebuilt, draws and closed poles match D-203's labels", flush=True)


# ---------------------------------------------------------------- inversion

_INTERP = None


def _interp(out: Path):
    global _INTERP
    if _INTERP is None:
        from scipy.interpolate import RegularGridInterpolator
        z = np.load(out / "grid.npz")
        _INTERP = (RegularGridInterpolator((z["q1"], z["q2"], z["pr"]), z["G"], bounds_error=False, fill_value=np.nan),
                   z["G"], z["q1"], z["q2"], z["pr"])
    return _INTERP


def _obj(x, lf, it):
    g = it(np.asarray(x)[None])[0]
    if not np.all(np.isfinite(g)):
        return 1e6
    d = lf - g
    return float(np.sum((d - d.mean()) ** 2))


def _solve(x0, g0, lf, out: Path):
    """Refine from a grid point (g0: its own log poles; linear interpolation is NaN at a node beside an excluded shape,
    so the node itself is kept unless the refinement beats it); then L from the fitted shape's own poles."""
    from scipy.optimize import minimize

    from voice_analyser_synth.synth import tube
    it, _G, q1s, q2s, pr = _interp(out)
    step = np.array([q1s[1] - q1s[0], q2s[1] - q2s[0], pr[1] - pr[0]])
    simplex = np.vstack([x0, x0 + np.diag(step) * 0.5])
    res = minimize(_obj, x0, args=(lf, it), method="Nelder-Mead",
                   options={"initial_simplex": simplex, "xatol": 1e-4, "fatol": 1e-10, "maxiter": 400})
    d0 = lf - g0
    if res.fun < float(np.sum((d0 - d0.mean()) ** 2)):
        x, g = res.x, it(np.asarray(res.x)[None])[0]
    else:
        x, g = x0, g0
    L = tube.STORY_LENGTH_CM / np.exp(np.mean(lf - g))
    for _ in range(2):  # losses break the 1/L scaling slightly: correct L from the shape's own poles
        shape = tube.build_shape(x[0], x[1], L, pharynx_ratio=x[2], area_scale=(L / tube.STORY_LENGTH_CM) ** 2)
        f, _ = tube.poles(shape)
        L *= np.exp(np.mean(np.log(f[:4]) - lf))
    shape = tube.build_shape(x[0], x[1], L, pharynx_ratio=x[2], area_scale=(L / tube.STORY_LENGTH_CM) ** 2)
    f, _ = tube.poles(shape)
    cents = 1200 / np.log(2) * (np.log(f[:4]) - lf)
    return x, L, shape, f, float(np.sqrt(np.mean(cents**2)))


def _fit_one(args):
    j, F4, out = args
    from voice_analyser_synth.synth import tube
    lf = np.log(F4)
    _it, G, q1s, q2s, pr = _interp(out)
    d = lf[None, None, None, :] - G
    cost = np.sum((d - d.mean(-1, keepdims=True)) ** 2, -1)
    cost = np.where(np.isfinite(cost), cost, np.inf)
    order = np.argsort(cost, axis=None)
    i0 = np.unravel_index(order[0], cost.shape)
    x0 = np.array([q1s[i0[0]], q2s[i0[1]], pr[i0[2]]])
    try:
        x, L, shape, f, rms = _solve(x0, G[i0], lf, out)
    except (RuntimeError, IndexError, ValueError):
        return {"j": j, "ok": False}
    a = shape.areas
    tf = 20 * np.log10(np.abs(tube.transfer(TF_F, shape)))
    up = np.full(4, np.nan)
    up[: min(4, max(0, len(f) - 4))] = f[4:8]
    r = {"j": j, "ok": True, "q1": x[0], "q2": x[1], "pr": x[2], "L": L, "phar": float(shape.lengths[:22].sum()),
         "oral": float(shape.lengths[22:].sum()), "epi": float(a[:EPI].mean()), "epi_rel": float(a[:EPI].mean() / a.mean()),
         "up": up, "tf": tf - tf.mean(), "rms": rms, "rms2": np.nan, "dist2": np.nan}
    # the second solution: the best grid point far enough (normalised q1, q2) from the first's refined point
    span = np.array([q1s[-1] - q1s[0], q2s[-1] - q2s[0]])
    for o in order[1:]:
        if not np.isfinite(cost.flat[o]):
            break
        ii = np.unravel_index(o, cost.shape)
        x1 = np.array([q1s[ii[0]], q2s[ii[1]], pr[ii[2]]])
        if np.hypot(*((x1[:2] - x[:2]) / span)) >= SECOND_DIST:
            try:
                x2, _L2, _s2, _f2, rms2 = _solve(x1, G[ii], lf, out)
            except (RuntimeError, IndexError, ValueError):
                break
            r["rms2"], r["dist2"] = rms2, float(np.hypot(*((x2[:2] - x[:2]) / span)))
            break
    return r


def arm_inputs(arm: str):
    """F1-F4 per kept clip for one arm (NaN where the arm has none)."""
    import d203_tract_probe as d
    lab = d.load_labels(D203)
    if arm == "a":
        return lab["F"][:, :4]
    if arm == "b":
        return lab["Fa"][:, :4]
    ck = "s2" if arm in ("c", "d") else "s1"
    a = "U" if arm[0] == "c" else "C"
    f = np.load(D203 / f"feat_{ck}_{a}.npz")
    F = np.full((len(lab["q1"]), 4), np.nan)
    F[f["ids"]] = f["F"]
    return F


def kept() -> np.ndarray:
    """D-203's kept clips (the same drops: residual oscillation, missing poles, f0 or readings)."""
    import d203_tract_probe as d
    lab = d.load_labels(D203)
    ok = ~(lab["residual"] > d.RESIDUAL_MAX) & np.all(np.isfinite(lab["F"][:, :4]), 1) & np.isfinite(lab["f0"])
    for ck in d.CKPTS:
        for a in ("C", "U"):
            f = np.load(D203 / f"feat_{ck}_{a}.npz")
            assert np.array_equal(f["ids"], np.arange(len(ok)))
            ok &= np.isfinite(f["h"][:, 0]) & np.all(np.isfinite(f["F"]), 1)
    return np.flatnonzero(ok)


def cmd_fit(out: Path, arm: str, limit: int | None = None):
    p = out / f"fit_{arm}.npz"
    if p.exists():
        return
    keep = kept()
    if limit:
        keep = keep[:limit]
    F = arm_inputs(arm)
    jobs = [(int(j), F[j], out) for j in keep if np.all(np.isfinite(F[j])) and np.all(F[j] > 0) and np.all(np.diff(F[j]) > 0)]
    rows = []
    with ProcessPoolExecutor(WORKERS) as ex:
        for n, r in enumerate(ex.map(_fit_one, jobs, chunksize=8), 1):
            rows.append(r)
            if n % 1000 == 0:
                print(f"fit {arm}: {n}/{len(jobs)}", flush=True)
    n = len(keep)
    pos = {int(j): q for q, j in enumerate(keep)}
    R = {"ids": keep, "ok": np.zeros(n, bool), "up": np.full((n, 4), np.nan), "tf": np.full((n, len(TF_F)), np.nan)}
    for key in ("q1", "q2", "pr", "L", "phar", "oral", "epi", "epi_rel", "rms", "rms2", "dist2"):
        R[key] = np.full(n, np.nan)
    for r in rows:
        q = pos[r["j"]]
        R["ok"][q] = r["ok"]
        if r["ok"]:
            for key in R:
                if key not in ("ids", "ok"):
                    R[key][q] = r[key]
    np.savez(p, **R)
    print(f"fit {arm}: {int(R['ok'].sum())} of {n} kept clips fitted ({n - len(jobs)} without usable F1-F4)", flush=True)


# ---------------------------------------------------------------- baselines and report

def baseline(F4: np.ndarray, f0: np.ndarray, B4: np.ndarray | None = None):
    """Today's shortcut: uniform-tube F5-F8 at the formants' apparent length (no Nyquist cut-off), and the cascade
    response with those poles, bandwidths from `bandwidth_prior` (or the given B1-B4)."""
    from voice_analyser_synth.backend import corrections, vtl
    from voice_analyser_synth.synth import tract
    length = vtl.apparent_vtl(F4)
    n = np.arange(5, 9)
    up = (2 * n[None, :] - 1) * vtl.C_CM_S / (4 * length[:, None])
    allf = np.concatenate([F4, up], 1)
    bw = tract.bandwidth_prior(allf, f0[:, None])
    if B4 is not None:
        bw[:, :4] = B4
    tf = np.empty((len(F4), len(TF_F)))
    for s in range(0, len(F4), 256):
        sl = slice(s, s + 256)
        f = np.broadcast_to(TF_F, (len(F4[sl]), len(TF_F)))
        tf[sl] = corrections.formant_gain_db(f, allf[sl], bw[sl], f0[sl], 16000.0)
    return up, tf - tf.mean(1, keepdims=True)


def _boot(x, groups, rng):
    u, inv = np.unique(groups, return_inverse=True)
    s = np.bincount(inv, x, len(u))
    c = np.bincount(inv, None, len(u))
    m = []
    for _ in range(N_BOOT):
        b = rng.integers(0, len(u), len(u))
        w = np.bincount(b, None, len(u))
        m.append((w @ s) / (w @ c))
    return float(x.mean()), np.percentile(m, [2.5, 97.5])


def _r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def cmd_report(out: Path, rep: Path):
    import d203_tract_probe as d
    rep.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([d.SEED, 208])
    lab = d.load_labels(D203)
    T = dict(np.load(out / "truth.npz"))
    cents = 1200 / np.log(2)
    res: dict = {}
    lines = [f"D-208: inverting a Story tube shape from F1-F4. D-203's {len(kept())} kept clips (seed {d.SEED}); "
             f"grid {N_Q1} x {N_Q2} x {len(PR)} (pharynx ratio {PR[0]:.2f}-{PR[-1]:.2f}). Intervals: 95 % bootstrap over "
             f"speaker draws ({N_BOOT}). Errors: inversion minus today's uniform-tube shortcut (negative = inversion better).", ""]
    tert = np.nanpercentile(lab["length_cm"], [100 / 3, 200 / 3])
    for arm, name in ARMS.items():
        R = dict(np.load(out / f"fit_{arm}.npz"))
        ok = R["ok"]
        ids = R["ids"][ok]
        g = ids // d.TARGETS_PER
        F4 = arm_inputs(arm)[ids]
        f0 = lab["f0"][ids]
        up_b, tf_b = baseline(F4, f0)
        Ft = lab["F"][ids, 4:8]
        has = np.isfinite(Ft) & (Ft < F_UP_MAX)
        e_inv = np.where(has, np.abs(cents * np.log(R["up"][ok] / Ft)), np.nan)
        e_base = np.where(has, np.abs(cents * np.log(up_b / Ft)), np.nan)
        inv_missing = has & ~np.isfinite(e_inv)  # a true pole the fitted shape lacks: placed at the search limit
        e_inv = np.where(inv_missing, np.abs(cents * np.log(F_SEARCH / Ft)), e_inv)
        row_ok = has.any(1)
        clip_up_inv = np.nanmean(np.where(has, e_inv, np.nan), 1)
        clip_up_base = np.nanmean(np.where(has, e_base, np.nan), 1)
        tf_t = T["tf"][ids]
        tf_inv = np.sqrt(np.mean((R["tf"][ok] - tf_t) ** 2, 1))
        tf_base = np.sqrt(np.mean((tf_b - tf_t) ** 2, 1))
        du = clip_up_inv[row_ok] - clip_up_base[row_ok]
        dt = tf_inv - tf_base
        mu, ciu = _boot(du, g[row_ok], rng)
        mt, cit = _boot(dt, g, rng)
        r2 = {t: _r2(lab[t][ids], R[t][ok]) for t in ("q1", "q2", "phar", "oral", "L")}
        epi = np.abs(np.log(R["epi"][ok] / T["epi"][ids]))
        epi_rel = np.abs(np.log(R["epi_rel"][ok] / T["epi_rel"][ids]))
        second = np.isfinite(R["rms2"][ok]) & (R["rms2"][ok] <= R["rms"][ok] + SECOND_CENTS)
        a = {"n": int(len(ok)), "fitted": int(ok.sum()), "fit_rms_cents_median": float(np.median(R["rms"][ok])),
             "r2": r2, "epi_abs_log_median": float(np.median(epi)), "epi_rel_abs_log_median": float(np.median(epi_rel)),
             "upper_cents_median_per_pole": {f"F{5 + i}": [float(np.nanmedian(e_inv[:, i][has[:, i]])),
                                                          float(np.nanmedian(e_base[:, i][has[:, i]]))] for i in range(4)},
             "upper_clip_mean": [float(np.mean(clip_up_inv[row_ok])), float(np.mean(clip_up_base[row_ok]))],
             "upper_diff": [mu, *ciu], "upper_n": int(row_ok.sum()), "upper_missing": int(inv_missing.any(1).sum()),
             "tf_rms_db_median": [float(np.median(tf_inv)), float(np.median(tf_base))],
             "tf_rms_db_mean": [float(tf_inv.mean()), float(tf_base.mean())], "tf_diff": [mt, *cit],
             "second_share": float(second.mean()), "second_dist_median": float(np.nanmedian(R["dist2"][ok][second]))
             if second.any() else None}
        lines += [f"Arm ({arm}) {name}: {a['fitted']} of {a['n']} fitted; F1-F4 fit error median {a['fit_rms_cents_median']:.1f} cents RMS",
                  "   shape R^2: " + "  ".join(f"{t} {v:.3f}" for t, v in r2.items())
                  + f"   epilarynx |log ratio| median {a['epi_abs_log_median']:.3f} (relative to mean area {a['epi_rel_abs_log_median']:.3f})",
                  "   F5-F8 median |cents| (inversion / uniform): " + "  ".join(
                      f"{k} {v[0]:.0f} / {v[1]:.0f}" for k, v in a["upper_cents_median_per_pole"].items())
                  + f"; clip mean {a['upper_clip_mean'][0]:.0f} / {a['upper_clip_mean'][1]:.0f}, diff {mu:+.1f} [{ciu[0]:+.1f}, {ciu[1]:+.1f}]"
                  + f" (n {a['upper_n']}; {a['upper_missing']} clips where the fitted shape has no pole below {F_SEARCH:.0f} Hz for a true one, counted at that limit)",
                  f"   transfer function RMS dB (inversion / cascade): median {a['tf_rms_db_median'][0]:.2f} / {a['tf_rms_db_median'][1]:.2f}, "
                  f"mean {a['tf_rms_db_mean'][0]:.2f} / {a['tf_rms_db_mean'][1]:.2f}, diff {mt:+.2f} [{cit[0]:+.2f}, {cit[1]:+.2f}]",
                  f"   second solution within {SECOND_CENTS:.0f} cents: {100 * a['second_share']:.1f} % of clips"
                  + (f" (median normalised q distance {a['second_dist_median']:.2f})" if a["second_dist_median"] is not None else "")]
        a["upper_pass"] = bool(ciu[1] < 0)
        a["tf_pass"] = bool(cit[1] < 0)
        # breakdowns: f0 band, length third, unmodelled features
        Lc = lab["length_cm"][ids]
        groups_b = {**{f"f0 {lo}-{hi}": (f0 >= lo) & (f0 < hi) for lo, hi in d.F0_BANDS},
                    "length short": Lc < tert[0], "length mid": (Lc >= tert[0]) & (Lc < tert[1]), "length long": Lc >= tert[1],
                    "constriction": lab["constrict"][ids].astype(bool),
                    "pg or pm": (lab["pg"][ids] != 0) | (lab["pm"][ids] != 0),
                    "none of those": ~lab["constrict"][ids].astype(bool) & (lab["pg"][ids] == 0) & (lab["pm"][ids] == 0)}
        a["by"] = {}
        for gname, m in groups_b.items():
            mu_ = m & row_ok
            a["by"][gname] = {"n": int(m.sum()), "upper_diff": float(np.mean(clip_up_inv[mu_] - clip_up_base[mu_])) if mu_.any() else None,
                              "tf_diff": float(dt[m].mean()) if m.any() else None,
                              "r2_q1": _r2(lab["q1"][ids][m], R["q1"][ok][m]) if m.sum() > 2 else None,
                              "fit_rms": float(np.median(R["rms"][ok][m])) if m.any() else None}
            lines.append(f"     {gname:15s} n {m.sum():4d}: F5-F8 diff {a['by'][gname]['upper_diff']:+7.1f} cents, "
                         f"TF diff {a['by'][gname]['tf_diff']:+.2f} dB, q1 R^2 {a['by'][gname]['r2_q1']:.3f}, "
                         f"fit {a['by'][gname]['fit_rms']:.1f} cents")
        if arm == "a":
            _, tf_bt = baseline(F4, f0, lab["B"][ids, :4])
            tf_bt_e = np.sqrt(np.mean((tf_bt - tf_t) ** 2, 1))
            m2, ci2 = _boot(tf_inv - tf_bt_e, g, rng)
            a["tf_vs_true_B"] = [float(np.median(tf_bt_e)), m2, *ci2]
            lines.append(f"   cascade with the true closed B1-B4: TF median {np.median(tf_bt_e):.2f} dB; inversion minus it {m2:+.2f} [{ci2[0]:+.2f}, {ci2[1]:+.2f}]")
        res[arm] = a
        lines.append("")
    a = res["a"]
    shape_ok = {t: a["r2"][t] >= CEILING[t] - R2_TOL for t in CEILING}
    r1 = a["upper_pass"] and a["tf_pass"] and all(shape_ok.values())
    r2c = r1 and res["c"]["upper_pass"] and res["c"]["tf_pass"]
    lines += ["Decision rule",
              f"  1. arm (a): F5-F8 {'pass' if a['upper_pass'] else 'fail'}, transfer function {'pass' if a['tf_pass'] else 'fail'}, "
              + ", ".join(f"{t} R^2 {a['r2'][t]:.3f} vs {CEILING[t] - R2_TOL:.3f} {'pass' if v else 'fail'}" for t, v in shape_ok.items())
              + f" -> {'usable from exact formants' if r1 else 'NOT usable from exact formants (rule 3: a learned tract head)'}"]
    if r1:
        c = res["c"]
        lines.append(f"  2. arm (c): F5-F8 {'pass' if c['upper_pass'] else 'fail'}, transfer function {'pass' if c['tf_pass'] else 'fail'}"
                     f" -> {'usable from v3.1' if r2c else 'not from v3.1; S1 waits for v3.2'}")
    res["decision"] = {"rule1": r1, "rule2": r2c, "shape_ok": shape_ok}
    (rep / "d208.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (rep / "d208.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("grid", "truth", "fit", "report", "all"))
    ap.add_argument("--out", type=Path, default=Path("cache/d208"))
    ap.add_argument("--report", type=Path, default=Path("reports/analysis/d208"))
    ap.add_argument("--arm", choices=tuple(ARMS))
    ap.add_argument("--limit", type=int, help="smoke: only the first N kept clips")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd in ("grid", "all"):
        cmd_grid(a.out)
    if a.cmd in ("truth", "all"):
        cmd_truth(a.out)
    if a.cmd in ("fit", "all"):
        for arm in ([a.arm] if a.arm else ARMS):
            cmd_fit(a.out, arm, a.limit)
    if a.cmd in ("report", "all"):
        cmd_report(a.out, a.report)


if __name__ == "__main__":
    main()
