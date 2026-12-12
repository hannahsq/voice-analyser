r"""D-234: does reading the phase a few cycles at a time make it robust to the f0 estimate? D-233's PDe arm with phase
distortion measured over short frames (N = 4 estimated periods, hop one period, inside D-223's measurement window; the
frames' phasors averaged) instead of the whole window. See decisions.md D-234.

    python d234_short_frames.py feats     (CPU pool: short-frame PD at each trunk's estimate, D-233's f0)
    python d234_short_frames.py heads INPUT [ARM]   (CPU: D-232's PD and PD2 arms on short-frame PD; INPUT H_bi1 or
                                                      H_bi2; reported as PDs, PDs2)
    python d234_short_frames.py score     (CPU pool: re-render at the true pressure and peak; reported)
    python d234_short_frames.py report
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d223_area_pulse_probe as P  # noqa: E402
import d224_pulse_sources as Q  # noqa: E402

CACHE = Path(os.environ.get("D234_CACHE", ROOT / "cache/d234"))
REP = Path(os.environ.get("D234_REP", ROOT / "reports/analysis/d234"))
D233 = Path(os.environ.get("D233_CACHE", ROOT / "cache/d233"))
WORKERS = int(os.environ.get("D234_WORKERS", "16"))
SMOKE_N = int(os.environ["D234_SMOKE_N"]) if "D234_SMOKE_N" in os.environ else None
TRUNKS = ("bi1", "bi2")
NPER = 4
SEED = 234
N_BOOT = 1000
D_RMS, D_OQ, D_CLOSE = 0.005, 0.05, 0.05
ARMS = ("PD", "PD2")
NAMES = {"PD": "PDs", "PD2": "PDs2"}


def pd_short(y, f0, K, N=NPER):
    """PD (cos / sin parts, 2 (K - 1)) from frames of N periods at f0 (rectangular, whole periods so the harmonics are
    orthogonal at f0), hop one period, inside D-223's measurement window; per-frame unit phasors
    e^{j(phi_(k+1) - phi_k - phi_1)} averaged over frames; zero where k f0 or (k + 1) f0 is above P.FMAX."""
    k = int(min(K, np.floor(P.FMAX / f0)))
    per = P.FS / f0
    L = int(round(N * per))
    n0, n1 = int(P.MEAS[0] * P.FS), int(P.MEAS[1] * P.FS)
    starts = (n0 + np.arange(int((n1 - n0 - L) / per) + 1) * per).astype(int)
    kk = np.arange(1, k + 1)
    z = np.zeros(K - 1, complex)
    for s in starts:
        t = np.arange(s, s + L) / P.FS
        ph = np.angle(np.exp(-2j * np.pi * np.outer(kk * f0, t)) @ y[s:s + L])
        z[:k - 1] += np.exp(1j * (ph[1:] - ph[:-1] - ph[0]))
    z /= len(starts)
    return np.r_[z.real, z.imag]


def _clip(args):
    import d225_hb_pulse_head as R
    which, i, f0 = args
    y = np.load(P.CACHE / which / f"{i:05d}.npz")["audio"].astype(np.float64)
    return i, pd_short(y, f0, R.KH)


def feats():
    from concurrent.futures import ProcessPoolExecutor
    import d225_hb_pulse_head as R
    CACHE.mkdir(parents=True, exist_ok=True)
    for which in P.SETS:
        out = CACHE / f"feat_{which}.npz"
        if out.exists():
            continue
        F0 = np.load(D233 / f"f0_{which}.npz")
        n = P.SETS[which][1]
        res = {}
        for tk in TRUNKS:
            f0e = F0[f"f0_{tk}"]
            ids = np.flatnonzero(np.isfinite(f0e))[:SMOKE_N]
            pd = np.full((n, 2 * (R.KH - 1)), np.nan)
            t0 = time.time()
            with ProcessPoolExecutor(WORKERS) as ex:
                for i, v in ex.map(_clip, [(which, int(i), float(f0e[i])) for i in ids], chunksize=8):
                    pd[i] = v
            print(f"{which} {tk}: {len(ids)} clips ({time.time() - t0:.0f} s)", flush=True)
            res[f"pds_{tk}"] = pd
        np.savez(out, **res)


def _X(which, inp, arm):
    """D-232's PD input with short-frame PD at this trunk's estimated f0."""
    tk = inp.split("_")[1]
    pd = np.load(CACHE / f"feat_{which}.npz")[f"pds_{tk}"]
    return np.c_[Q._arm_X(which, inp), pd]


def heads(inp, only=None):
    """D-232's heads, unchanged but for the input (its PD / PD2 arms, seeds as there)."""
    import d232_phase_input_head as D32
    D32.CACHE, D32.ARMS, D32._X = CACHE, ARMS, _X
    D32.heads(inp, only)


def _all():
    import d232_phase_input_head as D32
    E = {}
    for t in ("H_bi1", "H_bi2"):
        for a in ("A", "A2", "PD"):
            E[f"{t}_{a}"] = np.load(D32.CACHE / f"head_{t}_{a}.npz")["est"]
        for a, nm in (("PD", "PDe"), ("PD2", "PDe2")):
            E[f"{t}_{nm}"] = np.load(D233 / f"head_{t}_{a}.npz")["est"]
        for a in ARMS:
            E[f"{t}_{NAMES[a]}"] = np.load(CACHE / f"head_{t}_{a}.npz")["est"]
    return E


def _score_one(args):
    import d230_shift_tolerant_head as D30
    D30.CACHE = CACHE
    return D30._score_one(args)


def score():
    from concurrent.futures import ProcessPoolExecutor
    import d228_unnormalised_head as D8
    me = P._meta("eval")
    E = {k: v for k, v in _all().items() if k.endswith(("PDs", "PDs2"))}
    H = {k: D8._shape(v) for k, v in E.items()}
    ok = {k: np.all(np.isfinite(v), 1) for k, v in E.items()}
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    jobs = [(int(i), {k: (v[i] if ok[k][i] else None) for k, v in H.items()})
            for i in np.flatnonzero(me["valid"])[:SMOKE_N] if not (CACHE / "score" / f"{int(i):05d}.json").exists()]
    with ProcessPoolExecutor(int(os.environ.get("D234_SCORE_WORKERS", "24"))) as ex:
        list(ex.map(_score_one, jobs, chunksize=4))
    print(f"score: {len(jobs)} clips", flush=True)


def report():
    import d225_hb_pulse_head as R
    import d226_phase_pulse_head as D26
    import d227_true_area_head as T7
    import d228_unnormalised_head as D8
    import d229_derivative_head as D9
    import d231_phase_feature_probe as D31
    import d232_phase_input_head as D32
    REP.mkdir(parents=True, exist_ok=True)
    me = P._meta("eval")
    ids = np.flatnonzero(me["valid"])[:SMOKE_N]
    tru = T7._truth("eval")["area"][ids]
    f0t = np.load(R.CACHE / "prep_eval.npz")["f0"][ids]
    F0 = np.load(D233 / "f0_eval.npz")
    E = {k: v[ids] for k, v in _all().items()}
    ok = np.all([np.all(np.isfinite(v), 1) for v in E.values()], 0)
    tru, f0t = tru[ok], f0t[ok]
    oq_t = R.oq128(tru)
    cr_t, ca_t = D9.closure(tru)
    lc_t = np.log(cr_t)
    S = {int(i): json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids[ok]}
    H = {}
    lines = [f"D-234: D-233's PDe arm with phase distortion from short frames ({NPER} estimated periods, hop one "
             f"period). Evaluation clips {int(ok.sum())} of {len(ids)}.", ""]
    # feature level: distance of each PD from D-232's (long window, true f0), against its between-clip spread
    pd_true = D32._phase("eval")["PD"][ids][ok]
    F33 = np.load(D233 / "feat_eval.npz")
    F34 = np.load(CACHE / "feat_eval.npz")
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(pd_true))
    rms = lambda a, b: np.sqrt(np.mean((a - b) ** 2, 1))
    spread = float(np.median(rms(pd_true, pd_true[perm])))
    feat = {"spread_true_pd": spread}
    for tk in TRUNKS:
        pde = D31.phase_distortion(np.nan_to_num(F33[f"tc_{tk}"]), F33[f"mask_{tk}"])[ids][ok]
        pds = F34[f"pds_{tk}"][ids][ok]
        feat[tk] = {"PDe": float(np.median(rms(pde, pd_true))), "PDs": float(np.median(rms(pds, pd_true)))}
    lines.append(f"Features (reported): D-232's PD (true f0, long window) has a between-clip spread of {spread:.3f}; "
                 "median distance from it: " + "; ".join(f"{tk} PDe {feat[tk]['PDe']:.3f}, PDs {feat[tk]['PDs']:.3f}"
                                                        for tk in TRUNKS))
    lines += ["", "Against the true area: RMS (median); R^2 of open quotient, minimum / peak, mean level, log peak "
              "closing rate; closing timing error (median, cycles); closing-rate ratio (median); misfit (reported, "
              "short-frame arms)", ""]
    for k, e in E.items():
        C = D8._shape(e[ok])
        r = np.sqrt(np.mean((C - tru) ** 2, 1))
        cr, ca = D9.closure(C)
        oq, lc = R.oq128(C), np.log(np.maximum(cr, 1e-6))
        mis = None
        if k.endswith(("PDs", "PDs2")):
            mis = np.array([S[i][k] if S[i].get(k) is not None else np.nan for i in ids[ok]])
        h = {"rms": float(np.median(r)), "r2_oq": P._r2(oq_t, oq), "r2_min": P._r2(tru.min(1), C.min(1)),
             "r2_level": P._r2(tru.mean(1), C.mean(1)), "r2_close": P._r2(lc_t, lc),
             "close_timing": float(np.median(np.abs((ca - ca_t + 0.5) % 1 - 0.5))),
             "close_ratio": float(np.median(cr / cr_t)), "misfit": P._med(mis) if mis is not None else None,
             "_r": r, "_oq": oq, "_lc": lc}
        H[k] = h
        lines.append(f"{k}: RMS {h['rms']:.4f}; R^2 OQ {h['r2_oq']:.3f}, min {h['r2_min']:.3f}, level "
                     f"{h['r2_level']:.3f}, closing rate {h['r2_close']:.3f}; timing {h['close_timing']:.3f}; rate "
                     f"ratio {h['close_ratio']:.2f}" + (f"; misfit {h['misfit']:.2f} dB" if mis is not None else ""))
    lines.append("")

    def paired(base, test, tag):
        x, y = H[base], H[test]
        d = x["_r"] - y["_r"]
        rg = np.random.default_rng([SEED, tag])
        bs, bo, bc = [], [], []
        for _ in range(N_BOOT):
            j = rg.integers(0, len(d), len(d))
            bs.append(np.median(d[j]))
            bo.append(P._r2(oq_t[j], y["_oq"][j]) - P._r2(oq_t[j], x["_oq"][j]))
            bc.append(P._r2(lc_t[j], y["_lc"][j]) - P._r2(lc_t[j], x["_lc"][j]))
        q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
        return {"rms": float(np.median(d)), "ci_rms": q(bs), "oq": y["r2_oq"] - x["r2_oq"], "ci_oq": q(bo),
                "close": y["r2_close"] - x["r2_close"], "ci_close": q(bc), "rms_worse": y["rms"] - x["rms"]}

    def helps(p, thr_r, thr_o):
        on = [m for m, thr in (("rms", thr_r), ("oq", thr_o)) if p[m] >= thr and p[f"ci_{m}"][0] > 0]
        p.update({"thr_rms": thr_r, "thr_oq": thr_o, "passes_on": on,
                  "helps": bool(on) and p["rms_worse"] <= D_RMS and p["close"] >= -D_CLOSE})
        return p["helps"]

    PR, rd = {}, {"robust (PDs kept against PD)": [], "better (PDs against PDe)": [], "PDs helps against A": []}
    for t_i, t in enumerate(("H_bi1", "H_bi2")):
        fl = paired(f"{t}_A", f"{t}_A2", 10 * t_i)
        fle = paired(f"{t}_PDe", f"{t}_PDe2", 10 * t_i + 1)
        fls = paired(f"{t}_PDs", f"{t}_PDs2", 10 * t_i + 2)
        PR[f"{t}: A2 vs A (D-232's floor)"] = fl
        PR[f"{t}: PDe2 vs PDe (D-233's floor)"] = fle
        PR[f"{t}: PDs2 vs PDs (floor)"] = fls
        k = paired(f"{t}_PD", f"{t}_PDs", 10 * t_i + 3)
        thr_k = max(D_RMS, 2 * abs(fls["rms"]))
        k.update({"thr_rms": thr_k, "kept": bool(-k["rms"] <= thr_k and k["oq"] >= -D_OQ)})
        PR[f"{t}: PDs vs PD (robust)"] = k
        b = paired(f"{t}_PDe", f"{t}_PDs", 10 * t_i + 4)
        helps(b, max(D_RMS, 2 * abs(fle["rms"])), max(D_OQ, 2 * abs(fle["oq"])))
        PR[f"{t}: PDs vs PDe (better)"] = b
        a = paired(f"{t}_A", f"{t}_PDs", 10 * t_i + 5)
        helps(a, max(D_RMS, 2 * abs(fl["rms"])), max(D_OQ, 2 * abs(fl["oq"])))
        PR[f"{t}: PDs vs A (reported)"] = a
        g = paired(f"{t}_A", f"{t}_PD", 10 * t_i + 6)
        PR[f"{t}: PDs share of PD's gain (reported)"] = {
            "rms": a["rms"] / g["rms"] if g["rms"] else float("nan"),
            "oq": a["oq"] / g["oq"] if g["oq"] else float("nan")}
        e = np.abs(1200 * np.log2(F0[f"f0_{t.split('_')[1]}"][ids][ok] / f0t))
        dd = H[f"{t}_PDs"]["_r"] - H[f"{t}_PD"]["_r"]
        edges = np.quantile(e, [1 / 3, 2 / 3])
        bi = np.digitize(e, edges)
        PR[f"{t}: PDs - PD RMS by f0-error tercile (reported)"] = {
            "edges_cents": [float(x) for x in edges], "median_change": [float(np.median(dd[bi == j])) for j in range(3)]}
        rd["robust (PDs kept against PD)"].append(k["kept"])
        rd["better (PDs against PDe)"].append(b["helps"])
        rd["PDs helps against A"].append(a["helps"])
    rd = {s: all(v) for s, v in rd.items()}
    lines.append("Comparisons (RMS: base - test, paired median [95 %]; R^2 OQ and closing rate: test - base [95 %])")
    for k, p in PR.items():
        if "ci_rms" in p:
            s = (f"  {k}: RMS {p['rms']:+.4f} [{p['ci_rms'][0]:+.4f}, {p['ci_rms'][1]:+.4f}]; OQ {p['oq']:+.3f} "
                 f"[{p['ci_oq'][0]:+.3f}, {p['ci_oq'][1]:+.3f}]; close {p['close']:+.3f} [{p['ci_close'][0]:+.3f}, "
                 f"{p['ci_close'][1]:+.3f}]")
            if "helps" in p:
                s += f"; thresholds {p['thr_rms']:.4f} / {p['thr_oq']:.3f}; {','.join(p['passes_on']) or '-'}; {p['helps']}"
            if "kept" in p:
                s += f"; RMS threshold {p['thr_rms']:.4f}; kept {p['kept']}"
        else:
            s = f"  {k}: " + json.dumps(p)
        lines.append(s)
    lines += ["", "READING (registered; both H seeds)"] + [f"  {s}: {v}" for s, v in rd.items()]
    for h in H.values():
        h.pop("_r"), h.pop("_oq"), h.pop("_lc")
    (REP / "d234.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d234.json").write_text(json.dumps({"features": feat, "heads": H, "paired": PR, "reading": rd}, indent=1,
                                              default=float), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        heads(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        {"feats": feats, "score": score, "report": report}[cmd]()
