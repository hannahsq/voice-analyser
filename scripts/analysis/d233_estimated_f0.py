r"""D-233: does the phase's gain survive the analyser's own f0? D-232's phase heads with D-231's phase features
recomputed at each trunk's own f0 estimate. See decisions.md D-233.

    python d233_estimated_f0.py f0        (GPU: each B+I trunk over the clips; the median f0 over the frames H averages)
    python d233_estimated_f0.py feats     (CPU pool: D-231's harmonics, PD, RPS, ST and CC at each trunk's estimate)
    python d233_estimated_f0.py heads INPUT [ARM]   (CPU: D-232's PD, PD2, ALL arms on the estimated-f0 features;
                                                      INPUT H_bi1 or H_bi2; reported as PDe, PDe2, ALLe)
    python d233_estimated_f0.py score     (CPU pool: re-render at the true pressure and peak; reported)
    python d233_estimated_f0.py report
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d223_area_pulse_probe as P  # noqa: E402
import d224_pulse_sources as Q  # noqa: E402

CACHE = Path(os.environ.get("D233_CACHE", ROOT / "cache/d233"))
TRUNKS = ("bi1", "bi2")


def f0_pass():
    """As D-224's H features (no augmentation): the same audio, fade and frames (voiced and sonorant, f0 > 0, inside
    D-223's inversion window); keeps the frames' median f0 and its spread, and the frames' mean h as a check against H."""
    import torch
    d203 = P._d203()
    from vocal_analysis.device import DeviceConfig, setup_device
    dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
    nf_ = int(P.FADE * P.FS)
    fade = 0.5 - 0.5 * np.cos(np.pi * np.arange(nf_) / nf_)
    lo, hi = int(P.WIN[0] * 100), int(P.WIN[1] * 100)
    CACHE.mkdir(parents=True, exist_ok=True)
    for which in P.SETS:
        out = CACHE / f"f0_{which}.npz"
        if out.exists():
            continue
        meta = P._meta(which)
        n = P.SETS[which][1]
        R = {}
        for tk in TRUNKS:
            m = d203.V31(P.CKPT[tk], dev)
            f0m, f0s, nfr = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int)
            h = np.full((n, 128), np.nan, np.float32)
            t0 = time.time()
            for j in range(n):
                if not meta["valid"][j]:
                    continue
                x = np.load(P.CACHE / which / f"{j:05d}.npz")["audio"].astype(np.float64)
                x[:nf_] *= fade
                x[-nf_:] *= fade[::-1]
                r = m.file(x.astype(np.float32))
                ok = (r["voiced_p"] > 0.5) & (r["sonorant_p"] > 0.5) & (r["f0"] > 0)
                ok[:lo] = False
                ok[hi:] = False
                if ok.any():
                    f = np.asarray(r["f0"])[ok]
                    f0m[j], f0s[j], nfr[j] = np.median(f), 1200 * np.std(np.log2(f)), int(ok.sum())
                    h[j] = r["h"][ok].mean(0)
            del m
            torch.cuda.empty_cache()
            H = Q._arm_X(which, f"H_{tk}")
            fin = np.isfinite(h[:, 0]) & np.isfinite(H[:, 0])
            print(f"{which} {tk}: {int(np.isfinite(f0m).sum())} clips with frames ({time.time() - t0:.0f} s); check "
                  f"against cached H: max |h - H| {np.max(np.abs(h[fin] - H[fin])):.2e}, clips with frames here and "
                  f"not there {int((np.isfinite(h[:, 0]) != np.isfinite(H[:, 0])).sum())}", flush=True)
            R.update({f"f0_{tk}": f0m, f"spread_{tk}": f0s, f"frames_{tk}": nfr})
        np.savez(out, **R)


# ---------------------------------------------------------------- features at the estimated f0

WORKERS = int(os.environ.get("D233_WORKERS", "16"))
SMOKE_N = int(os.environ["D233_SMOKE_N"]) if "D233_SMOKE_N" in os.environ else None
REP = Path(os.environ.get("D233_REP", ROOT / "reports/analysis/d233"))
SEED = 233
N_BOOT = 1000
D_RMS, D_OQ, D_CLOSE = 0.005, 0.05, 0.05


def _clip_feats(args):
    """One clip at one trunk's estimate: complex harmonics 1..KH (D-225's mask rule: those below 5 kHz), ST and its
    closure estimate, and CC centred on that estimate less D-231's lag."""
    import d225_hb_pulse_head as R
    import d226_phase_pulse_head as D26
    import d231_phase_feature_probe as D31
    which, i, f0, lag = args
    y = np.load(P.CACHE / which / f"{i:05d}.npz")["audio"].astype(np.float64)
    k = int(min(R.KH, np.floor(P.FMAX / f0)))
    tc = np.zeros(R.KH, complex)
    mask = np.zeros(R.KH)
    tc[:k] = D26.audio_harm(y, f0, k)
    mask[:k] = 1.0
    st, g = D31.short_time(y, f0)
    cc = D31.cepstral(y, f0, (g - lag) % 1.0) if np.isfinite(g) else None
    return i, tc, mask, st, cc


def feats():
    from concurrent.futures import ProcessPoolExecutor
    import d225_hb_pulse_head as R
    import d231_phase_feature_probe as D31
    lag = float(np.load(D31.CACHE / "feat_train.npz")["lag"])
    for which in P.SETS:
        out = CACHE / f"feat_{which}.npz"
        if out.exists():
            continue
        F0 = np.load(CACHE / f"f0_{which}.npz")
        n = P.SETS[which][1]
        R_ = {}
        for tk in TRUNKS:
            f0e = F0[f"f0_{tk}"]
            ids = np.flatnonzero(np.isfinite(f0e))[:SMOKE_N]
            tc = np.full((n, R.KH), np.nan, complex)
            mask = np.zeros((n, R.KH))
            st = np.full((n, D31.NST * (1 + 2 * D31.NB)), np.nan)
            cc = np.full((n, D31.NCC + D31.NSEG + 1), np.nan)
            t0 = time.time()
            with ProcessPoolExecutor(WORKERS) as ex:
                for i, c, m, s, q in ex.map(_clip_feats, [(which, int(i), float(f0e[i]), lag) for i in ids], chunksize=8):
                    tc[i], mask[i] = c, m
                    if s is not None:
                        st[i] = s
                    if q is not None:
                        cc[i] = q
            print(f"{which} {tk}: {len(ids)} clips ({time.time() - t0:.0f} s); ST and CC missing on "
                  f"{int((~np.isfinite(st[ids, 0])).sum())} / {int((~np.isfinite(cc[ids, 0])).sum())}", flush=True)
            R_.update({f"tc_{tk}": tc, f"mask_{tk}": mask, f"st_{tk}": st, f"cc_{tk}": cc})
        np.savez(out, lag=lag, **R_)


def _X(which, inp, arm):
    """D-232's inputs with every phase feature at this trunk's estimated f0."""
    import d231_phase_feature_probe as D31
    tk = inp.split("_")[1]
    F = np.load(CACHE / f"feat_{which}.npz")
    tc, mask = np.nan_to_num(F[f"tc_{tk}"]), F[f"mask_{tk}"]
    rps, _ = D31.rel_phase(tc, mask)
    pd = D31.phase_distortion(tc, mask)
    X = Q._arm_X(which, inp)
    if arm in ("PD", "PD2"):
        return np.c_[X, pd]
    return np.c_[X, rps, pd, F[f"st_{tk}"], F[f"cc_{tk}"]]


ARMS = ("PD", "PD2", "ALL")
NAMES = {"PD": "PDe", "PD2": "PDe2", "ALL": "ALLe"}


def heads(inp, only=None):
    """D-232's heads, unchanged but for the input (its PD / PD2 / ALL arms, seeds as there)."""
    import d232_phase_input_head as D32
    D32.CACHE, D32.ARMS, D32._X = CACHE, ARMS, _X
    D32.heads(inp, only)


def _all():
    import d232_phase_input_head as D32
    E = {}
    for t in ("H_bi1", "H_bi2"):
        for a in ("A", "A2", "PD", "PD2", "ALL"):
            E[f"{t}_{a}"] = np.load(D32.CACHE / f"head_{t}_{a}.npz")["est"]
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
    E = {k: v for k, v in _all().items() if k.endswith(("PDe", "PDe2", "ALLe"))}
    H = {k: D8._shape(v) for k, v in E.items()}
    ok = {k: np.all(np.isfinite(v), 1) for k, v in E.items()}
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    jobs = [(int(i), {k: (v[i] if ok[k][i] else None) for k, v in H.items()})
            for i in np.flatnonzero(me["valid"])[:SMOKE_N] if not (CACHE / "score" / f"{int(i):05d}.json").exists()]
    with ProcessPoolExecutor(int(os.environ.get("D233_SCORE_WORKERS", "24"))) as ex:
        list(ex.map(_score_one, jobs, chunksize=4))
    print(f"score: {len(jobs)} clips", flush=True)


def report():
    import json
    import d225_hb_pulse_head as R
    import d227_true_area_head as T7
    import d228_unnormalised_head as D8
    import d229_derivative_head as D9
    REP.mkdir(parents=True, exist_ok=True)
    me = P._meta("eval")
    ids = np.flatnonzero(me["valid"])[:SMOKE_N]
    tru = T7._truth("eval")["area"][ids]
    f0t = np.load(R.CACHE / "prep_eval.npz")["f0"][ids]
    F0 = np.load(CACHE / "f0_eval.npz")
    E = {k: v[ids] for k, v in _all().items()}
    ok = np.all([np.all(np.isfinite(v), 1) for v in E.values()], 0)
    tru, f0t = tru[ok], f0t[ok]
    oq_t, mn_t, lv_t = R.oq128(tru), tru.min(1), tru.mean(1)
    cr_t, ca_t = D9.closure(tru)
    lc_t = np.log(cr_t)
    S = {int(i): json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids[ok]}
    H = {}
    lines = [f"D-233: D-232's phase heads with the phase features at each trunk's own f0 estimate. Evaluation clips "
             f"{int(ok.sum())} of {len(ids)}.", ""]
    for tk in TRUNKS:
        e = 1200 * np.log2(F0[f"f0_{tk}"][ids][ok] / f0t)
        lines.append(f"f0 error (trunk {tk}, evaluation): |error| median {np.median(np.abs(e)):.2f} cents, 90 % "
                     f"{np.quantile(np.abs(e), 0.9):.2f}, 99 % {np.quantile(np.abs(e), 0.99):.2f}; beyond 1 % "
                     f"{np.mean(np.abs(e) > 1200 * np.log2(1.01)):.3f}")
    lines += ["", "Against the true area: RMS (median); R^2 of open quotient, minimum / peak, mean level, log peak "
              "closing rate; closing timing error (median, cycles); closing-rate ratio (median); misfit (reported, "
              "estimated-f0 arms)", ""]
    for k, e in E.items():
        C = D8._shape(e[ok])
        r = np.sqrt(np.mean((C - tru) ** 2, 1))
        cr, ca = D9.closure(C)
        oq, lc = R.oq128(C), np.log(np.maximum(cr, 1e-6))
        mis = None
        if k.endswith(("PDe", "PDe2", "ALLe")):
            mis = np.array([S[i][k] if S[i].get(k) is not None else np.nan for i in ids[ok]])
        h = {"rms": float(np.median(r)), "r2_oq": P._r2(oq_t, oq), "r2_min": P._r2(mn_t, C.min(1)),
             "r2_level": P._r2(lv_t, C.mean(1)), "r2_close": P._r2(lc_t, lc),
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
        rng = np.random.default_rng([SEED, tag])
        bs, bo, bc = [], [], []
        for _ in range(N_BOOT):
            j = rng.integers(0, len(d), len(d))
            bs.append(np.median(d[j]))
            bo.append(P._r2(oq_t[j], y["_oq"][j]) - P._r2(oq_t[j], x["_oq"][j]))
            bc.append(P._r2(lc_t[j], y["_lc"][j]) - P._r2(lc_t[j], x["_lc"][j]))
        q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
        return {"rms": float(np.median(d)), "ci_rms": q(bs), "oq": y["r2_oq"] - x["r2_oq"], "ci_oq": q(bo),
                "close": y["r2_close"] - x["r2_close"], "ci_close": q(bc), "rms_worse": y["rms"] - x["rms"]}

    PR, rd = {}, {"survives": {}, "kept": {}}
    for t_i, t in enumerate(("H_bi1", "H_bi2")):
        fl = paired(f"{t}_A", f"{t}_A2", 10 * t_i)
        fle = paired(f"{t}_PDe", f"{t}_PDe2", 10 * t_i + 1)
        PR[f"{t}: A2 vs A (D-232's floor)"], PR[f"{t}: PDe2 vs PDe (floor)"] = fl, fle
        thr_r, thr_o = max(D_RMS, 2 * abs(fl["rms"])), max(D_OQ, 2 * abs(fl["oq"]))
        thr_k = max(D_RMS, 2 * abs(fle["rms"]))
        for arm, ref in (("PDe", "PD"), ("ALLe", "ALL")):
            p = paired(f"{t}_A", f"{t}_{arm}", 10 * t_i + 2 + (arm == "ALLe"))
            on = [m for m, thr in (("rms", thr_r), ("oq", thr_o)) if p[m] >= thr and p[f"ci_{m}"][0] > 0]
            p.update({"thr_rms": thr_r, "thr_oq": thr_o, "passes_on": on,
                      "helps": bool(on) and p["rms_worse"] <= D_RMS and p["close"] >= -D_CLOSE})
            PR[f"{t}: {arm} vs A (survives)"] = p
            k = paired(f"{t}_{ref}", f"{t}_{arm}", 10 * t_i + 4 + (arm == "ALLe"))
            k.update({"thr_rms": thr_k, "kept": bool(-k["rms"] <= thr_k and k["oq"] >= -D_OQ)})
            PR[f"{t}: {arm} vs {ref} (kept)"] = k
            g_true = paired(f"{t}_A", f"{t}_{ref}", 10 * t_i + 6 + (arm == "ALLe"))
            PR[f"{t}: {arm} share of {ref}'s gain (reported)"] = {
                "rms": p["rms"] / g_true["rms"] if g_true["rms"] else float("nan"),
                "oq": p["oq"] / g_true["oq"] if g_true["oq"] else float("nan")}
            rd["survives"].setdefault(arm, []).append(p["helps"])
            rd["kept"].setdefault(arm, []).append(k["kept"])
        e = np.abs(1200 * np.log2(F0[f"f0_{t.split('_')[1]}"][ids][ok] / f0t))
        dd = H[f"{t}_PDe"]["_r"] - H[f"{t}_PD"]["_r"]
        edges = np.quantile(e, [1 / 3, 2 / 3])
        b = np.digitize(e, edges)
        PR[f"{t}: PDe - PD RMS by f0-error tercile (reported)"] = {
            "edges_cents": [float(x) for x in edges], "median_change": [float(np.median(dd[b == j])) for j in range(3)]}
    rd = {s: {a: all(v) for a, v in d.items()} for s, d in rd.items()}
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
    lines += ["", "READING (registered; both H seeds)"]
    lines += [f"  {s} {a}: {v}" for s, d in rd.items() for a, v in d.items()]
    for h in H.values():
        h.pop("_r"), h.pop("_oq"), h.pop("_lc")
    (REP / "d233.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d233.json").write_text(json.dumps({"heads": H, "paired": PR, "reading": rd}, indent=1, default=float),
                                   encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        heads(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        {"f0": f0_pass, "feats": feats, "score": score, "report": report}[cmd]()
