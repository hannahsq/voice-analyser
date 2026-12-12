r"""D-236: do the phase input and the harmonic-balance loss hold up when f0 moves? D-223's evaluation draws rendered with
vibrato, a slow drift and a fast glide; (A) D-235's ALLs heads (and D-232's A heads), trained on stationary clips, on
the four phase sets read on a phase track from each trunk's per-frame f0; (B) harmonic balance per 4-period frame
against the moving audio. Each moving clip is paired with its stationary twin. See decisions.md D-236.

    python d236_moving_f0.py render    (CPU pool: the moving renders, audio and the true per-sample f0)
    python d236_moving_f0.py f0        (GPU: each B+I trunk over the moving clips; per-frame f0, voicing, clip-mean H)
    python d236_moving_f0.py feats     (CPU pool: the four sets on each trunk's phase track, and on its clip median)
    python d236_moving_f0.py hb        (CPU pool: harmonic balance per frame, moving clips and twins)
    python d236_moving_f0.py heads INPUT ARM   (CPU: D-232's / D-235's head retrained exactly (checked against the
                                                cached estimates) and applied to the moving clips; INPUT H_bi1 or
                                                H_bi2, ARM A, ALL or ALL2)
    python d236_moving_f0.py report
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

CACHE = Path(os.environ.get("D236_CACHE", ROOT / "cache/d236"))
REP = Path(os.environ.get("D236_REP", ROOT / "reports/analysis/d236"))
WORKERS = int(os.environ.get("D236_WORKERS", "16"))
HB_WORKERS = int(os.environ.get("D236_HB_WORKERS", "12"))
SMOKE_N = int(os.environ["D236_SMOKE_N"]) if "D236_SMOKE_N" in os.environ else None
SEED = 236
KINDS = ("vibrato", "drift", "fast")
TRUNKS = ("bi1", "bi2")
NPER = 4
HB_HOP = 4
N_BOOT = 1000
D_RMS, D_OQ, HB_BAR = 0.005, 0.05, 0.3
SLEW_BANDS = ((0, 5), (5, 15), (15, 30), (30, 1e9))


def _ids():
    return [int(i) for i in np.flatnonzero(P._meta("eval")["valid"])][:SMOKE_N]


# ---------------------------------------------------------------- contours and renders

def contour(kind, i, n_ctrl, ctrl_s, f0):
    """The registered contours, seeded per clip and kind: control-rate f0 and the contour's parameters (peak slew in
    semitones/s)."""
    rng = np.random.default_rng([SEED, i, KINDS.index(kind)])
    t = np.arange(n_ctrl) * ctrl_s
    if kind == "vibrato":
        rate, ext, ph = rng.uniform(4.5, 6.5), rng.uniform(25.0, 100.0), rng.uniform(0, 2 * np.pi)
        c = ext * np.sin(2 * np.pi * rate * t + ph)
        par = {"rate": rate, "extent_cents": ext, "peak_slew": ext * 2 * np.pi * rate / 100}
    elif kind == "drift":
        tot, sgn = rng.uniform(1.0, 4.0), rng.choice([-1, 1])
        c = 100.0 * tot * (t / t[-1] - 0.5) * sgn
        par = {"semitones": tot * sgn, "peak_slew": tot / t[-1]}
    else:
        d = rng.uniform(1.0, 7.0)
        up = bool(rng.random() < 0.5)
        vmax = 10.8 + 5.6 * d if up else 8.9 + 6.2 * d     # Xu & Sun (2002), semitones/s, as peak slew
        v = rng.uniform(0.3, 1.0) * vmax
        T = np.pi * d / (2 * v)
        tc = 0.5 * (P.MEAS[0] + P.MEAS[1]) + rng.uniform(-0.1, 0.1)
        s_ = np.clip((t - (tc - T / 2)) / T, 0.0, 1.0)
        c = 100.0 * d * ((1 - np.cos(np.pi * s_)) / 2 - 0.5) * (1 if up else -1)
        par = {"semitones": d * (1 if up else -1), "peak_slew": v, "duration": T, "centre": tc}
    return f0 * 2 ** (c / 1200), par


def _render_one(args):
    from voice_analyser_synth.synth.voice import CTRL
    from d236_feas_render import make_clip_moving
    kind, i = args
    out = CACHE / "clips" / kind / f"{i:05d}.npz"
    if out.exists():
        return
    d9 = P._d9(P.SETS["eval"][0])
    d = d9._draw(i)
    n = int(d9.DUR * d9.FS)
    f0c, par = contour(kind, i, n // CTRL + 1, CTRL / d9.FS, d["f0"])
    _, y, _, _, f0s = make_clip_moving(d9, d, f0c)
    np.savez(out, audio=np.asarray(y, np.float32), f0=np.asarray(f0s, float)[:n], **par)


def render():
    from concurrent.futures import ProcessPoolExecutor
    for kind in KINDS:
        (CACHE / "clips" / kind).mkdir(parents=True, exist_ok=True)
    jobs = [(k, i) for k in KINDS for i in _ids()]
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        list(ex.map(_render_one, jobs, chunksize=16))
    print(f"render: {len(jobs)} clips ({time.time() - t0:.0f} s)", flush=True)


def _clip(kind, i):
    z = np.load(CACHE / "clips" / kind / f"{i:05d}.npz")
    return z["audio"].astype(np.float64), z["f0"], {k: float(z[k]) for k in z.files if k not in ("audio", "f0")}


# ---------------------------------------------------------------- trunk pass (GPU)

def f0_pass():
    """As D-233's pass: the same fade and frames; keeps per-frame f0, voicing and sonorance, the clip median f0 over
    D-224's frames (voiced and sonorant, inside D-223's inversion window) and their mean h (H)."""
    import torch
    d203 = P._d203()
    from vocal_analysis.device import DeviceConfig, setup_device
    dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
    nf_ = int(P.FADE * P.FS)
    fade = 0.5 - 0.5 * np.cos(np.pi * np.arange(nf_) / nf_)
    lo, hi = int(P.WIN[0] * 100), int(P.WIN[1] * 100)
    n = P.SETS["eval"][1]
    ids = _ids()
    for kind in KINDS:
        out = CACHE / f"trunk_{kind}.npz"
        if out.exists():
            continue
        R = {}
        for tk in TRUNKS:
            m = d203.V31(P.CKPT[tk], dev)
            t0 = time.time()
            F = V = S = None
            med, h = np.full(n, np.nan), np.full((n, 128), np.nan, np.float32)
            for j in ids:
                x, _, _ = _clip(kind, j)
                x[:nf_] *= fade
                x[-nf_:] *= fade[::-1]
                r = m.file(x.astype(np.float32))
                if F is None:
                    nfr = len(r["f0"])
                    F, V, S = (np.full((n, nfr), np.nan, np.float32) for _ in range(3))
                F[j], V[j], S[j] = r["f0"], r["voiced_p"], r["sonorant_p"]
                ok = (r["voiced_p"] > 0.5) & (r["sonorant_p"] > 0.5) & (r["f0"] > 0)
                ok[:lo] = False
                ok[hi:] = False
                if ok.any():
                    med[j] = np.median(np.asarray(r["f0"])[ok])
                    h[j] = r["h"][ok].mean(0)
            del m
            torch.cuda.empty_cache()
            print(f"{kind} {tk}: {int(np.isfinite(med).sum())} clips with frames ({time.time() - t0:.0f} s)", flush=True)
            R.update({f"f0_{tk}": F, f"voiced_{tk}": V, f"sonorant_{tk}": S, f"med_{tk}": med, f"h_{tk}": h})
        np.savez(out, **R)


def track(f0_frames, voiced, n):
    """The trunk's per-sample f0: log f0 interpolated between its voiced frames (held beyond the ends)."""
    from vocal_analysis.features.vqt import HOP
    f = np.asarray(f0_frames, float)
    ok = (np.asarray(voiced) > 0.5) & (f > 0)
    if ok.sum() < 2:
        return None
    tf = np.arange(len(f)) * HOP
    return np.exp(np.interp(np.arange(n), tf[ok], np.log(f[ok])))


# ---------------------------------------------------------------- features (CPU)

def _feat_one(args):
    import d225_hb_pulse_head as R
    import d234_short_frames as D34
    import d235_all_short_frames as D35
    import d236_phase_track as PF
    kind, i, f0f, vo, med, lag = args
    y, _, _ = _clip(kind, i)
    out = {}
    ft = track(f0f, vo, len(y))
    if ft is not None:
        s = PF.all_sets(y, ft, R.KH, lag)
        out.update({"rps": s["RPS"], "pd": s["PD"], "st": s["ST"], "cc": s["CC"]})
    if np.isfinite(med):
        r, st, cc = D35.clip_short(y, med, R.KH, lag)
        out.update({"rpsm": r, "pdm": D34.pd_short(y, med, R.KH), "stm": st, "ccm": cc})
    return i, out


def feats():
    from concurrent.futures import ProcessPoolExecutor
    import d225_hb_pulse_head as R
    import d231_phase_feature_probe as D31
    lag = float(np.load(D31.CACHE / "feat_train.npz")["lag"])
    n = P.SETS["eval"][1]
    dims = {"rps": 2 * R.KH, "pd": 2 * (R.KH - 1), "st": D31.NST * (1 + 2 * D31.NB), "cc": D31.NCC + D31.NSEG + 1}
    for kind in KINDS:
        out = CACHE / f"feat_{kind}.npz"
        if out.exists():
            continue
        T = np.load(CACHE / f"trunk_{kind}.npz")
        res = {}
        for tk in TRUNKS:
            arr = {f"{s}{m}_{tk}": np.full((n, dm), np.nan) for s, dm in dims.items() for m in ("", "m")}
            jobs = [(kind, i, T[f"f0_{tk}"][i], T[f"voiced_{tk}"][i], float(T[f"med_{tk}"][i]), lag) for i in _ids()]
            t0 = time.time()
            with ProcessPoolExecutor(WORKERS) as ex:
                for i, o in ex.map(_feat_one, jobs, chunksize=8):
                    for k, v in o.items():
                        if v is not None:
                            arr[f"{k}_{tk}"][i] = v
            js = [j[1] for j in jobs]
            print(f"{kind} {tk}: {len(jobs)} clips ({time.time() - t0:.0f} s); missing (track / median): " + ", ".join(
                f"{s} {int((~np.isfinite(arr[f'{s}_{tk}'][js, 0])).sum())} / "
                f"{int((~np.isfinite(arr[f'{s}m_{tk}'][js, 0])).sum())}" for s in dims), flush=True)
            res.update(arr)
        np.savez(out, **res)


# ---------------------------------------------------------------- (B) harmonic balance per frame (CPU)

def _hb_one(i):
    import torch
    import d225_hb_pulse_head as R
    import d236_feas_hb as HB
    import d236_phase_track as PF
    torch.set_num_threads(1)
    HB.HANN = True
    out = CACHE / "hb" / f"{i:05d}.npz"
    if out.exists():
        return
    d9 = P._d9(P.SETS["eval"][0])
    d = d9._draw(i)
    a, y0, resp, g, _ = d9.make_clip(d)
    n = len(y0)
    sl = slice(int(P.WIN[0] * P.FS), int(P.WIN[1] * P.FS))
    cyw = P.resample(P.cycle(np.asarray(a, float)[sl], d["f0"]))
    res = {}
    for kind, y, f0s in [("stationary", np.asarray(y0, float), np.full(n, d["f0"]))] + \
                        [(k,) + _clip(k, i)[:2] for k in KINDS]:
        fr = HB.frames(y, np.zeros(n), f0s, P, PF, R.KH, hop=HB_HOP)
        m, ok = HB.hb_misfit([(f, db, cyw) for f, db, _, _ in fr], resp, g, P, R.KH, R.M)
        res.update({f"{kind}_m": m, f"{kind}_ok": ok, f"{kind}_slew": np.array([q[3] for q in fr]),
                    f"{kind}_f0": np.array([q[0] for q in fr])})
    np.savez(out, **res)


def hb():
    from concurrent.futures import ProcessPoolExecutor
    (CACHE / "hb").mkdir(parents=True, exist_ok=True)
    ids = _ids()
    t0 = time.time()
    with ProcessPoolExecutor(HB_WORKERS) as ex:
        list(ex.map(_hb_one, ids, chunksize=4))
    print(f"hb: {len(ids)} clips ({time.time() - t0:.0f} s)", flush=True)


# ---------------------------------------------------------------- heads (CPU)

def _inputs(inp, arm, kind=None, median=False):
    """The head's evaluation input: stationary (kind None, D-232's / D-235's) or on a moving contour (H from this
    pass; ALL's sets on the trunk's phase track, or on its clip median)."""
    import d224_pulse_sources as Q
    import d235_all_short_frames as D35
    if kind is None:
        return Q._arm_X("eval", inp) if arm == "A" else D35._X("eval", inp, "ALL")
    tk = inp.split("_")[1]
    H = np.load(CACHE / f"trunk_{kind}.npz")[f"h_{tk}"].astype(float)
    if arm == "A":
        return H
    F = np.load(CACHE / f"feat_{kind}.npz")
    m = "m" if median else ""
    return np.c_[H, F[f"rps{m}_{tk}"], F[f"pd{m}_{tk}"], F[f"st{m}_{tk}"], F[f"cc{m}_{tk}"]]


def heads(inp, arm):
    """D-232's head training (`d232_phase_input_head.heads`), unchanged, for D-232's A (arm A) and D-235's ALLs (ALL;
    ALL2 with the second initialisation seed). The saved heads kept only their estimates, so the head is retrained;
    its stationary estimates are checked against the cached ones (identical training gives identical estimates)."""
    import torch
    import d224_pulse_sources as Q
    import d225_hb_pulse_head as R
    import d227_true_area_head as T7
    import d232_phase_input_head as D32
    import d235_all_short_frames as D35
    torch.set_num_threads(D32.THREADS)
    outp = CACHE / f"head_{inp}_{arm}.npz"
    if outp.exists():
        return
    mt, me = P._meta("train"), P._meta("eval")
    Tt = T7._truth("train")["area"]
    ok_t = mt["valid"] & np.all(np.isfinite(Q._arm_X("train", inp)), 1) & np.all(np.isfinite(Tt), 1)
    ok_e = me["valid"] & np.all(np.isfinite(Q._arm_X("eval", inp)), 1)
    tr, va = Q._split(ok_t)
    t_mean = np.nanmean(Tt[tr], 0)
    _, _, Vt = np.linalg.svd(Tt[tr] - t_mean, full_matrices=False)
    V = torch.from_numpy(np.ascontiguousarray(Vt[:D32.NPC]))
    M0 = torch.from_numpy(t_mean)
    TT = torch.from_numpy(np.nan_to_num(Tt))
    Xt = Q._arm_X("train", inp) if arm == "A" else D35._X("train", inp, "ALL")
    mx, sx = Q._std(Xt[tr])
    XT = torch.from_numpy(np.nan_to_num((Xt - mx) / sx).astype(np.float64))

    def prep(X, ok):
        return torch.from_numpy(np.nan_to_num((np.where(ok[:, None], X, 0) - mx) / sx).astype(np.float64))
    torch.manual_seed(R.SEED + 1 if arm == "ALL2" else R.SEED)
    net = torch.nn.Sequential(torch.nn.Linear(XT.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, D32.NPC)).double()
    with torch.no_grad():
        net[-1].weight.mul_(0.1)
        net[-1].bias.zero_()
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)

    def batch_loss(b):
        return (M0 + net(XT[b]) @ V - TT[b]).abs().mean(1).mean()
    best, state, wait, log = np.inf, None, 0, []
    rng = np.random.default_rng([R.SEED, R.LOSSES.index("L")])
    for ep in range(D32.MAX_EPOCHS):
        t0 = time.time()
        net.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), R.BATCH):
            loss = batch_loss(perm[s:s + R.BATCH])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = sum(float(batch_loss(va[s:s + R.BATCH])) * len(va[s:s + R.BATCH])
                    for s in range(0, len(va), R.BATCH)) / len(va)
        log.append(v)
        print(f"  {inp} {arm} epoch {ep + 1}: held {v:.6f}, {time.time() - t0:.1f} s", flush=True)
        if not np.isfinite(best) or v < best - 1e-4 * abs(best):
            best, wait = v, 0
            state = {k: x.detach().clone() for k, x in net.state_dict().items()}
        else:
            wait += 1
            if wait >= R.PATIENCE:
                break
    net.load_state_dict(state)
    net.eval()
    out = {}
    with torch.no_grad():
        est = (M0 + net(prep(_inputs(inp, arm), ok_e)) @ V).numpy()
        est[~ok_e] = np.nan
        out["est_stationary"] = est
        for kind in KINDS:
            for med in ((False, True) if arm != "A" else (False,)):
                X = _inputs(inp, arm, kind, med)
                ok = me["valid"] & np.all(np.isfinite(X[:, :128]), 1)
                e = (M0 + net(prep(X, ok)) @ V).numpy()
                e[~ok] = np.nan
                out[f"est_{kind}{'_median' if med else ''}"] = e
    cached = {"A": D32.CACHE / f"head_{inp}_A.npz", "ALL": D35.CACHE / f"head_{inp}_ALL.npz",
              "ALL2": D35.CACHE / f"head_{inp}_ALL2.npz"}[arm]
    c = np.load(cached)["est"]
    fin = np.isfinite(c[:, 0]) & np.isfinite(est[:, 0])
    diff = float(np.max(np.abs(c[fin] - est[fin]))) if fin.any() else float("nan")
    np.savez(outp, epochs=len(log), best=best, cached_max_diff=diff, **out)
    print(f"head {inp} {arm}: {len(log)} epochs, best held {best:.6f}; stationary estimates against the cached ones: "
          f"max |difference| {diff:.2e}", flush=True)


# ---------------------------------------------------------------- report

def _boot_med(x, rng):
    b = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(N_BOOT)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def report():
    import d225_hb_pulse_head as R
    import d227_true_area_head as T7
    import d228_unnormalised_head as D8
    import d229_derivative_head as D9
    from vocal_analysis.features.vqt import HOP
    REP.mkdir(parents=True, exist_ok=True)
    me = P._meta("eval")
    ids = np.array(_ids())
    tru_all = T7._truth("eval")["area"]
    E, checks = {}, {}
    for tk in TRUNKS:
        for arm, nm in (("A", "A"), ("ALL", "ALLs"), ("ALL2", "ALLs2")):
            z = np.load(CACHE / f"head_H_{tk}_{arm}.npz")
            checks[f"H_{tk}_{arm}"] = float(z["cached_max_diff"])
            E[f"{tk}_stationary_{nm}"] = z["est_stationary"]
            for kind in KINDS:
                E[f"{tk}_{kind}_{nm}"] = z[f"est_{kind}"]
                if arm != "A":
                    E[f"{tk}_{kind}_{nm}_median"] = z[f"est_{kind}_median"]
    ok = np.all([np.all(np.isfinite(v[ids]), 1) for v in E.values()], 0) & np.all(np.isfinite(tru_all[ids]), 1)
    cl = ids[ok]
    tru = tru_all[cl]
    oq_t = R.oq128(tru)
    cr_t, ca_t = D9.closure(tru)
    lc_t = np.log(cr_t)
    lines = [f"D-236: moving f0 (vibrato, drift, fast glide) on D-223's evaluation draws, against their stationary twins. "
             f"Evaluation clips {len(cl)} of {len(ids)} (every head finite on every contour).", "",
             "Retrained heads against the cached stationary estimates (max |difference|): "
             + ", ".join(f"{k} {v:.1e}" for k, v in checks.items()), ""]
    # contour parameters and the trunk's f0 error by slew
    par = {k: {} for k in KINDS}
    f0e = {k: {tk: [] for tk in TRUNKS} for k in KINDS}
    slw = {k: [] for k in KINDS}
    for kind in KINDS:
        T = np.load(CACHE / f"trunk_{kind}.npz")
        for i in cl:
            _, f0s, p = _clip(kind, int(i))
            for a, b in p.items():
                par[kind].setdefault(a, []).append(b)
            sl_ = 12 * np.abs(np.gradient(np.log2(f0s))) * P.FS
            fr = T["f0_bi1"][i]
            tf = np.arange(len(fr)) * HOP
            w = (tf >= P.MEAS[0] * P.FS) & (tf < P.MEAS[1] * P.FS)
            slw[kind].append(sl_[np.minimum(tf[w], len(f0s) - 1)])
            for tk in TRUNKS:
                f, v = T[f"f0_{tk}"][i][w], T[f"voiced_{tk}"][i][w]
                e = np.where((v > 0.5) & (f > 0), np.abs(1200 * np.log2(np.maximum(f, 1e-9) / f0s[np.minimum(tf[w], len(f0s) - 1)])), np.nan)
                f0e[kind][tk].append(e)
    lines.append("Contours (median [min, max]): " + "; ".join(
        f"{k}: " + ", ".join(f"{a} {np.median(b):.2f} [{np.min(b):.2f}, {np.max(b):.2f}]" for a, b in par[k].items())
        for k in KINDS))
    F0E = {}
    for kind in KINDS:
        sw = np.concatenate(slw[kind])
        for tk in TRUNKS:
            e = np.concatenate(f0e[kind][tk])
            row = {"unvoiced_share": float(np.mean(~np.isfinite(e)))}
            for lo, hi in SLEW_BANDS:
                s = (sw >= lo) & (sw < hi) & np.isfinite(e)
                if s.sum() >= 50:
                    row[f"{lo}-{hi:g}"] = {"n": int(s.sum()), "median": float(np.median(e[s])),
                                           "p90": float(np.quantile(e[s], 0.9))}
            F0E[f"{kind} {tk}"] = row
    lines.append("Trunk per-frame f0 error (cents, voiced frames in the measurement window) by true slew (semitones/s):")
    for k, row in F0E.items():
        lines.append(f"  {k}: unvoiced {row['unvoiced_share']:.3f}; " + "; ".join(
            f"{b} n {v['n']} median {v['median']:.1f} 90 % {v['p90']:.1f}" for b, v in row.items() if b != "unvoiced_share"))
    lines += ["", "(A) Against the true area (the twin's): RMS (median); R^2 of open quotient, minimum / peak, mean level, "
              "log peak closing rate; closing timing error (median, cycles); closing-rate ratio (median)", ""]
    H = {}
    for k, e in E.items():
        C = D8._shape(e[cl])
        r = np.sqrt(np.mean((C - tru) ** 2, 1))
        cr, ca = D9.closure(C)
        oq, lc = R.oq128(C), np.log(np.maximum(cr, 1e-6))
        h = {"rms": float(np.median(r)), "r2_oq": P._r2(oq_t, oq), "r2_min": P._r2(tru.min(1), C.min(1)),
             "r2_level": P._r2(tru.mean(1), C.mean(1)), "r2_close": P._r2(lc_t, lc),
             "close_timing": float(np.median(np.abs((ca - ca_t + 0.5) % 1 - 0.5))),
             "close_ratio": float(np.median(cr / cr_t)), "_r": r, "_oq": oq, "_lc": lc}
        H[k] = h
        lines.append(f"{k}: RMS {h['rms']:.4f}; R^2 OQ {h['r2_oq']:.3f}, min {h['r2_min']:.3f}, level "
                     f"{h['r2_level']:.3f}, closing rate {h['r2_close']:.3f}; timing {h['close_timing']:.3f}; rate "
                     f"ratio {h['close_ratio']:.2f}")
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
                "close": y["r2_close"] - x["r2_close"], "ci_close": q(bc)}

    PR, rdA = {}, {}
    for t_i, tk in enumerate(TRUNKS):
        for k_i, kind in enumerate(KINDS):
            tag = 100 * t_i + 10 * k_i
            fl = paired(f"{tk}_{kind}_ALLs", f"{tk}_{kind}_ALLs2", tag)
            PR[f"{tk} {kind}: ALLs2 vs ALLs (floor, moving)"] = fl
            p = paired(f"{tk}_stationary_ALLs", f"{tk}_{kind}_ALLs", tag + 1)
            thr = max(D_RMS, 2 * abs(fl["rms"]))
            p.update({"thr_rms": thr, "holds": bool(-p["rms"] <= thr and p["oq"] >= -D_OQ)})
            PR[f"{tk} {kind}: ALLs moving vs twin (holds)"] = p
            rdA[f"{tk} {kind}"] = p["holds"]
            PR[f"{tk} {kind}: ALLs on the clip median vs twin (reported)"] = paired(
                f"{tk}_stationary_ALLs", f"{tk}_{kind}_ALLs_median", tag + 2)
            PR[f"{tk} {kind}: A moving vs twin (reported)"] = paired(f"{tk}_stationary_A", f"{tk}_{kind}_A", tag + 3)
            if kind == "fast":
                ps = np.array(par["fast"]["peak_slew"])
                dd = H[f"{tk}_stationary_ALLs"]["_r"] - H[f"{tk}_fast_ALLs"]["_r"]
                edges = np.quantile(ps, [1 / 3, 2 / 3])
                b = np.digitize(ps, edges)
                PR[f"{tk} fast: ALLs RMS change (twin - moving) by peak-slew tercile (reported)"] = {
                    "edges_st_per_s": [float(x) for x in edges],
                    "median_change": [float(np.median(dd[b == j])) for j in range(3)]}
    lines.append("Comparisons (RMS: base - test, paired median [95 %]; R^2 OQ and closing rate: test - base [95 %])")
    for k, p in PR.items():
        if "ci_rms" in p:
            s = (f"  {k}: RMS {p['rms']:+.4f} [{p['ci_rms'][0]:+.4f}, {p['ci_rms'][1]:+.4f}]; OQ {p['oq']:+.3f} "
                 f"[{p['ci_oq'][0]:+.3f}, {p['ci_oq'][1]:+.3f}]; close {p['close']:+.3f} [{p['ci_close'][0]:+.3f}, "
                 f"{p['ci_close'][1]:+.3f}]")
            if "holds" in p:
                s += f"; RMS threshold {p['thr_rms']:.4f}; holds {p['holds']}"
        else:
            s = f"  {k}: " + json.dumps(p)
        lines.append(s)
    # (B)
    lines += ["", "(B) Harmonic balance per frame (4 true periods, hop 4; the twin's whole-window true cycle; true glottis "
              "and pressure; Hann-weighted frame harmonics): misfit dB"]
    hbz = {int(i): np.load(CACHE / "hb" / f"{int(i):05d}.npz") for i in cl}
    fam, f0d = me["family"][cl].astype(int), me["f0"][cl]
    f0_edges = np.quantile(f0d, [1 / 3, 2 / 3])
    f0b = np.digitize(f0d, f0_edges)
    rng = np.random.default_rng(SEED)
    HBR, rdB = {}, {}
    med = lambda z, k: float(np.median(z[f"{k}_m"][z[f"{k}_ok"]])) if z[f"{k}_ok"].any() else np.nan
    st_med = np.array([med(hbz[int(i)], "stationary") for i in cl])
    nconv = {k: int(sum((~hbz[int(i)][f"{k}_ok"]).sum() for i in cl)) for k in ("stationary",) + KINDS}
    lines.append(f"  not converged (frames): {nconv}; stationary per-clip median {np.nanmedian(st_med):.3f} dB (90 % "
                 f"{np.nanquantile(st_med, 0.9):.3f})")
    for kind in KINDS:
        mv = np.array([med(hbz[int(i)], kind) for i in cl])
        dd = mv - st_med
        fin = np.isfinite(dd)
        row = {"per_clip_increase_median": float(np.median(dd[fin])), "ci": _boot_med(dd[fin], rng),
               "p90": float(np.quantile(dd[fin], 0.9)), "max": float(dd[fin].max()),
               "by_f0_third": [float(np.median(dd[fin & (f0b == j)])) for j in range(3)],
               "by_family": [float(np.median(dd[fin & (fam == j)])) for j in range(3)], "bands": {}}
        fd = np.concatenate([hbz[int(i)][f"{kind}_m"][hbz[int(i)][f"{kind}_ok"]] - s for i, s in zip(cl, st_med)])
        sw = np.concatenate([hbz[int(i)][f"{kind}_slew"][hbz[int(i)][f"{kind}_ok"]] for i in cl])
        bands_ok = True
        for lo, hi in SLEW_BANDS:
            s = (sw >= lo) & (sw < hi) & np.isfinite(fd)
            if s.sum() >= 50:
                b = {"n": int(s.sum()), "median": float(np.median(fd[s])), "p90": float(np.quantile(fd[s], 0.9))}
                row["bands"][f"{lo}-{hi:g}"] = b
                bands_ok &= b["median"] <= HB_BAR
        row["holds"] = bool(row["per_clip_increase_median"] <= HB_BAR and bands_ok)
        HBR[kind], rdB[kind] = row, row["holds"]
        lines.append(f"  {kind}: per-clip increase median {row['per_clip_increase_median']:+.3f} dB [{row['ci'][0]:+.3f}, "
                     f"{row['ci'][1]:+.3f}], 90 % {row['p90']:+.3f}, max {row['max']:+.3f}; by f0 third "
                     f"{[round(x, 3) for x in row['by_f0_third']]}; by family (rosenberg, lf, chimera) "
                     f"{[round(x, 3) for x in row['by_family']]}; per frame by slew: " + "; ".join(
                         f"{b} n {v['n']} median {v['median']:+.3f} 90 % {v['p90']:+.3f}" for b, v in row["bands"].items())
                     + f"; holds {row['holds']}")
    lines += ["", "READING (registered)"]
    lines += [f"  (A) holds, {k}: {v}" for k, v in rdA.items()]
    lines += [f"  (B) holds, {k}: {v}" for k, v in rdB.items()]
    lines += [f"  (A) holds on every contour, both trunks: {all(rdA.values())}",
              f"  (B) holds on every contour: {all(rdB.values())}"]
    for h in H.values():
        h.pop("_r"), h.pop("_oq"), h.pop("_lc")
    (REP / "d236.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d236.json").write_text(json.dumps({"checks": checks, "f0_error": F0E, "heads": H, "paired": PR, "hb": HBR,
                                               "reading": {"A": rdA, "B": rdB}}, indent=1, default=float),
                                   encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        heads(sys.argv[2], sys.argv[3])
    else:
        {"render": render, "f0": f0_pass, "feats": feats, "hb": hb, "report": report}[cmd]()
