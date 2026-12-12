r"""D-235: do all four phase sets read the pulse at the analyser's f0 once they are framed a few cycles at a time?
D-233's ALLe arm with every set on D-234's short framing (blocks of 4 estimated periods). See decisions.md D-235.

    python d235_all_short_frames.py feats     (CPU pool: short-frame RPS, ST and CC at each trunk's estimate; PD is
                                               D-234's)
    python d235_all_short_frames.py heads INPUT [ARM]   (CPU: D-232's head on H + all four short-frame sets; ARM ALL
                                                          or ALL2, the second initialisation seed; INPUT H_bi1 or
                                                          H_bi2; reported as ALLs, ALLs2)
    python d235_all_short_frames.py score     (CPU pool: re-render at the true pressure and peak; reported)
    python d235_all_short_frames.py report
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
import d231_phase_feature_probe as D31  # noqa: E402

CACHE = Path(os.environ.get("D235_CACHE", ROOT / "cache/d235"))
REP = Path(os.environ.get("D235_REP", ROOT / "reports/analysis/d235"))
D233 = Path(os.environ.get("D233_CACHE", ROOT / "cache/d233"))
D234 = Path(os.environ.get("D234_CACHE", ROOT / "cache/d234"))
WORKERS = int(os.environ.get("D235_WORKERS", "16"))
SMOKE_N = int(os.environ["D235_SMOKE_N"]) if "D235_SMOKE_N" in os.environ else None
TRUNKS = ("bi1", "bi2")
NPER = 4
SEED = 235
N_BOOT = 1000
D_RMS, D_OQ, D_CLOSE = 0.005, 0.05, 0.05
ARMS = ("ALL", "ALL2")
NAMES = {"ALL": "ALLs", "ALL2": "ALLs2"}
FS = P.FS
FRAC = True  # ST's final rotation by the fractional closure (False: D-231's rotation to the nearest frame)


# ---------------------------------------------------------------- short-frame features

def rps_short(y, f0, K, N=NPER):
    """RPS (cos / sin parts, 2 K) from frames of N periods at f0 (rectangular, hop one period, inside D-223's
    measurement window, as D-234's PD); per-frame unit phasors e^{j(phi_k - k phi_1)} averaged; zero above P.FMAX."""
    k = int(min(K, np.floor(P.FMAX / f0)))
    per = FS / f0
    L = int(round(N * per))
    n0, n1 = int(P.MEAS[0] * FS), int(P.MEAS[1] * FS)
    starts = (n0 + np.arange(int((n1 - n0 - L) / per) + 1) * per).astype(int)
    kk = np.arange(1, k + 1)
    z = np.zeros(K, complex)
    for s in starts:
        t = np.arange(s, s + L) / FS
        ph = np.angle(np.exp(-2j * np.pi * np.outer(kk * f0, t)) @ y[s:s + L])
        z[:k] += np.exp(1j * (ph - kk * ph[0]))
    z /= len(starts)
    return np.r_[z.real, z.imag]


def _crossing(tau, E):
    nxt = np.roll(tau, -1)
    cr = np.flatnonzero((tau > 0) & (nxt <= 0))
    if len(cr) == 0:
        return np.nan
    j = cr[np.argmax(E[cr] + np.roll(E, -1)[cr])]
    return ((j + tau[j] / (tau[j] - nxt[j])) / D31.NST) % 1.0


def st_short(y, f0, N=NPER):
    """D-231's ST features with the cycle average taken over blocks of N periods. Each block's closure estimate is
    found as in D-231; the blocks are shifted (circular linear interpolation over the NST frames) by their estimate's
    difference from the blocks' circular mean, averaged, and the average is rotated to the circular mean as D-231
    rotates (to the nearest frame). With the true f0 every block's estimate is the same, and this is D-231's ST.
    Returns the features (NST x (1 + 2 NB)), each block's closure estimate (cycles) and its periods."""
    NST, NB = D31.NST, D31.NB
    T0 = 1 / f0
    hw = T0 / 4
    L = int(np.ceil(hw * FS)) + 1
    ms = D31._periods(f0, 0.5)
    c = ((ms[:, None] + np.arange(NST)[None, :] / NST) * T0).ravel()
    n = np.floor(c * FS).astype(int)[:, None] + np.arange(-L, L + 1)[None, :]
    u = n / FS - c[:, None]
    inside = np.abs(u) < hw
    w = np.where(inside, 0.5 + 0.5 * np.cos(np.pi * u / hw), 0.0)
    dw = np.where(inside, -0.5 * np.pi / hw * np.sin(np.pi * u / hw), 0.0) / FS
    x = y[n]
    e = w * x ** 2
    tau = ((u * e).sum(1) / np.maximum(e.sum(1), 1e-300) / T0).reshape(-1, NST)
    X = np.fft.rfft(x * w, D31.NFFT_ST, axis=1)
    Xd = np.fft.rfft(x * dw, D31.NFFT_ST, axis=1)
    P2 = np.abs(X) ** 2
    dev = -np.imag(Xd * np.conj(X)) / np.maximum(P2, 1e-300) * FS / (2 * np.pi)
    fr = np.fft.rfftfreq(D31.NFFT_ST, 1 / FS)
    band = np.minimum((fr / (FS / 2) * NB).astype(int), NB - 1)
    E = e.sum(1).reshape(-1, NST)
    Eb = np.zeros((len(c), NB))
    Db = np.zeros((len(c), NB))
    for b in range(NB):
        s = band == b
        Eb[:, b] = P2[:, s].sum(1)
        Db[:, b] = (P2[:, s] * dev[:, s]).sum(1)
    Eb, Db = Eb.reshape(-1, NST, NB), Db.reshape(-1, NST, NB)
    F, gs, blocks = [], [], []
    for b0 in range(0, len(ms) - N + 1, N):
        sl = slice(b0, b0 + N)
        t_b, E_b, Eb_b = tau[sl].mean(0), E[sl].mean(0), Eb[sl].sum(0)
        Db_b = Db[sl].sum(0) / np.maximum(Eb_b, 1e-300)
        lE = np.log(np.maximum(Eb_b, 1e-300))
        lE -= lE.mean()
        g = _crossing(t_b, E_b)
        gs.append(g)
        blocks.append(ms[sl])
        if np.isfinite(g):
            F.append(np.c_[t_b, Db_b, lE])
    gs = np.array(gs)
    if not F:
        return None, gs, blocks
    gf = gs[np.isfinite(gs)]
    gm = (np.angle(np.mean(np.exp(2j * np.pi * gf))) / (2 * np.pi)) % 1.0
    j = np.arange(NST)
    A = np.zeros_like(F[0])
    for Fb, g in zip(F, gf):
        d = ((g - gm + 0.5) % 1.0 - 0.5) * NST
        A += np.stack([np.interp(j + d, np.arange(NST + 1), np.r_[Fb[:, q], Fb[0, q]], period=NST)
                       for q in range(Fb.shape[1])], 1)
    A /= len(F)
    if FRAC:
        A = np.stack([np.interp(j + gm * NST, np.arange(NST + 1), np.r_[A[:, q], A[0, q]], period=NST)
                      for q in range(A.shape[1])], 1)
        return A.ravel(), gs, blocks
    return np.roll(A, -int(np.round(gm * NST)) % NST, axis=0).ravel(), gs, blocks


def cc_short(y, f0, gs, blocks, lag):
    """D-231's CC on its NCL closures nearest the window's middle, each placed at its own block's closure estimate
    (the nearest block with one) less D-231's lag."""
    T0 = 1 / f0
    ok = np.flatnonzero(np.isfinite(gs))
    if len(ok) == 0:
        return None
    ctr = np.array([b.mean() for b in blocks])
    ms = D31._periods(f0, 1.0)
    mid = 0.5 * (P.MEAS[0] + P.MEAS[1]) * f0
    ms = ms[np.argsort(np.abs(ms - mid))][:D31.NCL]
    n = int(round(2 * T0 * FS))
    w = np.blackman(n)
    co, sg, ex = [], [], []
    for m in ms:
        g = (gs[ok[np.argmin(np.abs(ctr[ok] - m))]] - lag) % 1.0
        n0 = int(round(((m + g) * T0 - T0) * FS))
        xa, cc = D31.cc_split(w * y[n0:n0 + n])
        seg = np.interp(np.linspace(0, n // 2, D31.NSEG, endpoint=False), np.arange(n), xa[:n])
        seg = seg / max(np.abs(seg).max(), 1e-300)
        p = seg ** 2 / max((seg ** 2).sum(), 1e-300)
        co.append(cc[::-1][:D31.NCC])
        sg.append(seg)
        ex.append(1 - (p * np.arange(D31.NSEG)).sum() / D31.NSEG)
    return np.r_[np.mean(co, 0), np.mean(sg, 0), np.mean(ex)]


def clip_short(y, f0, K, lag):
    st, gs, blocks = st_short(y, f0)
    return rps_short(y, f0, K), st, cc_short(y, f0, gs, blocks, lag)


# ---------------------------------------------------------------- features, heads, scoring

def _clip(args):
    import d225_hb_pulse_head as R
    which, i, f0, lag = args
    y = np.load(P.CACHE / which / f"{i:05d}.npz")["audio"].astype(np.float64)
    return (i,) + clip_short(y, f0, R.KH, lag)


def feats():
    from concurrent.futures import ProcessPoolExecutor
    import d225_hb_pulse_head as R
    CACHE.mkdir(parents=True, exist_ok=True)
    lag = float(np.load(D31.CACHE / "feat_train.npz")["lag"])
    for which in P.SETS:
        out = CACHE / f"feat_{which}.npz"
        if out.exists():
            continue
        F0 = dict(np.load(D233 / f"f0_{which}.npz"))
        F0["f0_true"] = np.load(R.CACHE / f"prep_{which}.npz")["f0"]
        n = P.SETS[which][1]
        res = {}
        for tk in TRUNKS + (("true",) if which == "eval" else ()):     # the true f0: reported feature distances
            f0e = np.where(P._meta(which)["valid"], F0[f"f0_{tk}"], np.nan)
            ids = np.flatnonzero(np.isfinite(f0e))[:SMOKE_N]
            rps = np.full((n, 2 * R.KH), np.nan)
            st = np.full((n, D31.NST * (1 + 2 * D31.NB)), np.nan)
            cc = np.full((n, D31.NCC + D31.NSEG + 1), np.nan)
            t0 = time.time()
            with ProcessPoolExecutor(WORKERS) as ex:
                for i, r, s, c in ex.map(_clip, [(which, int(i), float(f0e[i]), lag) for i in ids], chunksize=8):
                    rps[i] = r
                    if s is not None:
                        st[i] = s
                    if c is not None:
                        cc[i] = c
            print(f"{which} {tk}: {len(ids)} clips ({time.time() - t0:.0f} s); ST and CC missing on "
                  f"{int((~np.isfinite(st[ids, 0])).sum())} / {int((~np.isfinite(cc[ids, 0])).sum())}", flush=True)
            res.update({f"rps_{tk}": rps, f"st_{tk}": st, f"cc_{tk}": cc})
        np.savez(out, lag=lag, **res)


def _X(which, inp, arm):
    """D-232's ALL input (RPS, PD, ST, CC) with every set on the short framing at this trunk's estimated f0."""
    tk = inp.split("_")[1]
    F = np.load(CACHE / f"feat_{which}.npz")
    pd = np.load(D234 / f"feat_{which}.npz")[f"pds_{tk}"]
    return np.c_[Q._arm_X(which, inp), F[f"rps_{tk}"], pd, F[f"st_{tk}"], F[f"cc_{tk}"]]


def heads(inp, only=None):
    """D-232's heads, unchanged but for the input. ALL2 is ALL with the second initialisation seed (R.SEED + 1 for the
    network's initialisation only, as D-232's A2 and PD2)."""
    import torch
    import d232_phase_input_head as D32
    D32.CACHE, D32.ARMS, D32._X = CACHE, ARMS, _X
    for arm in ARMS:
        if only and arm != only:
            continue
        seed = torch.manual_seed
        if arm == "ALL2":
            torch.manual_seed = lambda s: seed(s + 1)
        try:
            D32.heads(inp, arm)
        finally:
            torch.manual_seed = seed


def _all():
    import d232_phase_input_head as D32
    E = {}
    for t in ("H_bi1", "H_bi2"):
        for a in ("A", "A2", "ALL"):
            E[f"{t}_{a}"] = np.load(D32.CACHE / f"head_{t}_{a}.npz")["est"]
        E[f"{t}_ALLe"] = np.load(D233 / f"head_{t}_ALL.npz")["est"]
        E[f"{t}_PDs"] = np.load(D234 / f"head_{t}_PD.npz")["est"]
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
    E = {k: v for k, v in _all().items() if k.endswith(("ALLs", "ALLs2"))}
    H = {k: D8._shape(v) for k, v in E.items()}
    ok = {k: np.all(np.isfinite(v), 1) for k, v in E.items()}
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    jobs = [(int(i), {k: (v[i] if ok[k][i] else None) for k, v in H.items()})
            for i in np.flatnonzero(me["valid"])[:SMOKE_N] if not (CACHE / "score" / f"{int(i):05d}.json").exists()]
    with ProcessPoolExecutor(int(os.environ.get("D235_SCORE_WORKERS", "24"))) as ex:
        list(ex.map(_score_one, jobs, chunksize=4))
    print(f"score: {len(jobs)} clips", flush=True)


def _feature_distances(ids):
    """Per set (standardised by its long-window, true-f0 spread over these clips): the median distance of the long
    window (D-233) and the short framing at each trunk's estimate from the long window at the true f0 (D-231), and of
    the short framing at the estimate from the short framing at the true f0."""
    import d225_hb_pulse_head as R
    D = np.load(R.CACHE / "prep_eval.npz")
    tc = np.nan_to_num(np.load(ROOT / "cache/d226/tgtc_eval.npy"))
    L = np.load(D31.CACHE / "feat_eval.npz")
    E33, E35 = np.load(D233 / "feat_eval.npz"), np.load(CACHE / "feat_eval.npz")
    true = {"RPS": D31.rel_phase(tc, np.nan_to_num(D["mask"]))[0], "ST": L["st"], "CC": L["cc"]}
    out = {}
    rng = np.random.default_rng(SEED)
    for s, ref in true.items():
        out[s] = {}
        for tk in TRUNKS:
            lon = {"RPS": D31.rel_phase(np.nan_to_num(E33[f"tc_{tk}"]), E33[f"mask_{tk}"])[0],
                   "ST": E33[f"st_{tk}"], "CC": E33[f"cc_{tk}"]}[s]
            sho, sht = E35[f"{s.lower()}_{tk}"], E35[f"{s.lower()}_true"]
            ok = np.all([np.all(np.isfinite(a[ids]), 1) for a in (ref, lon, sho, sht)], 0)
            r, lo, sh, st = ref[ids][ok], lon[ids][ok], sho[ids][ok], sht[ids][ok]
            mu, sd = r.mean(0), r.std(0)
            sd[sd < 1e-9] = np.inf
            z = lambda a: (a - mu) / sd
            d = lambda a, b: float(np.median(np.sqrt(np.mean((z(a) - z(b)) ** 2, 1))))
            out[s][tk] = {"spread": d(r, r[rng.permutation(len(r))]), "long": d(lo, r), "short": d(sh, r),
                          "short_vs_short_true": d(sh, st), "short_true": d(st, r)}
    return out


def report():
    import d225_hb_pulse_head as R
    import d227_true_area_head as T7
    import d228_unnormalised_head as D8
    import d229_derivative_head as D9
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
    lines = [f"D-235: D-233's ALLe arm with all four phase sets on D-234's short framing ({NPER} estimated periods). "
             f"Evaluation clips {int(ok.sum())} of {len(ids)}.", ""]
    feat = _feature_distances(ids[ok])
    lines.append("Features (reported; standardised by each set's long-window, true-f0 spread; median distance from "
                 "the long window at the true f0)")
    for s, d in feat.items():
        lines.append(f"  {s}: " + "; ".join(f"{tk} spread {v['spread']:.2f}, long window at the estimate "
                                             f"{v['long']:.2f}, short framing {v['short']:.2f} (at the true f0 "
                                             f"{v['short_true']:.2f}; from it {v['short_vs_short_true']:.2f})"
                                             for tk, v in d.items()))
    lines += ["", "Against the true area: RMS (median); R^2 of open quotient, minimum / peak, mean level, log peak "
              "closing rate; closing timing error (median, cycles); closing-rate ratio (median); misfit (reported, "
              "short-frame arms)", ""]
    for k, e in E.items():
        C = D8._shape(e[ok])
        r = np.sqrt(np.mean((C - tru) ** 2, 1))
        cr, ca = D9.closure(C)
        oq, lc = R.oq128(C), np.log(np.maximum(cr, 1e-6))
        mis = None
        if k.endswith(("ALLs", "ALLs2")):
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

    rd = {"robust (ALLs kept against ALL)": [], "better than ALLe (reported)": [],
          "beyond phase distortion (ALLs against PDs)": [], "ALLs helps against A (reported)": []}
    PR = {}
    for t_i, t in enumerate(("H_bi1", "H_bi2")):
        fl = paired(f"{t}_A", f"{t}_A2", 10 * t_i)
        fls = paired(f"{t}_ALLs", f"{t}_ALLs2", 10 * t_i + 1)
        PR[f"{t}: A2 vs A (D-232's floor)"] = fl
        PR[f"{t}: ALLs2 vs ALLs (floor)"] = fls
        thr_r, thr_o = max(D_RMS, 2 * abs(fls["rms"])), max(D_OQ, 2 * abs(fls["oq"]))
        k = paired(f"{t}_ALL", f"{t}_ALLs", 10 * t_i + 2)
        k.update({"thr_rms": thr_r, "kept": bool(-k["rms"] <= thr_r and k["oq"] >= -D_OQ)})
        PR[f"{t}: ALLs vs ALL (robust)"] = k
        b = paired(f"{t}_ALLe", f"{t}_ALLs", 10 * t_i + 3)
        helps(b, thr_r, thr_o)
        PR[f"{t}: ALLs vs ALLe (better)"] = b
        c = paired(f"{t}_PDs", f"{t}_ALLs", 10 * t_i + 4)
        helps(c, max(D_RMS, 2 * abs(fl["rms"])), max(D_OQ, 2 * abs(fl["oq"])))
        PR[f"{t}: ALLs vs PDs (beyond phase distortion)"] = c
        a = paired(f"{t}_A", f"{t}_ALLs", 10 * t_i + 5)
        helps(a, max(D_RMS, 2 * abs(fl["rms"])), max(D_OQ, 2 * abs(fl["oq"])))
        PR[f"{t}: ALLs vs A (reported)"] = a
        g = paired(f"{t}_A", f"{t}_ALL", 10 * t_i + 6)
        PR[f"{t}: ALLs share of ALL's gain (reported)"] = {
            "rms": a["rms"] / g["rms"] if g["rms"] else float("nan"),
            "oq": a["oq"] / g["oq"] if g["oq"] else float("nan")}
        e = np.abs(1200 * np.log2(F0[f"f0_{t.split('_')[1]}"][ids][ok] / f0t))
        dd = H[f"{t}_ALLs"]["_r"] - H[f"{t}_ALL"]["_r"]
        edges = np.quantile(e, [1 / 3, 2 / 3])
        bi = np.digitize(e, edges)
        PR[f"{t}: ALLs - ALL RMS by f0-error tercile (reported)"] = {
            "edges_cents": [float(x) for x in edges], "median_change": [float(np.median(dd[bi == j])) for j in range(3)]}
        for key, v in zip(rd, (k["kept"], b["helps"], c["helps"], a["helps"])):
            rd[key].append(v)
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
    (REP / "d235.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d235.json").write_text(json.dumps({"features": feat, "heads": H, "paired": PR, "reading": rd}, indent=1,
                                              default=float), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        heads(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        {"feats": feats, "score": score, "report": report}[cmd]()
