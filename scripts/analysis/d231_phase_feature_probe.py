"""D-231: which representation of the audio's phase makes the pulse readable without knowing the tract?

Ridge probes from four inputs (M: harmonic magnitudes and log f0; K+T; H seeds 1 and 2) plus each phase feature set
(RPS relative phase shifts, PD phase distortion, ST within-cycle short-time group delay / instantaneous frequency, CC
complex-cepstrum anticausal part, ALL) to the true area's 8 training principal components (D-227 / D-229's targets).
Reference rows: the oracle flow cycle, the flow cycle with a minimum-phase tract, and CC centred on the oracle closure.
Shuffle floors (each set appended with its rows shuffled) and paired bootstrap intervals over evaluation clips.

    python d231_phase_feature_probe.py selftest   (the cepstrum split and the instantaneous-frequency sign, on known signals)
    python d231_phase_feature_probe.py feats      (CPU pool: ST, closure estimates, minimum-phase tract; then CC, CCo)
    python d231_phase_feature_probe.py probe      (ridge probes, floors, bootstrap; writes the report)
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d223_area_pulse_probe as P  # noqa: E402
import d224_pulse_sources as Q  # noqa: E402
import d225_hb_pulse_head as R  # noqa: E402

CACHE = Path(os.environ.get("D231_CACHE", ROOT / "cache/d231"))
REP = Path(os.environ.get("D231_REP", ROOT / "reports/analysis/d231"))
WORKERS = int(os.environ.get("D231_WORKERS", "16"))
SMOKE_N = int(os.environ["D231_SMOKE_N"]) if "D231_SMOKE_N" in os.environ else None
FS = P.FS
NPC = 8
NST = 32          # ST frames per cycle
NB = 8            # ST bands, 0-8 kHz
NFFT_ST = 512
NCC = 24          # anticausal cepstral coefficients
NSEG = 64         # anticausal part over the period before the closure
NCL = 8           # closures averaged for CC
NFFT_CC = 4096
NFFT_MP = 16384
N_BOOT = 1000
N_SHUF = 5
LAMS = (1e-1, 1.0, 10.0, 100.0, 1000.0)
D_RMS, D_R2 = 0.005, 0.05
SETS = ("RPS", "PD", "ST", "CC", "ALL")
REFS = ("flow", "MPflow", "CCo")
INPUTS = ("M", "KT", "H_bi1", "H_bi2")


# ---------------------------------------------------------------- signal pieces

def cc_split(frame, N=NFFT_CC, floor=1e-3):
    """Complex-cepstrum mixed-phase split (as MATLAB cceps; Drugman et al.). Returns the anticausal (maximum-phase) part
    placed back on the frame's time axis, and the complex cepstrum. The removed linear phase nd is minus the number of
    zeros outside the unit circle, and frame = anticausal * causal * delta(n + nd)."""
    X = np.fft.fft(frame, N)
    mag = np.abs(X)
    la = np.log(np.maximum(mag, floor * mag.max()))
    ph = np.unwrap(np.angle(X))
    nh = N // 2
    nd = int(np.round(ph[nh] / np.pi))
    ph = ph - np.pi * nd * np.arange(N) / nh
    c = np.real(np.fft.ifft(la + 1j * ph))
    ca = np.zeros(N)
    ca[nh + 1:] = c[nh + 1:]
    xa = np.real(np.fft.ifft(np.exp(np.fft.fft(ca))))
    return np.roll(xa, -nd), c


def harm_synth(X, f0, mask, t):
    """Re sum_k X_k e^{j w_k t} over the masked harmonics; t in seconds (the clip's own time axis)."""
    k = np.flatnonzero(mask > 0) + 1
    return np.real(np.exp(1j * np.outer(t, 2 * np.pi * k * f0)) @ X[k - 1])


def oracle_closure(tc, Hk, mask, f0, n=1024):
    """Phase (cycles, on the clip's time axis) of the oracle flow derivative's minimum: audio / lip-flow response."""
    ok = (mask > 0) & np.isfinite(Hk) & (np.abs(np.nan_to_num(Hk)) > 0)
    U = np.where(ok, tc / np.where(ok, Hk, 1), 0)
    t = np.arange(n) / n / f0
    return float((t[np.argmin(harm_synth(U, f0, ok.astype(float), t))] * f0) % 1.0)


def _periods(f0, span):
    """Whole periods m whose [m - span, m + 1 + span] cycles lie inside D-223's measurement window."""
    m0 = int(np.ceil(P.MEAS[0] * f0 + span))
    m1 = int(np.floor(P.MEAS[1] * f0 - 1 - span))
    return np.arange(m0, m1 + 1)


def short_time(y, f0):
    """ST features (NST x (1 + 2 NB), rotated so the closure-estimate frame is first) and the closure estimate (cycles).
    Hann window of half a period at NST positions per cycle, averaged over the whole periods of the measurement window:
    the energy-weighted group delay (frame energy centroid minus centre, cycles; Brookes), the energy-weighted
    instantaneous-frequency deviation per band (Hz, reassignment) and the band log energy (clip mean removed)."""
    T0 = 1 / f0
    hw = T0 / 4
    L = int(np.ceil(hw * FS)) + 1
    ms = _periods(f0, 0.5)
    c = ((ms[:, None] + np.arange(NST)[None, :] / NST) * T0).ravel()          # frame centres (s)
    n = np.floor(c * FS).astype(int)[:, None] + np.arange(-L, L + 1)[None, :]
    u = n / FS - c[:, None]
    inside = np.abs(u) < hw
    w = np.where(inside, 0.5 + 0.5 * np.cos(np.pi * u / hw), 0.0)
    dw = np.where(inside, -0.5 * np.pi / hw * np.sin(np.pi * u / hw), 0.0) / FS   # per sample
    x = y[n]
    e = w * x ** 2
    tau = (u * e).sum(1) / np.maximum(e.sum(1), 1e-300) / T0
    X = np.fft.rfft(x * w, NFFT_ST, axis=1)
    Xd = np.fft.rfft(x * dw, NFFT_ST, axis=1)
    P2 = np.abs(X) ** 2
    dev = -np.imag(Xd * np.conj(X)) / np.maximum(P2, 1e-300) * FS / (2 * np.pi)
    fr = np.fft.rfftfreq(NFFT_ST, 1 / FS)
    band = np.minimum((fr / (FS / 2) * NB).astype(int), NB - 1)
    nm = len(ms)
    tau = tau.reshape(nm, NST).mean(0)
    E = e.sum(1).reshape(nm, NST).mean(0)
    Eb = np.zeros((nm * NST, NB))
    Db = np.zeros((nm * NST, NB))
    for b in range(NB):
        s = band == b
        Eb[:, b] = P2[:, s].sum(1)
        Db[:, b] = (P2[:, s] * dev[:, s]).sum(1)
    Eb = Eb.reshape(nm, NST, NB).sum(0)
    Db = Db.reshape(nm, NST, NB).sum(0) / np.maximum(Eb, 1e-300)
    lE = np.log(np.maximum(Eb, 1e-300))
    lE -= lE.mean()
    nxt = np.roll(tau, -1)
    cr = np.flatnonzero((tau > 0) & (nxt <= 0))
    if len(cr) == 0:
        return None, np.nan
    j = cr[np.argmax(E[cr] + np.roll(E, -1)[cr])]
    g = ((j + tau[j] / (tau[j] - nxt[j])) / NST) % 1.0
    F = np.c_[tau, Db, lE]
    return np.roll(F, -int(np.round(g * NST)) % NST, axis=0).ravel(), g


def cepstral(y, f0, g):
    """CC features around closures at phase g: NCL two-period Blackman frames centred on the closures nearest the
    measurement window's middle; the first NCC anticausal coefficients, the anticausal part over the period before the
    closure (NSEG points, peak-normalised) and its extent (energy centroid before the closure, cycles), averaged."""
    T0 = 1 / f0
    ms = _periods(f0, 1.0)
    mid = 0.5 * (P.MEAS[0] + P.MEAS[1]) * f0
    ms = ms[np.argsort(np.abs(ms - mid))][:NCL]
    n = int(round(2 * T0 * FS))
    w = np.blackman(n)
    co, sg, ex = [], [], []
    for m in ms:
        n0 = int(round(((m + g) * T0 - T0) * FS))
        xa, c = cc_split(w * y[n0:n0 + n])
        seg = np.interp(np.linspace(0, n // 2, NSEG, endpoint=False), np.arange(n), xa[:n])
        seg = seg / max(np.abs(seg).max(), 1e-300)
        p = seg ** 2 / max((seg ** 2).sum(), 1e-300)
        co.append(c[::-1][:NCC])                     # c(-1), ..., c(-NCC)
        sg.append(seg)
        ex.append(1 - (p * np.arange(NSEG)).sum() / NSEG)
    return np.r_[np.mean(co, 0), np.mean(sg, 0), np.mean(ex)]


def minphase_harmonics(h, f0, K):
    """The lip-flow response's minimum-phase version (real cepstrum folding), at harmonics 1..K."""
    from vocal_analysis.train import harmonic_balance as hb
    H = np.fft.fft(np.asarray(h, float), NFFT_MP)
    a = np.abs(H)
    c = np.real(np.fft.ifft(np.log(np.maximum(a, 1e-12 * a.max()))))
    cm = np.zeros(NFFT_MP)
    cm[0], cm[1:NFFT_MP // 2], cm[NFFT_MP // 2] = c[0], 2 * c[1:NFFT_MP // 2], c[NFFT_MP // 2]
    hmp = np.real(np.fft.ifft(np.exp(np.fft.fft(cm))))
    return hb.dtft(hmp, np.arange(1, K + 1) * f0, FS)


def flow_cycle(tc, f0, mask, Hk):
    """D-228's flow cycle (`d228_unnormalised_head.flow_cycle`) with a given lip-flow response."""
    k = np.arange(1, R.KH + 1)
    om = 2 * np.pi * k[None, :] * np.nan_to_num(f0)[:, None]
    Hk = np.where(np.isfinite(Hk) & (np.abs(np.nan_to_num(Hk)) > 0), Hk, 1)
    Uk = np.nan_to_num(tc) / ((1 - np.exp(-1j * om / FS)) * Hk) * mask
    Fc = np.zeros((len(Uk), P.NPT // 2 + 1), complex)
    Fc[:, 1:min(R.KH, P.NPT // 2) + 1] = Uk[:, :P.NPT // 2]
    f = np.fft.irfft(Fc, P.NPT, axis=1)
    f = Q.centre(f / np.maximum(np.abs(f).max(1, keepdims=True), 1e-30))
    f[~np.isfinite(f0)] = np.nan
    return f


def rel_phase(tc, mask):
    """RPS: cos / sin of phi_k - k phi_1 (masked); M's magnitudes: dB, the clip's masked mean removed."""
    ph = np.angle(tc)
    k = np.arange(1, tc.shape[1] + 1)
    r = ph - k[None, :] * ph[:, :1]
    db = 20 * np.log10(np.abs(tc) + 1e-12)
    mu = (db * mask).sum(1, keepdims=True) / np.maximum(mask.sum(1, keepdims=True), 1)
    return np.c_[np.cos(r) * mask, np.sin(r) * mask], (db - mu) * mask


def phase_distortion(tc, mask):
    """PD (Degottex): cos / sin of phi_(k+1) - phi_k - phi_1, where both harmonics are present."""
    ph = np.angle(tc)
    d = ph[:, 1:] - ph[:, :-1] - ph[:, :1]
    m2 = mask[:, 1:] * mask[:, :-1]
    return np.c_[np.cos(d) * m2, np.sin(d) * m2]


# ---------------------------------------------------------------- selftest

def selftest():
    from scipy.signal import lfilter
    n = 400
    k = np.arange(-60, 1)
    xa_true = np.zeros(n)
    xa_true[140:201] = (0.95 ** np.abs(k)) * np.sin(np.pi * (k + 60) / 61)
    a = np.convolve([1, -2 * 0.97 * np.cos(2 * np.pi * 500 / FS), 0.97 ** 2],
                    [1, -2 * 0.96 * np.cos(2 * np.pi * 1500 / FS), 0.96 ** 2])
    s = lfilter([1], a, xa_true) * np.blackman(n)
    s = s[np.flatnonzero(s)[0]:]
    off = n - len(s)
    xa, _ = cc_split(s)
    r = np.corrcoef(xa[max(140 - off, 0):201 - off], xa_true[max(140, off):201])[0, 1]
    print(f"cepstrum split, known anticausal pulse through two resonances (Blackman): r {r:+.3f}")
    assert r > 0.9
    # instantaneous frequency: a 1015 Hz tone; the 1000 Hz bin's deviation should be about +15 Hz
    f0, ft = 100.0, 1015.0
    y = np.cos(2 * np.pi * ft * np.arange(int(FS)) / FS)
    T0 = 1 / f0
    hw = T0 / 4
    L = int(np.ceil(hw * FS)) + 1
    c = 0.5
    nn = int(np.floor(c * FS)) + np.arange(-L, L + 1)
    u = nn / FS - c
    w = np.where(np.abs(u) < hw, 0.5 + 0.5 * np.cos(np.pi * u / hw), 0)
    dw = np.where(np.abs(u) < hw, -0.5 * np.pi / hw * np.sin(np.pi * u / hw), 0) / FS
    X, Xd = np.fft.rfft(y[nn] * w, 4096), np.fft.rfft(y[nn] * dw, 4096)
    fr = np.fft.rfftfreq(4096, 1 / FS)
    b = int(np.argmin(np.abs(fr - 1000)))
    dev = -np.imag(Xd[b] * np.conj(X[b])) / np.abs(X[b]) ** 2 * FS / (2 * np.pi)
    print(f"instantaneous frequency at the {fr[b]:.1f} Hz bin of a {ft:.0f} Hz tone: {fr[b] + dev:.1f} Hz")
    assert abs(fr[b] + dev - ft) < 2
    print("selftest ok")


# ---------------------------------------------------------------- features

_D9 = {}


def _clip_pass1(args):
    which, i, f0, tc, Hk, mask = args
    if not np.isfinite(f0):
        return i, None, np.nan, np.nan, None
    y = np.load(P.CACHE / which / f"{i:05d}.npz")["audio"].astype(np.float64)
    st, g = short_time(y, f0)
    gt = oracle_closure(tc, Hk, mask, f0)
    if which not in _D9:
        _D9[which] = P._d9(P.SETS[which][0])
    d9 = _D9[which]
    resp, _ = P._geom(d9, d9._draw(int(i)))
    return i, st, g, gt, minphase_harmonics(resp.h, f0, R.KH)


def _clip_pass2(args):
    which, i, f0, g_cc, g_t = args
    y = np.load(P.CACHE / which / f"{i:05d}.npz")["audio"].astype(np.float64)
    cc = cepstral(y, f0, g_cc) if np.isfinite(g_cc) else None
    cco = cepstral(y, f0, g_t) if np.isfinite(g_t) else None
    return i, cc, cco


def _wrap(x):
    return (x + 0.5) % 1.0 - 0.5


def feats():
    CACHE.mkdir(parents=True, exist_ok=True)
    lag = None
    for which in ("train", "eval"):
        out = CACHE / f"feat_{which}.npz"
        if out.exists():
            if which == "train":
                lag = float(np.load(out)["lag"])
            continue
        meta = P._meta(which)
        D = np.load(R.CACHE / f"prep_{which}.npz")
        tc = np.nan_to_num(np.load(ROOT / f"cache/d226/tgtc_{which}.npy"))
        mask = np.nan_to_num(D["mask"])
        nclip = len(meta["valid"])
        ids = np.flatnonzero(meta["valid"])
        if SMOKE_N:
            ids = ids[:SMOKE_N]
        f0 = D["f0"]
        st = np.full((nclip, NST * (1 + 2 * NB)), np.nan)
        g, gt = np.full(nclip, np.nan), np.full(nclip, np.nan)
        hmp = np.full((nclip, R.KH), np.nan, complex)
        t0 = time.time()
        jobs = [(which, int(i), float(f0[i]), tc[i], D["Hk"][i], mask[i]) for i in ids]
        with ProcessPoolExecutor(WORKERS) as ex:
            for n_, (i, s, gi, gti, hm) in enumerate(ex.map(_clip_pass1, jobs, chunksize=8)):
                if s is not None:
                    st[i], g[i] = s, gi
                gt[i] = gti
                if hm is not None:
                    hmp[i] = hm
                if (n_ + 1) % 1000 == 0:
                    print(f"{which} pass 1: {n_ + 1} / {len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
        if which == "train":
            e = _wrap(g - gt)
            lag = float(np.nanmedian(e))
            print(f"closure estimate against the oracle (training): lag {lag:+.4f} cycles, |error - lag| median "
                  f"{np.nanmedian(np.abs(_wrap(e - lag))):.4f}, found {np.mean(np.isfinite(g[ids])):.3f}", flush=True)
        cc = np.full((nclip, NCC + NSEG + 1), np.nan)
        cco = np.full_like(cc, np.nan)
        jobs = [(which, int(i), float(f0[i]), float((g[i] - lag) % 1.0) if np.isfinite(g[i]) else np.nan, float(gt[i]))
                for i in ids]
        with ProcessPoolExecutor(WORKERS) as ex:
            for i, c1, c2 in ex.map(_clip_pass2, jobs, chunksize=8):
                if c1 is not None:
                    cc[i] = c1
                if c2 is not None:
                    cco[i] = c2
        print(f"{which}: features in {time.time() - t0:.0f} s", flush=True)
        np.savez(out, st=st, g=g, g_true=gt, hk_mp=hmp, cc=cc, cco=cco, lag=lag)


# ---------------------------------------------------------------- probe

def closure(C):
    """D-229's: peak closing rate (max of -dA/dphase, peak-normalised, per cycle) and its phase after the peak."""
    d = np.roll(C, -1, 1) - C
    j = np.argmax(-d, 1)
    return -d[np.arange(len(C)), j] * C.shape[1], ((j - np.argmax(C, 1)) % C.shape[1]) / C.shape[1]


def _data(which):
    import d228_unnormalised_head as D8
    meta = P._meta(which)
    D = np.load(R.CACHE / f"prep_{which}.npz")
    tc = np.nan_to_num(np.load(ROOT / f"cache/d226/tgtc_{which}.npy"))
    mask = np.nan_to_num(D["mask"])
    F = np.load(CACHE / f"feat_{which}.npz")
    rps, db = rel_phase(tc, mask)
    pd = phase_distortion(tc, mask)
    inputs = {"M": np.c_[db, np.log(meta["f0"])[:, None]], "KT": Q._arm_X(which, "KT"),
              "H_bi1": Q._arm_X(which, "H_bi1"), "H_bi2": Q._arm_X(which, "H_bi2")}
    sets = {"RPS": rps, "PD": pd, "ST": F["st"], "CC": F["cc"]}
    sets["ALL"] = np.c_[rps, pd, F["st"], F["cc"]]
    refs = {"flow": D8.flow_cycle(which), "MPflow": flow_cycle(tc, D["f0"], mask, F["hk_mp"]), "CCo": F["cco"]}
    return meta, inputs, sets, refs


class Probe:
    def __init__(self):
        mt, self.It, self.St, self.Rt = _data("train")
        me, self.Ie, self.Se, self.Re = _data("eval")
        Tt = np.load(ROOT / "cache/d227/truth_train.npz")["area"]
        Te = np.load(ROOT / "cache/d227/truth_eval.npz")["area"]
        fin = lambda dd: np.all([np.all(np.isfinite(v), 1) for v in dd.values()], 0)
        ok_t = mt["valid"] & np.all(np.isfinite(Tt), 1) & fin(self.It) & fin(self.St) & fin(self.Rt)
        ok_e = me["valid"] & np.all(np.isfinite(Te), 1) & fin(self.Ie) & fin(self.Se) & fin(self.Re)
        self.tr, self.va = Q._split(ok_t)
        self.ev = np.flatnonzero(ok_e)
        t_mean = Tt[self.tr].mean(0)
        _, _, Vt = np.linalg.svd(Tt[self.tr] - t_mean, full_matrices=False)
        self.m, self.V = t_mean, Vt[:NPC]
        self.Y = (Tt - t_mean) @ self.V.T
        self.tru = Te[self.ev]
        self.t_oq, self.t_mn, self.t_lv = R.oq128(self.tru), self.tru.min(1), self.tru.mean(1)
        cr, self.t_ca = closure(self.tru)
        self.t_lc = np.log(cr)
        self.n_train, self.n_eval = len(self.tr), len(self.ev)

    def fit(self, Xt, Xe):
        tr, va = self.tr, self.va
        mx, sx = Q._std(Xt[tr])
        A, Av = (Xt[tr] - mx) / sx, (Xt[va] - mx) / sx
        y0 = self.Y[tr].mean(0)
        G, b = A.T @ A, A.T @ (self.Y[tr] - y0)
        best = None
        for lam in LAMS:
            W = np.linalg.solve(G + lam * np.eye(A.shape[1]), b)
            err = float(np.mean((Av @ W + y0 - self.Y[va]) ** 2))
            if best is None or err < best[0]:
                best = (err, W, lam)
        C = np.maximum(self.m + (((Xe[self.ev] - mx) / sx) @ best[1] + y0) @ self.V, 0)
        C = C / np.maximum(C.max(1, keepdims=True), 1e-12)
        cr, ca = closure(C)
        return {"r": np.sqrt(np.mean((C - self.tru) ** 2, 1)), "oq": R.oq128(C), "mn": C.min(1), "lv": C.mean(1),
                "lc": np.log(np.maximum(cr, 1e-6)), "ca": ca, "lam": best[2], "dim": int(A.shape[1])}

    def summary(self, h, idx=None):
        s = slice(None) if idx is None else idx
        r2 = lambda t, p: P._r2(t[s], p[s])
        return {"rms": float(np.median(h["r"][s])), "r2_oq": r2(self.t_oq, h["oq"]), "r2_close": r2(self.t_lc, h["lc"]),
                "r2_min": r2(self.t_mn, h["mn"]), "r2_level": r2(self.t_lv, h["lv"]),
                "timing": float(np.median(np.abs(_wrap(h["ca"][s] - self.t_ca[s]))))}

    def gains(self, base, test, idx=None):
        s = slice(None) if idx is None else idx
        a, b = self.summary(base, idx), self.summary(test, idx)
        return {"rms": float(np.median(base["r"][s] - test["r"][s])), "oq": b["r2_oq"] - a["r2_oq"],
                "close": b["r2_close"] - a["r2_close"], "rms_worse": b["rms"] - a["rms"],
                "timing": b["timing"] - a["timing"]}

    def compare(self, base, test, shuffled):
        g = self.gains(base, test)
        fl = {k: max(0.0, max(self.gains(base, s)[k] for s in shuffled)) for k in ("rms", "oq", "close")}
        rng = np.random.default_rng(231)
        n = len(self.ev)
        bs = [self.gains(base, test, rng.integers(0, n, n)) for _ in range(N_BOOT)]
        ci = {k: [float(np.quantile([b[k] for b in bs], 0.025)), float(np.quantile([b[k] for b in bs], 0.975))]
              for k in ("rms", "oq", "close")}
        thr = {"rms": D_RMS, "oq": D_R2, "close": D_R2}
        why = [k for k in ("rms", "oq", "close") if g[k] >= thr[k] + fl[k] and ci[k][0] > 0]
        ok = bool(why) and g["rms_worse"] <= D_RMS
        return {"gain": g, "floor": fl, "ci": ci, "passes_on": why, "helps": ok}


def _shuf(X, seed):
    return X[np.random.default_rng(seed).permutation(len(X))]


def probe():
    REP.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pr = Probe()
    lag = float(np.load(CACHE / "feat_train.npz")["lag"])
    rows, comps = {}, {}
    for inp in INPUTS:
        It, Ie = pr.It[inp], pr.Ie[inp]
        H = {"base": pr.fit(It, Ie)}
        for x in SETS:
            H[x] = pr.fit(np.c_[It, pr.St[x]], np.c_[Ie, pr.Se[x]])
        for x in REFS:
            H[x] = pr.fit(np.c_[It, pr.Rt[x]], np.c_[Ie, pr.Re[x]])
        for x in SETS:   # against the input alone: x shuffled on top of the input is the floor
            sh = [pr.fit(np.c_[It, _shuf(pr.St[x], 100 + s)], np.c_[Ie, _shuf(pr.Se[x], 200 + s)]) for s in range(N_SHUF)]
            comps[f"{inp}: {x} vs input"] = pr.compare(H["base"], H[x], sh)
        for x in ("PD", "ST", "CC", "ALL"):   # against the input + RPS: x (without RPS) shuffled on top of input + RPS
            xt = pr.St[x] if x != "ALL" else np.c_[pr.St["PD"], pr.St["ST"], pr.St["CC"]]
            xe = pr.Se[x] if x != "ALL" else np.c_[pr.Se["PD"], pr.Se["ST"], pr.Se["CC"]]
            sh = [pr.fit(np.c_[It, pr.St["RPS"], _shuf(xt, 300 + s)], np.c_[Ie, pr.Se["RPS"], _shuf(xe, 400 + s)])
                  for s in range(N_SHUF)]
            comps[f"{inp}: {x} vs RPS"] = pr.compare(H["RPS"], H[x], sh)
        for x in REFS:
            g = pr.gains(H["base"], H[x])
            comps[f"{inp}: {x} (reference)"] = {"gain": g}
        for k, h in H.items():
            s = pr.summary(h)
            s.update({"lam": h["lam"], "dim": h["dim"],
                      "gap_closed": float((np.median(H["base"]["r"]) - s["rms"]) / max(np.median(H["base"]["r"]) -
                                                                                       np.median(H["flow"]["r"]), 1e-9))})
            rows[f"{inp} + {k}" if k != "base" else inp] = s
        print(f"{inp}: done ({time.time() - t0:.0f} s)", flush=True)

    helps = lambda key: comps[key]["helps"]
    reading = {}
    for x in SETS:
        reading[f"{x} vs input"] = {"M": helps(f"M: {x} vs input"), "KT": helps(f"KT: {x} vs input"),
                                    "H": helps(f"H_bi1: {x} vs input") and helps(f"H_bi2: {x} vs input")}
    for x in ("PD", "ST", "CC", "ALL"):
        reading[f"{x} vs RPS"] = {"M": helps(f"M: {x} vs RPS"), "KT": helps(f"KT: {x} vs RPS"),
                                  "H": helps(f"H_bi1: {x} vs RPS") and helps(f"H_bi2: {x} vs RPS")}
    purpose = {k: any(reading[f"{x} vs RPS"][k] for x in ("PD", "ST", "CC")) for k in ("M", "KT", "H")}

    L = [f"D-231: phase-feature ridge probes to the true area's {NPC} PCs. Training {pr.n_train} (held out "
         f"{len(pr.va)}), evaluation {pr.n_eval} clips. Closure-estimate lag (training, against the oracle) {lag:+.4f} "
         "cycles.",
         "Per row: RMS to the true area (median); R^2 of open quotient, log closing rate, minimum / peak, mean level; "
         "closing timing error (median, cycles); share of the oracle flow's RMS gain; [features, ridge penalty]", ""]
    for k, s in rows.items():
        L.append(f"  {k:16s} RMS {s['rms']:.4f}; R^2 OQ {s['r2_oq']:.3f}, close {s['r2_close']:.3f}, min "
                 f"{s['r2_min']:.3f}, level {s['r2_level']:.3f}; timing {s['timing']:.3f}; gap {s['gap_closed']:+.2f} "
                 f"[{s['dim']}, {s['lam']:g}]")
    L += ["", "Comparisons: gain (RMS paired median; R^2 OQ; R^2 log closing rate) [95 %], shuffle floor; timing change; "
          "passes on; helps"]
    for k, c in comps.items():
        g = c["gain"]
        if "ci" in c:
            L.append(f"  {k:22s} RMS {g['rms']:+.4f} [{c['ci']['rms'][0]:+.4f}, {c['ci']['rms'][1]:+.4f}] floor "
                     f"{c['floor']['rms']:.4f}; OQ {g['oq']:+.3f} [{c['ci']['oq'][0]:+.3f}, {c['ci']['oq'][1]:+.3f}] "
                     f"floor {c['floor']['oq']:.3f}; close {g['close']:+.3f} [{c['ci']['close'][0]:+.3f}, "
                     f"{c['ci']['close'][1]:+.3f}] floor {c['floor']['close']:.3f}; timing {g['timing']:+.3f}; "
                     f"{','.join(c['passes_on']) or '-'}; {c['helps']}")
        else:
            L.append(f"  {k:22s} RMS {g['rms']:+.4f}; OQ {g['oq']:+.3f}; close {g['close']:+.3f}; timing "
                     f"{g['timing']:+.3f} (reported)")
    L += ["", "READING (registered): makes the pulse more readable (M / K+T / H both seeds)"]
    L += [f"  {k:12s}: M {v['M']}, K+T {v['KT']}, H {v['H']}" for k, v in reading.items()]
    L.append(f"  purpose-built (PD, ST or CC beats RPS): M {purpose['M']}, K+T {purpose['KT']}, H {purpose['H']}")
    (REP / "d231.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "d231.json").write_text(json.dumps({"rows": rows, "comparisons": comps, "reading": reading,
                                               "purpose_built": purpose, "lag": lag, "n_train": pr.n_train,
                                               "n_eval": pr.n_eval}, indent=1, default=float), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"selftest": selftest, "feats": feats, "probe": probe}[cmd]()
