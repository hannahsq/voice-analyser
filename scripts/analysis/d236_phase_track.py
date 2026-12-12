"""Phase-track versions of D-235's four sets: every place D-231 to D-235 use f0 t, a phase track phi(t) (cycles) is used
instead (with phi = f0 t they are D-235's features). Scratch, for the D-236 feasibility checks."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d223_area_pulse_probe as P  # noqa: E402
import d231_phase_feature_probe as D31  # noqa: E402
import d235_all_short_frames as D35  # noqa: E402

FS = P.FS
NPER = 4


def phase_from_f0(f0_s):
    """phi(t) in cycles at each sample, from a per-sample f0 (Hz)."""
    return np.r_[0.0, np.cumsum(f0_s[:-1])] / FS


def _t_of(phi, x):
    """Time (s) where the phase reaches x (phi increasing)."""
    return np.interp(x, phi, np.arange(len(phi)) / FS)


def _periods(phi, span):
    """Whole periods m whose [m - span, m + 1 + span] lie inside D-223's measurement window."""
    m0 = int(np.ceil(np.interp(P.MEAS[0] * FS, np.arange(len(phi)), phi) + span))
    m1 = int(np.floor(np.interp(P.MEAS[1] * FS, np.arange(len(phi)), phi) - 1 - span))
    return np.arange(m0, m1 + 1)


def _harm_frames(y, phi, f0_s, K, N=NPER):
    """Per frame of N periods (hop one, inside the window): complex harmonics 1..k, from sum y e^{-2 pi j k phi} dphi."""
    ms = _periods(phi, 0.0)
    ms = ms[ms + N <= ms[-1] + 1]
    f0m = np.median(f0_s[int(P.MEAS[0] * FS):int(P.MEAS[1] * FS)])
    k = int(min(K, np.floor(P.FMAX / f0m)))
    kk = np.arange(1, k + 1)
    out = []
    for m in ms:
        s, e = int(np.ceil(_t_of(phi, m) * FS)), int(np.ceil(_t_of(phi, m + N) * FS))
        w = f0_s[s:e] / FS
        out.append(np.exp(-2j * np.pi * np.outer(kk, phi[s:e])) @ (y[s:e] * w))
    return np.array(out), k


def pd_rps(y, phi, f0_s, K):
    H, k = _harm_frames(y, phi, f0_s, K)
    ph = np.angle(H)
    kk = np.arange(1, k + 1)
    zpd = np.zeros(K - 1, complex)
    zr = np.zeros(K, complex)
    zpd[:k - 1] = np.exp(1j * (ph[:, 1:] - ph[:, :-1] - ph[:, :1])).mean(0)
    zr[:k] = np.exp(1j * (ph - kk[None, :] * ph[:, :1])).mean(0)
    return np.r_[zpd.real, zpd.imag], np.r_[zr.real, zr.imag]


def st(y, phi, f0_s, N=NPER):
    """D-235's ST with the frame grid on the phase track: frame centres where phi = m + j / NST, half-width a quarter of
    the local period; blocks of N periods aligned on their closures, fractional rotation."""
    NST, NB = D31.NST, D31.NB
    ms = _periods(phi, 0.5)
    ph_c = (ms[:, None] + np.arange(NST)[None, :] / NST).ravel()
    c = _t_of(phi, ph_c)
    T0 = 1 / np.interp(c * FS, np.arange(len(f0_s)), f0_s)
    hw = T0 / 4
    L = int(np.ceil(hw.max() * FS)) + 1
    n = np.floor(c * FS).astype(int)[:, None] + np.arange(-L, L + 1)[None, :]
    u = n / FS - c[:, None]
    inside = np.abs(u) < hw[:, None]
    w = np.where(inside, 0.5 + 0.5 * np.cos(np.pi * u / hw[:, None]), 0.0)
    dw = np.where(inside, -0.5 * np.pi / hw[:, None] * np.sin(np.pi * u / hw[:, None]), 0.0) / FS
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
        g = D35._crossing(t_b, E_b)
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
        dd = ((g - gm + 0.5) % 1.0 - 0.5) * NST
        A += np.stack([np.interp(j + dd, np.arange(NST + 1), np.r_[Fb[:, q], Fb[0, q]], period=NST)
                       for q in range(Fb.shape[1])], 1)
    A /= len(F)
    A = np.stack([np.interp(j + gm * NST, np.arange(NST + 1), np.r_[A[:, q], A[0, q]], period=NST)
                  for q in range(A.shape[1])], 1)
    return A.ravel(), gs, blocks


def cc(y, phi, f0_s, gs, blocks, lag):
    ok = np.flatnonzero(np.isfinite(gs))
    if len(ok) == 0:
        return None
    ctr = np.array([b.mean() for b in blocks])
    ms = _periods(phi, 1.0)
    mid = 0.5 * (np.interp(P.MEAS[0] * FS, np.arange(len(phi)), phi) + np.interp(P.MEAS[1] * FS, np.arange(len(phi)), phi))
    ms = ms[np.argsort(np.abs(ms - mid))][:D31.NCL]
    co, sg, ex = [], [], []
    for m in ms:
        g = (gs[ok[np.argmin(np.abs(ctr[ok] - m))]] - lag) % 1.0
        tc = _t_of(phi, m + g)
        T0 = 1 / np.interp(tc * FS, np.arange(len(f0_s)), f0_s)
        n = int(round(2 * T0 * FS))
        n0 = int(round((tc - T0) * FS))
        xa, c_ = D31.cc_split(np.blackman(n) * y[n0:n0 + n])
        seg = np.interp(np.linspace(0, n // 2, D31.NSEG, endpoint=False), np.arange(n), xa[:n])
        seg = seg / max(np.abs(seg).max(), 1e-300)
        p = seg ** 2 / max((seg ** 2).sum(), 1e-300)
        co.append(c_[::-1][:D31.NCC])
        sg.append(seg)
        ex.append(1 - (p * np.arange(D31.NSEG)).sum() / D31.NSEG)
    return np.r_[np.mean(co, 0), np.mean(sg, 0), np.mean(ex)]


def all_sets(y, f0_s, K, lag):
    phi = phase_from_f0(f0_s)
    pd, rps = pd_rps(y, phi, f0_s, K)
    s, gs, blocks = st(y, phi, f0_s)
    return {"PD": pd, "RPS": rps, "ST": s, "CC": cc(y, phi, f0_s, gs, blocks, lag)}


def truth_cycle(area, f0_s):
    """The true area's cycle average over D-223's measurement window by the true phase (P.cycle with phi for f0 t),
    resampled to NPT, peak-normalised and peak-centred, as D-227's truth; and its peak."""
    import d224_pulse_sources as Q
    phi = phase_from_f0(f0_s)
    n0, n1 = int(P.MEAS[0] * FS), int(P.MEAS[1] * FS)
    ph = phi[n0:n1] % 1.0
    kb = np.minimum((ph * P.BINS).astype(int), P.BINS - 1)
    cy = np.bincount(kb, area[n0:n1], P.BINS) / np.maximum(np.bincount(kb, None, P.BINS), 1)
    c = P.resample(cy)
    return Q.centre((c / c.max())[None])[0], float(c.max())
