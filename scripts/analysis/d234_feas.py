"""D-234 feasibility, not a record: phase distortion from short frames of N periods (hop one period, inside D-223's
measurement window; per-frame unit phasors averaged). On 300 training clips: how far the short-frame PD at the true
f0 is from D-231's long-window PD (information kept), and how far it moves at each trunk's estimate and at fixed
relative errors (tolerance), both against PD's between-clip spread."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
NS = (1, 2, 3, 4, 8)


def pd_short(y, f0, K, N, P):
    k = int(min(K, np.floor(P.FMAX / f0)))
    per = P.FS / f0
    L = int(round(N * per))
    n0, n1 = int(P.MEAS[0] * P.FS), int(P.MEAS[1] * P.FS)
    starts = (n0 + np.arange(int((n1 - n0 - L) / per) + 1) * per).astype(int)
    kk = np.arange(1, k + 1)
    z = np.zeros(K - 1, complex)
    for s in starts:
        t = np.arange(s, s + L) / P.FS
        h = np.exp(-2j * np.pi * np.outer(kk * f0, t)) @ y[s:s + L]
        ph = np.angle(h)
        z[:k - 1] += np.exp(1j * (ph[1:] - ph[:-1] - ph[0]))
    z /= len(starts)
    return np.r_[z.real, z.imag]


def pd_long(y, f0, K, P, D26, D31):
    k = int(min(K, np.floor(P.FMAX / f0)))
    tc = np.zeros(K, complex)
    m = np.zeros(K)
    tc[:k] = D26.audio_harm(y, f0, k)
    m[:k] = 1
    return D31.phase_distortion(tc[None], m[None])[0]


def main():
    import d223_area_pulse_probe as P
    import d225_hb_pulse_head as R
    import d226_phase_pulse_head as D26
    import d231_phase_feature_probe as D31
    meta = P._meta("train")
    D = np.load(R.CACHE / "prep_train.npz")
    F0 = np.load(ROOT / "cache/d233/f0_train.npz")
    rng = np.random.default_rng(234)
    ok = np.flatnonzero(meta["valid"] & np.isfinite(F0["f0_bi1"]) & np.isfinite(F0["f0_bi2"]))
    idx = rng.choice(ok, 300, replace=False)
    K = R.KH
    tags = ["bi1", "bi2", "+0.1%", "+0.3%", "+1.0%"]
    long0, longe = [], {t: [] for t in tags}
    sh0 = {N: [] for N in NS}
    she = {(N, t): [] for N in NS for t in tags}
    for i in idx:
        y = np.load(P.CACHE / "train" / f"{i:05d}.npz")["audio"].astype(np.float64)
        f0 = float(D["f0"][i])
        fes = [float(F0["f0_bi1"][i]), float(F0["f0_bi2"][i]), f0 * 1.001, f0 * 1.003, f0 * 1.01]
        long0.append(pd_long(y, f0, K, P, D26, D31))
        for t, fe in zip(tags, fes):
            longe[t].append(pd_long(y, fe, K, P, D26, D31))
        for N in NS:
            sh0[N].append(pd_short(y, f0, K, N, P))
            for t, fe in zip(tags, fes):
                she[(N, t)].append(pd_short(y, fe, K, N, P))
    rms = lambda a, b: np.sqrt(np.mean((np.array(a) - np.array(b)) ** 2, 1))
    L0 = np.array(long0)
    perm = rng.permutation(len(L0))
    spread = np.median(rms(L0, L0[perm]))
    print(f"long-window PD (D-231's): between-clip spread {spread:.3f}")
    print("  moved at: " + ", ".join(f"{t} {np.median(rms(longe[t], L0)):.3f}" for t in tags))
    for N in NS:
        S0 = np.array(sh0[N])
        sp = np.median(rms(S0, S0[perm]))
        print(f"N = {N}: spread {sp:.3f}; vs long-window at true f0 {np.median(rms(S0, L0)):.3f}; mean |phasor| "
              f"{np.median(np.hypot(*np.split(S0, 2, 1))[np.hypot(*np.split(S0, 2, 1)) > 0]):.2f}")
        print("  moved at: " + ", ".join(f"{t} {np.median(rms(she[(N, t)], S0)):.3f} "
                                         f"({np.median(rms(she[(N, t)], S0)) / sp:.2f} of spread)" for t in tags))


if __name__ == "__main__":
    main()
