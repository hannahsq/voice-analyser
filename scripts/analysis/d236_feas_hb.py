"""D-236 feasibility (iii), not a record: is harmonic balance's steady state quasi-steady on moving f0? 24 evaluation
draws x {stationary, vibrato, glide}. Per frame of 4 true periods inside D-223's measurement window: the true area's
cycle in that frame (by the true phase), harmonic balance at the frame's f0 with the true glottis and pressure, against
the frame's audio harmonics (phase-track DFT); the gain-matched dB misfit (D-225's), per frame. The cycle is the
stationary twin's whole-window true cycle for every frame (the contours move the true cycle by 0.0004 RMS; a 4-period
binned cycle carries point noise the coupled loop is very sensitive to, D-226 (iii))."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
NCLIP = 24
N = 4
import os
HANN = os.environ.get('HANN', '1') == '1'


def frames(y, area, f0_s, P, PF, KH, hop=1):
    phi = PF.phase_from_f0(f0_s)
    ms = PF._periods(phi, 0.0)
    ms = ms[ms + N <= ms[-1] + 1][::hop]
    out = []
    for m in ms:
        t0, t1 = PF._t_of(phi, m), PF._t_of(phi, m + N)
        s, e = int(np.ceil(t0 * P.FS)), int(np.ceil(t1 * P.FS))
        f0 = N / (t1 - t0)
        k = int(min(KH, np.floor(P.FMAX / f0)))
        kk = np.arange(1, k + 1)
        w = np.sin(np.pi * (phi[s:e] - m) / N) ** 2 if HANN else 1.0
        H = np.exp(-2j * np.pi * np.outer(kk, phi[s:e])) @ (y[s:e] * w * f0_s[s:e] / P.FS)
        ph = phi[s:e] % 1.0
        kb = np.minimum((ph * P.BINS).astype(int), P.BINS - 1)
        cy = np.bincount(kb, area[s:e], P.BINS) / np.maximum(np.bincount(kb, None, P.BINS), 1)
        out.append((f0, 20 * np.log10(np.abs(H) + 1e-30), P.resample(cy),
                    float(12 * np.abs(np.log2(f0_s[e - 1] / f0_s[s])) / (t1 - t0))))
    return out


def hb_misfit(fr, resp, g, P, KH, M):
    import torch
    from vocal_analysis.train import harmonic_balance as hb
    B = len(fr)
    Zk = np.zeros((B, M // 2 + 1), complex)
    Hk = np.zeros((B, KH), complex)
    tgt, mask = np.zeros((B, KH)), np.zeros((B, KH))
    f0 = np.array([f[0] for f in fr])
    C = np.array([f[2] for f in fr])
    for b, (f, db, _) in enumerate(fr):
        Zk[b], Hk[b] = hb.tract_harmonics(resp, f, M, KH, P.FS)
        tgt[b, :len(db)], mask[b, :len(db)] = db, 1.0
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x))
    a = hb.pulse_to_area(T(C), T(C.max(1)), M)
    u, ok = hb.solve(a, T(Zk), T(f0), torch.full((B,), g.depth_cm, dtype=torch.float64),
                     torch.full((B,), g.length_cm, dtype=torch.float64), torch.full((B,), g.pressure, dtype=torch.float64),
                     P.FS)
    m = hb.misfit(hb.radiated_db(u, T(Hk), T(f0), P.FS), T(tgt), T(mask))
    return m.numpy(), ok.numpy()


def main():
    import torch
    import d223_area_pulse_probe as P
    import d225_hb_pulse_head as R
    import d236_phase_track as PF
    from d236_feas_render import contour, make_clip_moving
    from voice_analyser_synth.synth.voice import CTRL
    torch.set_num_threads(8)
    d9 = P._d9(P.SETS["eval"][0])
    ids = np.flatnonzero(P._meta("eval")["valid"])[:NCLIP]
    rng = np.random.default_rng(236)
    n = int(d9.DUR * d9.FS)
    c = n // CTRL + 1
    res = {}
    for i in ids:
        d = d9._draw(int(i))
        for kind in ("stationary", "vibrato", "drift", "fast"):
            if kind == "stationary":
                a, y, resp, g, _ = d9.make_clip(d)
                f0s = np.full(n, d["f0"])
            else:
                a, y, resp, g, f0s = make_clip_moving(d9, d, contour(kind, c, CTRL / d9.FS, d["f0"], rng))
                f0s = np.r_[f0s, np.full(max(0, n - len(f0s)), f0s[-1])][:n]
            if kind == "stationary":   # the twin's whole-window true cycle, used for every frame (see the docstring)
                sl = slice(int(P.WIN[0] * P.FS), int(P.WIN[1] * P.FS))
                cyw = P.resample(P.cycle(np.asarray(a, float)[sl], d["f0"]))
            fr = [(f0_, db, cyw) for f0_, db, _, _ in frames(np.asarray(y, float), np.asarray(a, float), f0s, P, PF, R.KH)]
            sw = np.array([q[3] for q in frames(np.asarray(y, float), np.asarray(a, float), f0s, P, PF, R.KH)])
            m, ok = hb_misfit(fr, resp, g, P, R.KH, R.M)
            res.setdefault(kind, []).append((m, ok, d["f0"], d["family"], sw))
    for kind, v in res.items():
        allm = np.concatenate([x[0][x[1]] for x in v])
        clip = np.array([np.median(x[0][x[1]]) for x in v])
        nf = sum(len(x[0]) for x in v)
        print(f"{kind:10s}: frames {nf}, not converged {nf - len(allm)}; per-frame misfit median {np.median(allm):.3f} dB, "
              f"90 % {np.quantile(allm, 0.9):.3f}; clip medians {np.median(clip):.3f} (max {clip.max():.3f})")
    for kind in ("vibrato", "drift", "fast"):
        dd = np.array([np.median(a[0][a[1]]) - np.median(b[0][b[1]]) for a, b in zip(res[kind], res["stationary"])])
        print(f"{kind} - stationary twin, per clip (median over frames): median {np.median(dd):+.3f} dB, "
              f"max {dd.max():+.3f}")
        fd = np.concatenate([a[0] - np.median(b[0][b[1]]) for a, b in zip(res[kind], res["stationary"])])
        sw = np.concatenate([a[4] for a in res[kind]])
        print("   per frame, minus the twin's clip median, by the frame's mean slew (st/s): " + "; ".join(
            f"{lo}-{hi} n {int(((sw >= lo) & (sw < hi)).sum())} median {np.median(fd[(sw >= lo) & (sw < hi)]):+.3f} "
            f"90 % {np.quantile(fd[(sw >= lo) & (sw < hi)], 0.9):+.3f}"
            for lo, hi in ((0, 5), (5, 15), (15, 30), (30, 99)) if ((sw >= lo) & (sw < hi)).sum() > 5))


if __name__ == "__main__":
    main()
