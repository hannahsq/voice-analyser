"""D-243 checks (ii) and (iii) (60 evaluation clips):
(b) the moving clips' scoring floor: each clip's stationary true cycle (256 points) laid on the moving clip's own f0
    phase and re-rendered through the true tract and glottis, misfit along the phase (D-241's) against the moving audio;
(c) harmonic balance at the true pressure and peak with 256-point cycles: the true cycle's and the mean pulse's misfit
    against the clip's harmonics, and convergence."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d223_area_pulse_probe as P  # noqa: E402
import d236_moving_f0 as D36  # noqa: E402
import d241_moving_tract as D41  # noqa: E402
from d243_feas_pulse_screen import cycle_fine as cf512  # noqa: E402

NP = 256


def cyc256(area, f0):
    sl = slice(int(P.WIN[0] * P.FS), int(P.WIN[1] * P.FS))
    c = cf512(np.asarray(area, float)[sl], f0)
    return np.interp(np.linspace(0, 512, NP, endpoint=False), np.arange(513), np.r_[c, c[0]])


def area_on_phase(c, f0s, peak):
    ph = (np.cumsum(f0s) / P.FS) % 1.0
    c = np.maximum(c, 0)
    a = np.interp(ph * len(c), np.arange(len(c) + 1), np.r_[c, c[0]])
    return a / max(c.max(), 1e-12) * peak


if __name__ == "__main__":
    import torch
    from voice_analyser_synth.synth.voice import CTRL
    from vocal_analysis.train import harmonic_balance as hb
    from d236_feas_render import make_clip_moving
    d9 = P._d9(P.SETS["eval"][0])
    ids = D41._ids()[::23][:60]
    n = int(d9.DUR * d9.FS)
    floors = {k: [] for k in ("stationary",) + D36.KINDS}
    C, rows = [], []
    for i in ids:
        d = d9._draw(i)
        area, y, resp, g, _ = d9.make_clip(d)
        area = np.asarray(area, float)
        c = cyc256(area, d["f0"])
        peak = float(area[int(P.WIN[0] * P.FS):int(P.WIN[1] * P.FS)].max())
        f0s = np.full(n, float(d["f0"]))
        floors["stationary"].append(D41.misfit_track(np.asarray(y, float), P.rerender(area_on_phase(c, f0s, peak), resp, g, n), f0s)["all"])
        for kind in D36.KINDS:
            f0c, _ = D36.contour(kind, i, n // CTRL + 1, CTRL / d9.FS, d["f0"])
            am, ym, rs, gm, fs = make_clip_moving(d9, d, f0c)
            fs = np.asarray(fs, float)[:n]
            fs = np.r_[fs, np.full(max(0, n - len(fs)), fs[-1])]
            pk = float(np.asarray(am, float)[int(P.WIN[0] * P.FS):int(P.WIN[1] * P.FS)].max())
            floors[kind].append(D41.misfit_track(np.asarray(ym, float)[:n], P.rerender(area_on_phase(c, fs, pk), rs, gm, n), fs)["all"])
        Zk, Hk = hb.tract_harmonics(resp, d["f0"], NP, P.KH if hasattr(P, "KH") else 62, P.FS)
        a_db, _ = P.harm_db(np.asarray(y, float), d["f0"])
        tgt, mask = np.zeros(62), np.zeros(62)
        k = min(len(a_db), 62)
        tgt[:k], mask[:k] = a_db[:k], 1
        C.append(c)
        rows.append(dict(Zk=Zk, Hk=Hk, tgt=tgt, mask=mask, f0=d["f0"], peak=peak, p=g.pressure, depth=g.depth_cm, length=g.length_cm))
    for k, v in floors.items():
        v = np.array(v)
        print(f"(b) floor {k:10s}: median {np.median(v):.2f} dB, 90th pct {np.percentile(v, 90):.2f}, max {v.max():.2f}")
    T = {k: torch.from_numpy(np.stack([np.asarray(r[k]) for r in rows])) for k in rows[0]}
    Ct = torch.from_numpy(np.stack(C))
    mean = torch.from_numpy(np.tile(np.stack(C).mean(0), (len(C), 1)))
    for name, cc in (("true cycle", Ct), ("mean pulse", mean)):
        a = hb.pulse_to_area(cc, T["peak"], NP)
        u, ok = hb.solve(a, T["Zk"], T["f0"], T["depth"], T["length"], T["p"], P.FS)
        m = hb.misfit(hb.radiated_db(u, T["Hk"], T["f0"], P.FS), T["tgt"], T["mask"]).numpy()
        print(f"(c) HB at the true pressure and peak, {name}: misfit median {np.median(m[ok.numpy()]):.2f} dB "
              f"(90th pct {np.percentile(m[ok.numpy()], 90):.2f}); converged {int(ok.sum())} / {len(ok)}")
