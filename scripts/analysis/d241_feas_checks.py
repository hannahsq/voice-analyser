"""D-241 feasibility checks: (a) a phase-tracked misfit (harmonic k read along phi = 2 pi cumsum(f0) / FS over a
whole number of cycles in MEAS) equals D-223's misfit on stationary clips; (b) re-rendering a moving clip's own area
through its true tract reproduces D-236's cached audio. No predicted tract is used."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d223_area_pulse_probe as P  # noqa: E402
import d236_moving_f0 as D36  # noqa: E402
from d236_feas_render import make_clip_moving  # noqa: E402


def harm_track(y, f0s, t0=P.MEAS[0], t1=P.MEAS[1]):
    n0, n1 = int(t0 * P.FS), int(t1 * P.FS)
    ph = np.cumsum(f0s) / P.FS
    ph = ph - ph[n0]
    ncyc = int(np.floor(ph[n1 - 1]))
    n1 = n0 + int(np.searchsorted(ph[n0:n1], ncyc))
    K = int(P.FMAX / np.max(f0s[n0:n1]))
    A = np.abs(np.exp(-2j * np.pi * np.outer(np.arange(1, K + 1), ph[n0:n1])) @ y[n0:n1])
    return 20 * np.log10(A + 1e-12)


def mis_track(y, yh, f0s):
    d = harm_track(yh, f0s) - harm_track(y, f0s)
    d = d - d.mean()
    return float(np.sqrt(np.mean(d ** 2)))


if __name__ == "__main__":
    from voice_analyser_synth.synth.voice import CTRL
    from voice_analyser_synth.synth import tube
    from voice_analyser_synth.synth import interactive as isrc
    d9 = P._d9(P.SETS["eval"][0])
    ids = D36._ids()[:6]
    for i in ids:
        d = d9._draw(i)
        area, y, resp, g, _ = d9.make_clip(d)
        y = np.asarray(y, float)
        sh = tube.build_shape(0.0, 0.0, d["L"], area_scale=(d["L"] / tube.STORY_LENGTH_CM) ** 2)
        rn = isrc.tract_responses(sh, P.FS, sub_scale=g.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
        yn = P.rerender(np.asarray(area, float)[:len(y)], rn, g, len(y))
        a = P.misfit(y, yn, d["f0"])["all"]
        b = mis_track(y, yn, np.full(len(y), d["f0"]))
        line = f"clip {i}: stationary neutral-tract misfit D-223 {a:.4f} tracked {b:.4f}"
        for kind in D36.KINDS:
            n = int(d9.DUR * d9.FS)
            f0c, _ = D36.contour(kind, i, n // CTRL + 1, CTRL / d9.FS, d["f0"])
            ar, ym, rs, gm, f0s = make_clip_moving(d9, d, f0c)
            z = np.load(D36.CACHE / "clips" / kind / f"{i:05d}.npz")
            same = np.allclose(np.asarray(ym, np.float32), z["audio"], atol=0, rtol=0)
            yt = P.rerender(np.asarray(ar, float)[:n], rs, gm, n)
            f0s = np.asarray(f0s, float)[:n]
            line += f"; {kind}: cached audio identical {same}, TT {mis_track(np.asarray(ym, float), yt, f0s):.1e}"
        print(line, flush=True)
