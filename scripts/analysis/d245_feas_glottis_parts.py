"""D-245 feasibility (cited as seen): which part of the nominal glottis costs? 30 evaluation clips (ids 12-41), stationary
and drift. The true 256-point cycle with the true tract, re-rendered at the true glottis with one part swapped for the
nominal glottis's (for the true length): peak area; lung pressure; geometry (glottal length, depth, subglottal scale,
gap offset); and all of them."""
import dataclasses
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))


def main():
    import d223_area_pulse_probe as P
    import d236_moving_f0 as D36
    import d241_moving_tract as D41
    import d243_a3_pulse_head as H
    import d228_unnormalised_head as D8
    from d202_resynth_source import nominal_glottis
    from voice_analyser_synth.synth import interactive as isrc
    from voice_analyser_synth.synth.voice import CTRL
    from d236_feas_render import make_clip_moving
    ids = D41._ids()[12:42]
    Te = dict(np.load(ROOT / "cache/d244/truth_eval.npz"))
    tru = D8._shape(np.nan_to_num(Te["area"]))
    d9 = P._d9(P.SETS["eval"][0])
    n = int(d9.DUR * d9.FS)
    R = {k: [] for k in ("true", "peak", "pressure", "geometry", "all")}
    fam = []
    for i in ids:
        d = d9._draw(i)
        for v in ("stationary", "drift"):
            if v == "stationary":
                area, y, resp, g, _ = d9.make_clip(d)
                f0s = np.full(n, float(d["f0"]))
            else:
                f0c, _ = D36.contour(v, i, n // CTRL + 1, CTRL / d9.FS, d["f0"])
                area, y, resp, g, f0s = make_clip_moving(d9, d, f0c)
                f0s = np.asarray(f0s, float)[:n]
                f0s = np.r_[f0s, np.full(max(0, n - len(f0s)), f0s[-1])]
            y = np.asarray(y, float)[:n]
            gN = nominal_glottis(float(d["L"]))
            pk_t, pk_n = float(Te["peak"][i]), gN.peak_area_cm2

            def go(gg, pk):
                r = isrc.tract_responses(D41._true_shape(d), P.FS, sub_scale=gg.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
                return D41.misfit_track(y, P.rerender(H._area_on_phase(tru[i], f0s, pk), r, gg, n), f0s)["all"]
            geo = dict(length_cm=gN.length_cm, depth_cm=gN.depth_cm, sub_scale=gN.sub_scale, gap_offset=gN.gap_offset)
            R["true"].append(go(g, pk_t))
            R["peak"].append(go(g, pk_n))
            R["pressure"].append(go(dataclasses.replace(g, pressure=gN.pressure), pk_t))
            R["geometry"].append(go(dataclasses.replace(g, **geo), pk_t))
            R["all"].append(go(gN, pk_n))
            fam.append(d["family"])
    fam = np.array(fam)
    for k, x in R.items():
        x = np.array(x)
        print(f"{k:9s} median {np.median(x):.2f}, q90 {np.quantile(x, .9):.2f}; " + ", ".join(f"{f} {np.median(x[fam == f]):.2f}" for f in np.unique(fam)))


if __name__ == "__main__":
    main()
