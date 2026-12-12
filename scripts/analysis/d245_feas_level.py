"""D-245 feasibility (cited as seen): the estimated-level path. On 12 evaluation clips x 4 versions, re-render at the
nominal glottis for a length (d202.nominal_glottis: pressure 7,750, peak area, glottal length, depth and subglottal
scale from the length): (a) the true 256-point cycle with the true tract at the nominal glottis for the TRUE length
(the convention's own cost; printed); (b) predicted pulse and predicted tract at the nominal glottis for the PREDICTED
length (runs and is finite; not printed)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))


def main():
    import d223_area_pulse_probe as P
    import d220_tract_emulator as E
    import d236_moving_f0 as D36
    import d241_moving_tract as D41
    import d243_a3_pulse_head as H
    import d228_unnormalised_head as D8
    from d202_resynth_source import nominal_glottis
    from voice_analyser_synth.synth import interactive as isrc
    from voice_analyser_synth.synth.voice import CTRL
    from d236_feas_render import make_clip_moving
    ids = D41._ids()[:12]
    pars = D41._params(D41._states())
    Te = dict(np.load(ROOT / "cache/d244/truth_eval.npz"))
    z = np.load(ROOT / "cache/d244/head_bi1_W1_LS1_s243.npz")
    tru = D8._shape(np.nan_to_num(Te["area"]))
    d9 = P._d9(P.SETS["eval"][0])
    n = int(d9.DUR * d9.FS)
    tt, tt_true, pp_ok = [], [], 0
    for i in ids:
        d = d9._draw(i)
        for v in D41.VERSIONS:
            if v == "stationary":
                area, y, resp, g, shape = d9.make_clip(d)
                f0s = np.full(n, float(d["f0"]))
            else:
                f0c, _ = D36.contour(v, i, n // CTRL + 1, CTRL / d9.FS, d["f0"])
                area, y, resp, g, f0s = make_clip_moving(d9, d, f0c)
                f0s = np.asarray(f0s, float)[:n]
                f0s = np.r_[f0s, np.full(max(0, n - len(f0s)), f0s[-1])]
            y = np.asarray(y, float)[:n]
            gT = nominal_glottis(float(d["L"]))
            rT = isrc.tract_responses(D41._true_shape(d), P.FS, sub_scale=gT.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
            tt.append(D41.misfit_track(y, P.rerender(H._area_on_phase(tru[i], f0s, gT.peak_area_cm2), rT, gT, n), f0s)["all"])
            tt_true.append(D41.misfit_track(y, P.rerender(H._area_on_phase(tru[i], f0s, float(Te["peak"][i])), resp, g, n), f0s)["all"])
            p = pars[(v, "bi1")][i]
            gP = nominal_glottis(float(p["Ln"]))
            rP = isrc.tract_responses(E._shape(p), P.FS, sub_scale=gP.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
            pp = D41.misfit_track(y, P.rerender(H._area_on_phase(D8._shape(z[f"est_{v}"][i:i + 1])[0], f0s, gP.peak_area_cm2), rP, gP, n), f0s)["all"]
            pp_ok += int(np.isfinite(pp))
    print(f"truth cycle + true tract: at the true glottis median {np.median(tt_true):.2f} dB; at the nominal glottis "
          f"(true length) median {np.median(tt):.2f}, max {np.max(tt):.2f} dB; estimated-level PP finite {pp_ok} / {len(tt)}")


if __name__ == "__main__":
    main()
