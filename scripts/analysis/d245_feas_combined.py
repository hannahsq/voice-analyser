"""D-245 feasibility (cited as seen): can D-241's predicted tract and D-244's predicted pulse be combined in one re-render?
On 12 evaluation clips, four versions: (a) the exact area with the true tract reproduces the clip (D-241's TT);
(b) PT and TP recomputed in the combined code path match D-241's and D-244's cached scores; (c) PP runs and is
finite. PP's values are not printed."""
import json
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
    from voice_analyser_synth.synth import interactive as isrc
    from voice_analyser_synth.synth.voice import CTRL
    from d236_feas_render import make_clip_moving
    ids = D41._ids()[:12]
    D41.SMOKE_N = None
    pars = D41._params(D41._states())
    Te = dict(np.load(ROOT / "cache/d244/truth_eval.npz"))
    head = "bi1_W1_LS1_s243"
    z = np.load(ROOT / f"cache/d244/head_{head}.npz")
    d9 = P._d9(P.SETS["eval"][0])
    n = int(d9.DUR * d9.FS)
    worst = {"TT": 0.0, "PT": 0.0, "TP": 0.0}
    pp_ok = 0
    for i in ids:
        d = d9._draw(i)
        s41 = json.loads((ROOT / f"cache/d241/score/{i:05d}.json").read_text())
        s44 = json.loads((ROOT / f"cache/d244/score/{i:05d}.json").read_text())
        for v in D41.VERSIONS:
            if v == "stationary":
                area, y, resp, g, _ = d9.make_clip(d)
                f0s = np.full(n, float(d["f0"]))
            else:
                f0c, _ = D36.contour(v, i, n // CTRL + 1, CTRL / d9.FS, d["f0"])
                area, y, resp, g, f0s = make_clip_moving(d9, d, f0c)
                f0s = np.asarray(f0s, float)[:n]
                f0s = np.r_[f0s, np.full(max(0, n - len(f0s)), f0s[-1])]
            y = np.asarray(y, float)[:n]
            a = np.asarray(area, float)[:n]
            rt = isrc.tract_responses(E._shape(pars[(v, "bi1")][i]), P.FS, sub_scale=g.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
            ap = H._area_on_phase(D8._shape(z[f"est_{v}"][i:i + 1])[0], f0s, float(Te["peak"][i]))
            tt = D41.misfit_track(y, P.rerender(a, resp, g, n), f0s)["all"]
            pt = D41.misfit_track(y, P.rerender(a, rt, g, n), f0s)["all"]
            tp = D41.misfit_track(y, P.rerender(ap, resp, g, n), f0s)["all"]
            pp = D41.misfit_track(y, P.rerender(ap, rt, g, n), f0s)["all"]
            worst["TT"] = max(worst["TT"], tt)
            worst["PT"] = max(worst["PT"], abs(pt - s41[v]["bi1_PT"]["all"]))
            worst["TP"] = max(worst["TP"], abs(tp - s44[v][head]))
            pp_ok += int(np.isfinite(pp))
    print(f"clips {len(ids)} x 4 versions: TT max {worst['TT']:.2e} dB; |PT - D-241| max {worst['PT']:.2e}; "
          f"|TP - D-244| max {worst['TP']:.2e}; PP finite {pp_ok} / {4 * len(ids)}")


if __name__ == "__main__":
    main()
