"""D-240 check (ii), smoke only (misfits not printed): D-222's L+F head on D-223's cached frames -> clip-mean shape -> render."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d223_area_pulse_probe as P  # noqa: E402
import d220_tract_emulator as E  # noqa: E402
import d222_cascade_derived as K  # noqa: E402

if __name__ == "__main__":
    from voice_analyser_synth.synth import interactive as isrc
    from voice_analyser_synth.synth import tube
    z = np.load(P.CACHE / "feat_eval_bi1.npz")
    h, off = z["h"].astype(np.float32), z["off"]
    hd = K._load_head("bi1", "LF", "cpu")
    me = P._meta("eval")
    d9 = P._d9(P.SETS["eval"][0])
    for i in [int(j) for j in np.flatnonzero(me["valid"] & (z["n"] > 0))[:3]]:
        raw = K._apply(*hd, h[off[i]:off[i + 1]], "cpu")
        p = E._params(raw.mean(0, keepdims=True))[0]
        p["con"] = float(raw[:, E.OUT_T.index("con")].mean() > 0.5)
        sh = E._shape(p)
        d = d9._draw(i)
        area, y, resp, g, _ = d9.make_clip(d)
        rp = isrc.tract_responses(sh, P.FS, sub_scale=g.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
        n = len(y)
        yt = P.rerender(np.asarray(area, float)[:n], resp, g, n)
        yp = P.rerender(np.asarray(area, float)[:n], rp, g, n)
        print(i, len(area), n, "TT identical:", bool(np.allclose(yt, y, atol=1e-9)), "PT finite:", bool(np.all(np.isfinite(yp))),
              f"L true {d['L']:.1f} pred {p['Ln']:.1f}; con {p['con']}")
