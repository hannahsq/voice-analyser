"""D-236 feasibility (ii), not a record: 24 evaluation draws x {vibrato, glide}. The four sets' distance from the
stationary twin's D-235 features (true f0), standardised per column by D-235's evaluation spread (short framing at the
true f0), for: the clip's median f0 (D-235 as it is), the true phase track, and the trunk's (B+I seed 1) phase track
from its per-frame f0. Also the trunk's per-frame f0 error on the moving clips. GPU for the trunk pass (short)."""
import os
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
NCLIP = 24


def trunk_f0_track(m, y, n, P):
    from vocal_analysis.features.vqt import HOP
    nf_ = int(P.FADE * P.FS)
    fade = 0.5 - 0.5 * np.cos(np.pi * np.arange(nf_) / nf_)
    x = y.copy()
    x[:nf_] *= fade
    x[-nf_:] *= fade[::-1]
    r = m.file(x.astype(np.float32))
    f = np.asarray(r["f0"], float)
    ok = (r["voiced_p"] > 0.5) & (f > 0)
    tf = np.arange(len(f)) * HOP
    lf = np.interp(np.arange(n), tf[ok], np.log(f[ok]))
    return np.exp(lf), tf, f, ok


def smooth(f, win=0.05):
    """Moving average of log f0 over win seconds (Hann), keeping 5-6 Hz vibrato (gain about 0.8 at 5.5 Hz)."""
    m = int(win * 16000) | 1
    w = np.hanning(m + 2)[1:-1]
    w /= w.sum()
    lf = np.log(f)
    pad = np.r_[np.full(m, lf[0]), lf, np.full(m, lf[-1])]
    return np.exp(np.convolve(pad, w, "same")[m:-m])


def main():
    import d223_area_pulse_probe as P
    import d225_hb_pulse_head as R
    import d231_phase_feature_probe as D31
    import d234_short_frames as D34
    import d235_all_short_frames as D35
    import d236_phase_track as PF
    from d236_feas_render import contour, make_clip_moving
    from voice_analyser_synth.synth.voice import CTRL
    from vocal_analysis.device import DeviceConfig, setup_device
    d203m = P._d203()
    dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
    tm = d203m.V31(P.CKPT["bi1"], dev)
    d9 = P._d9(P.SETS["eval"][0])
    ids = np.flatnonzero(P._meta("eval")["valid"])[:NCLIP]
    rng = np.random.default_rng(236)
    lag = float(np.load(D31.CACHE / "feat_train.npz")["lag"])
    n = int(d9.DUR * d9.FS)
    c = n // CTRL + 1
    K = R.KH
    F35 = np.load(ROOT / "cache/d235/feat_eval.npz")
    F34 = np.load(ROOT / "cache/d234/feat_eval.npz")
    sd = {"PD": np.nanstd(F34["pds_bi1"], 0), "RPS": np.nanstd(F35["rps_true"], 0), "ST": np.nanstd(F35["st_true"], 0),
          "CC": np.nanstd(F35["cc_true"], 0)}
    for s in sd:
        sd[s][sd[s] < 1e-9] = np.inf
    rows, f0err, slew = {}, {}, {}

    def d35(y, f0):
        r, s_, cc_ = D35.clip_short(y, f0, K, lag)
        return {"PD": D34.pd_short(y, f0, K), "RPS": r, "ST": s_, "CC": cc_}

    def dist(a, b, s):
        return np.nan if a is None or b is None else float(np.sqrt(np.mean(((a - b) / sd[s]) ** 2)))

    for i in ids:
        d = d9._draw(int(i))
        _, y0, *_ = d9.make_clip(d)
        ref = d35(y0, d["f0"])
        # stationary twin at the trunk's own phase track (D-235's equivalent, per-frame f0)
        ft0, *_ = trunk_f0_track(tm, y0, n, P)
        med0 = float(np.median(ft0[int(P.MEAS[0] * P.FS):int(P.MEAS[1] * P.FS)]))
        for tag, f in (("trunk median f0", d35(y0, med0)), ("trunk phase track", PF.all_sets(y0, ft0, K, lag))):
            for s in ref:
                rows.setdefault(("stationary", f"{s} {tag}"), []).append(dist(f[s], ref[s], s))
        for kind in ("vibrato", "drift", "fast"):
            _, y, _, _, f0s = make_clip_moving(d9, d, contour(kind, c, CTRL / d9.FS, d["f0"], rng))
            f0s = np.r_[f0s, np.full(max(0, n - len(f0s)), f0s[-1])][:n]
            med = float(np.median(f0s[int(P.MEAS[0] * P.FS):int(P.MEAS[1] * P.FS)]))
            ftr, tf, fr, ok = trunk_f0_track(tm, y, n, P)
            w = ok & (tf >= P.MEAS[0] * P.FS) & (tf < P.MEAS[1] * P.FS)
            f0err.setdefault(kind, []).extend(list(np.abs(1200 * np.log2(fr[w] / f0s[np.minimum(tf[w], n - 1)]))))
            sl_ = 12 * np.abs(np.gradient(np.log2(f0s))) * P.FS
            slew.setdefault(kind, []).extend(list(sl_[np.minimum(tf[w], n - 1)]))
            for tag, f in (("median f0", d35(y, med)), ("true phase track", PF.all_sets(y, f0s, K, lag)),
                           ("trunk phase track", PF.all_sets(y, ftr, K, lag))):
                for s in ref:
                    rows.setdefault((kind, f"{s} {tag}"), []).append(dist(f[s], ref[s], s))
    for k, v in f0err.items():
        v, sw = np.array(v), np.array(slew[k])
        print(f"trunk f0 error on {k} clips (per frame, inside the window): median {np.median(v):.1f} cents, "
              f"90 % {np.quantile(v, 0.9):.1f}; by true slew (st/s): " + "; ".join(
                  f"{lo}-{hi} n {int(((sw >= lo) & (sw < hi)).sum())} median {np.median(v[(sw >= lo) & (sw < hi)]):.1f} "
                  f"90 % {np.quantile(v[(sw >= lo) & (sw < hi)], 0.9):.1f}"
                  for lo, hi in ((0, 5), (5, 15), (15, 30), (30, 99)) if ((sw >= lo) & (sw < hi)).sum() > 5))
    print("distance from the stationary twin's D-235 features (true f0), per column / D-235's evaluation spread (RMS);"
          " D-235's own movement at the trunks' clip f0 was about 0.05-0.07")
    for k, v in rows.items():
        print(f"  {k[0]:10s} {k[1]:24s} median {np.nanmedian(v):.3f}  90 % {np.nanquantile(v, 0.9):.3f}")


if __name__ == "__main__":
    main()
