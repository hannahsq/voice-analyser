"""Not a record (feasibility for a follow-up): (1) on synthetic evaluation clips, how far inverting the waveform's
polarity moves the phase heads' OQ; (2) on Saarbrücken's dev speech, the polarity of the LPC residual's peaks at the
EGG's closures (the excitation's sign), without the heads or OQ_EGG."""
import sys

import numpy as np

sys.path.insert(0, "scripts/analysis")


def synthetic():
    import d237_channel_aug as A
    import d223_area_pulse_probe as P
    import d225_hb_pulse_head as RR
    import d228_unnormalised_head as D8
    import d231_phase_feature_probe as D31
    import d227_true_area_head as T7
    import d224_pulse_sources as Q
    lag = float(np.load(D31.CACHE / "feat_train.npz")["lag"])
    F0 = dict(np.load("cache/d233/f0_eval.npz"))
    me = P._meta("eval")
    ids = np.flatnonzero(me["valid"] & np.isfinite(F0["f0_bi1"]))[:150]
    tru = T7._truth("eval")["area"][ids]
    for sign in (1, -1):
        rows = [A._sets(sign * np.load(P.CACHE / "eval" / f"{i:05d}.npz")["audio"].astype(float), float(F0["f0_bi1"][i]), lag)
                for i in ids]
        f = {k: np.array([r[j] if r[j] is not None else np.full(d, np.nan) for r in rows])
             for j, (k, d) in enumerate(A._dims())}
        H = Q._arm_X("eval", "H_bi1")[ids]
        X = np.c_[H, f["rps"], f["pd"], f["st"], f["cc"]]
        e = np.mean([A.estimate(p, X) for p in ("cache/d237/heads/H_bi1_ALL.pt", "cache/d237/heads/H_bi1_ALL2.pt")], 0)
        oq = RR.oq128(D8._shape(np.nan_to_num(e)))
        if sign == 1:
            base = oq
        r2 = P._r2(RR.oq128(tru), oq)
        print(f"synthetic, polarity {sign:+d}: R^2 OQ {r2:.3f}; OQ mean {oq.mean():.3f}; shift from +1: median "
              f"{np.median(oq - base):+.3f}, |.| {np.median(np.abs(oq - base)):.3f}")


def real():
    import d238_prereg as G
    from voice_analyser_bench.eval.closed_phase import _lpc_residual, egg_instants, speech_lag
    signs = []
    for a, person, sex in G.recordings():
        x, fs = G.read_nsp(G.ROOT / a / "vowels" / f"{a}-a_n.nsp")
        egg, _ = G.read_nsp(G.ROOT / a / "vowels" / f"{a}-a_n-egg.egg")
        e = egg_instants(egg, fs)
        if len(e["gci"]) < 20:
            continue
        d = speech_lag(x, e["gci"], fs)
        r = _lpc_residual(x.astype(float), fs, int(fs / 1000) + 2)
        g = e["gci"] + d
        g = g[(g > 50) & (g < len(r) - 50)]
        w = int(0.0003 * fs)
        pk = [r[i - w:i + w + 1][np.argmax(np.abs(r[i - w:i + w + 1]))] for i in g]
        signs.append(np.sign(np.median(pk)))
    s = np.array(signs)
    print(f"real /a/ normal pitch: {len(s)} speakers; residual peak at EGG closure negative in {int((s < 0).sum())}, positive in {int((s > 0).sum())}")


def synth_sign():
    import d223_area_pulse_probe as P
    import d223_area_pulse_probe as P2
    from voice_analyser_bench.eval.closed_phase import _lpc_residual
    F0 = dict(np.load("cache/d233/f0_eval.npz"))
    me = P._meta("eval")
    ids = np.flatnonzero(me["valid"])[:40]
    s = []
    for i in ids:
        y = np.load(P.CACHE / "eval" / f"{i:05d}.npz")["audio"].astype(float)
        r = _lpc_residual(y, 16000, 18)
        seg = r[4000:14000]
        s.append(np.sign(np.percentile(seg, 99.9) + np.percentile(seg, 0.1)))  # the larger excursion's sign
    s = np.array(s)
    print(f"synthetic: residual's largest excursions negative in {int((s < 0).sum())} of {len(s)} clips")


if __name__ == "__main__":
    synthetic()
    synth_sign()
    real()
