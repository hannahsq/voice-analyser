# Cited by D-205's feasibility note as scratchpad/qcp_proto.py; moved here 2026-12-08, unchanged.
"""Feasibility only (not a registered experiment): QCP-FB as a frame-wise inverse filter beside IAIF, on D-016-style
synthetic vowels (development vowels, kept out of any registered grid)."""
import sys
import numpy as np
sys.path.insert(0, "tests")


def qcp_inverse(x, f0_mean, fs=16000, order=18, dq=0.3, frame_s=0.030, preemph=0.97, gci=None):
    from scipy.signal import butter, sosfiltfilt
    from voice_analyser_bench.eval.qcp import fb_wlp, qcp_weights, sedreams
    from voice_analyser_synth.resynth import inverse
    x = sosfiltfilt(butter(2, 40.0, "highpass", fs=fs, output="sos"), np.asarray(x, float))
    if gci is None:
        gci = sedreams(x, fs, f0_mean)
    w = qcp_weights(len(x), gci, fs, dq=dq)
    xp = np.r_[x[0], x[1:] - preemph * x[:-1]]
    n_frames = len(x) // inverse.HOP + 1
    half = int(round(frame_s * fs / 2))
    pad = np.pad(xp, (half, half)); wp = np.pad(w, (half, half), constant_values=w.min())
    polys = np.zeros((n_frames, order + 1)); polys[:, 0] = 1.0
    energy = np.zeros(n_frames)
    for i in range(n_frames):
        c = i * inverse.HOP + half
        seg, ws = pad[c - half:c + half], wp[c - half:c + half]
        energy[i] = float(seg @ seg)
        if energy[i] > 0:
            a = fb_wlp(seg, ws, order)
            if a is not None:
                polys[i, 1:] = a
    active = energy > 1e-3 * energy.max()
    polys = inverse._dc_normalise(polys, active)
    return inverse.ola_fir(x, polys), polys


def main():
    import test_resynth as T
    from voice_analyser_synth.resynth import inverse, render
    from voice_analyser_synth.synth.glottal import source_h_db
    vowels = {"a-ish": [760.0, 1300.0, 2550.0], "e-ish": [480.0, 1900.0, 2650.0], "o-ish": [520.0, 950.0, 2500.0]}
    rd = 1.1
    true = source_h_db(np.array([rd]), 8)[0]
    print(f"Rd {rd}: true H1-H2 {true[0] - true[1]:.2f} dB")
    print(f"{'vowel':6} {'f0':>4} | " + " | ".join(f"{m:>18}" for m in ("IAIF", "QCP-FB dq0.3", "QCP-FB dq0.7", "tracks (true)")))
    for vn, F in vowels.items():
        for f0 in (110, 160, 220, 260, 300, 350, 400, 500):
            x, f, b = T._vowel(float(f0), np.array(F), rd)
            n = len(x) // 160 + 1
            tr = np.tile(f[:4], (n, 1))
            outs = {"IAIF": inverse.iaif(x)[0],
                    "QCP-FB dq0.3": qcp_inverse(x, f0, dq=0.3)[0],
                    "QCP-FB dq0.7": qcp_inverse(x, f0, dq=0.7)[0],
                    "tracks (true)": inverse.track_inverse(x, np.tile(f, (n, 1)), np.tile(b, (n, 1)), upper=False)}
            cells = []
            for m, s in outs.items():
                h = np.median(T._harmonics(s, f0), axis=0)
                d12 = (h[0] - h[1]) - (true[0] - true[1])
                q = render.source_qc(s, np.full(n, float(f0)), T._steady(n), tr)
                beta = np.nanmedian(q["tract_left"])
                cells.append(f"dH12 {d12:+6.1f} b {beta:+5.2f}")
            print(f"{vn:6} {f0:4d} | " + " | ".join(f"{c:>18}" for c in cells), flush=True)


if __name__ == "__main__":
    main()
