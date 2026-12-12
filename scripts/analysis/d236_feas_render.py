"""D-236 feasibility (i), not a record: moving-f0 renders of D-223's evaluation draws. The renderer with a constant
contour against D-223's cached audio (should be identical), the render time, and vibrato / glide renders."""
import sys
import time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))


def contour(kind, n_ctrl, ctrl_s, f0, rng):
    t = np.arange(n_ctrl) * ctrl_s
    if kind == "const":
        c = np.zeros(n_ctrl)
    elif kind == "vibrato":
        c = 100.0 * np.sin(2 * np.pi * 5.5 * t + rng.uniform(0, 2 * np.pi))
    elif kind in ("glide", "drift"):  # slow drift: +-1.5 semitones over the clip (1-4 st/s in the draft)
        c = 300.0 * (t / t[-1] - 0.5) * rng.choice([-1, 1])
    else:  # fast: one raised-cosine transition of d semitones, peak slew a fraction of Xu & Sun's maximum
        d = rng.uniform(1.0, 7.0)
        up = rng.random() < 0.5
        vmax = 10.8 + 5.6 * d if up else 8.9 + 6.2 * d      # st/s (Xu & Sun 2002), as peak slew here
        v = rng.uniform(0.3, 1.0) * vmax
        T = np.pi * d / (2 * v)
        tc = 0.575 + rng.uniform(-0.1, 0.1)
        s_ = np.clip((t - (tc - T / 2)) / T, 0.0, 1.0)
        c = 100.0 * d * ((1 - np.cos(np.pi * s_)) / 2 - 0.5) * (1 if up else -1)
    return f0 * 2 ** (c / 1200)


def make_clip_moving(d9, d, f0_ctrl):
    from voice_analyser_synth.synth import coupling, tube
    from voice_analyser_synth.synth import interactive as isrc
    from voice_analyser_synth.synth.voice import CTRL, Trajectories, _per_sample
    L = d["L"]
    shape = tube.build_shape(d["q1"], d["q2"], L, area_scale=(L / tube.STORY_LENGTH_CM) ** 2)
    g = coupling.sample_glottis(np.random.default_rng(d["glottis_rng"]), L)
    resp = isrc.tract_responses(shape, d9.FS, sub_scale=g.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
    n = int(d9.DUR * d9.FS)
    c = n // CTRL + 1
    e = np.zeros((c, 0))
    traj = Trajectories(np.asarray(f0_ctrl, float), np.full(c, float(d["rd"])), np.ones(c), np.zeros(c), np.zeros(c),
                        e, e, e, e, ra_factor=None, source_coefs=None, source_te=None)
    rng = np.random.default_rng([d9.SEED, d["i"], 2])
    if d["family"] == "rosenberg":
        area = isrc.glottal_area_track(traj, g, d["sq"], rng, closure=d["closure"], ret=d["ret"])["area"]
    elif d["family"] == "lf":
        area = isrc.glottal_area_track(traj, g, None, rng)["area"]
    else:
        from voice_analyser_synth.synth import chimera_source
        from voice_analyser_synth.synth.chimera_source import CM_H2O, ChimeraSource
        from voice_analyser_synth.synth.kl_set import chimera_body_scale
        src = ChimeraSource.from_voice(g.pressure / CM_H2O, breathiness=d["breath"], tension=d["tension"],
                                       body_scale=chimera_body_scale(L)).steady()
        f0_s = _per_sample(np.asarray(f0_ctrl, float))
        f0_s = np.r_[f0_s, np.full(max(0, n - len(f0_s)), f0_s[-1])][:n]
        area = chimera_source.area_track(f0_s, g.pressure, src, d9.FS, seed=d["chim_seed"])["area"]
    area = np.asarray(area, float)[:n]
    r = isrc.render(area, [resp], np.zeros(c, np.int64), np.zeros(c), g, CTRL, d9.FS, True)
    return area, r["pressure"][:n], resp, g, _per_sample(np.asarray(f0_ctrl, float))


def main():
    import d223_area_pulse_probe as P
    from voice_analyser_synth.synth.voice import CTRL
    d9 = P._d9(P.SETS["eval"][0])
    me = P._meta("eval")
    ids = np.flatnonzero(me["valid"])[:12]
    rng = np.random.default_rng(236)
    n = int(d9.DUR * d9.FS)
    c = n // CTRL + 1
    for i in ids:
        d = d9._draw(int(i))
        y0 = np.load(P.CACHE / "eval" / f"{i:05d}.npz")["audio"].astype(np.float64)
        t0 = time.time()
        a1, y1, *_ = d9.make_clip(d)
        t_ref = time.time() - t0
        _, yc, *_ = make_clip_moving(d9, d, contour("const", c, CTRL / d9.FS, d["f0"], rng))
        row = [f"{i:5d} {d['family']:9s} f0 {d['f0']:5.0f}: make_clip {t_ref:5.2f} s; |cached - make_clip| "
               f"{np.max(np.abs(y0 - y1[:len(y0)])):.1e}; |const - make_clip| {np.max(np.abs(yc - y1)):.1e}"]
        for kind in ("vibrato", "glide"):
            t0 = time.time()
            a, y, _, _, fs_ = make_clip_moving(d9, d, contour(kind, c, CTRL / d9.FS, d["f0"], rng))
            row.append(f"{kind} {time.time() - t0:4.2f} s (f0 {fs_.min():.0f}-{fs_.max():.0f}, finite "
                       f"{np.all(np.isfinite(y))}, peak area {a.max():.3f} vs {a1.max():.3f})")
        print("; ".join(row), flush=True)


if __name__ == "__main__":
    main()
