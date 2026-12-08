"""D-211: teacher v3.2's two training sets, train_v2 re-rendered at its own seed and stored settings.

  B   (train_v3b):  train_v2w (D-160's widening and off-line Ra) with the two source guards: CHIMERA's steady pulse on
                    25 % of non-interactive clips (`p_chimera_cascade`), and on 25 % of clips the source's anatomy drawn
                    at a length of its own (`p_source_length_indep`).
  B+I (train_v3bi): B with half the tube clips rendered through the interactive tube with the load's feedback on, the
                    choice and its draws in their own generator (`interactive_own_rng`), so a converted clip keeps B's
                    speaker, targets, f0 and timing. CHIMERA's area pulse on 75 % of converted clips, Rosenberg's on the
                    rest; train_v2's classic aspiration. Acoustic formant labels at the clip's mean voiced glottal area
                    (`interactive_acoustic_labels`). A converted clip whose coupled render oscillates (D-193's residual
                    against the same clip uncoupled, over 0.01) is replaced by its B version (meta "d211" "dropped").

Every new draw is from a generator of its own; `check` verifies the reproductions D-211 registers before rendering:
B with the guards at 0 is train_v2w's clip exactly, B+I with the conversion at 0 is B's, and converted clips keep B's
f0, length, targets and duration. Resumable (write_set skips finished shards).

    python scripts/analysis/d211_make_sets.py check
    python scripts/analysis/d211_make_sets.py time ARM N            (render N clips serially, timing; nothing written)
    python scripts/analysis/d211_make_sets.py render ARM OUT [WORKERS] [N_CLIPS] [SEED]    ARM: b | bi
"""

import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ROOT = HERE.parents[1]
N_CLIPS, SEED = 100_000, 2  # train_v2's size and seed
RESIDUAL_MAX = 0.01  # D-193
GUARDS = {"acoustic_labels": True, "p_chimera_cascade": 0.25, "p_source_length_indep": 0.25, "source_length_cm": (10.0, 20.0)}
CONVERT = {"interactive_own_rng": True, "p_interactive": 0.5, "p_interactive_coupled": 1.0, "interactive_coupled": True,
           "p_chimera_pulse": 0.75, "p_lf_pulse": 0.0, "interactive_chimera_noise_gain": None,
           "interactive_acoustic_labels": True}


def configs():
    from d160_make_set import D160, v2_config

    w = dataclasses.replace(v2_config(), **D160)
    b = dataclasses.replace(w, **GUARDS)
    bi = dataclasses.replace(b, **CONVERT)
    return w, b, bi


def generate_d211(i, cfg, seed):
    """`sampler.generate` with D-211's oscillation rule: a converted clip whose coupled render oscillates is replaced
    by the same clip without the conversion (its B version)."""
    from voice_analyser_synth.synth import interactive, sampler

    c = sampler.generate(i, cfg, seed)
    t = c.meta.get("tube") or {}
    if t.get("interactive") and t.get("feedback"):
        u = sampler.generate(i, dataclasses.replace(cfg, interactive_coupled=False), seed, labels=False)
        r = interactive.residual_oscillation(c.audio, u.audio)
        c.meta["d211"]["residual"] = float(r)
        if r > RESIDUAL_MAX:
            b = sampler.generate(i, dataclasses.replace(cfg, p_interactive=0.0), seed)
            b.meta.setdefault("d211", {}).update(dropped=True, residual=float(r))
            return b
    return c


def _same(a, b, keys=None):
    if not np.array_equal(a.audio, b.audio):
        return False
    return all(np.array_equal(a.labels[k], b.labels[k], equal_nan=True) for k in (keys or b.labels))


def cmd_check():
    from voice_analyser_synth.synth import sampler

    w, b, bi = configs()
    b0 = dataclasses.replace(b, p_chimera_cascade=0.0, p_source_length_indep=0.0)
    bi0 = dataclasses.replace(bi, p_interactive=0.0)
    n_conv = n_tube = 0
    for i in range(24):
        cw, cb0 = sampler.generate(i, w, SEED), sampler.generate(i, b0, SEED)
        assert _same(cb0, cw, keys=[k for k in cw.labels]), f"clip {i}: B with the guards at 0 isn't train_v2w's"
        cb = sampler.generate(i, b, SEED)
        assert _same(sampler.generate(i, bi0, SEED), cb), f"clip {i}: B+I with the conversion at 0 isn't B's"
        tube = cb.meta["tract"] == "tube"
        n_tube += tube
        if not tube:
            continue
        conv = sampler._interactive_draw(bi, SEED, i)
        if not conv:
            assert _same(sampler.generate(i, bi, SEED), cb), f"clip {i}: unconverted tube clip differs from B"
            print(i, "tube, not converted: B's clip", flush=True)
            continue
        n_conv += 1
        c = sampler.generate(i, bi, SEED)
        assert len(c.audio) == len(cb.audio), f"clip {i}: duration"
        for k in ("f0", "voiced", "length_cm"):
            assert np.array_equal(c.labels[k], cb.labels[k]), f"clip {i}: {k} moved"
        assert all(x["q1"] == y["q1"] and x["q2"] == y["q2"] and x["length_cm"] == y["length_cm"]
                   for x, y in zip(c.meta["tube"]["targets"], cb.meta["tube"]["targets"])), f"clip {i}: targets moved"
        d = c.meta["d211"]
        print(i, f"tube, converted ({c.meta['tube']['pulse']}): f0, length, targets, duration kept; strength "
              f"{d['strength']:.3f}, F1-F4 shift {np.round(d['shift_cents'], 0)} c", flush=True)
    print(f"check passed ({n_tube} tube clips of 24, {n_conv} converted)")


def cmd_time(arm, n):
    _, b, bi = configs()
    cfg = {"b": b, "bi": bi}[arm]
    t0 = time.perf_counter()
    kinds = {}
    for i in range(n):
        t1 = time.perf_counter()
        c = generate_d211(i, cfg, SEED)
        t = c.meta.get("tube") or {}
        k = "dropped" if (c.meta.get("d211") or {}).get("dropped") else "interactive" if t.get("interactive") else c.meta["tract"]
        kinds.setdefault(k, []).append(time.perf_counter() - t1)
    tot = time.perf_counter() - t0
    print(f"{arm}: {n} clips in {tot:.0f} s ({tot / n:.2f} s per clip, one process)")
    for k, v in kinds.items():
        print(f"  {k}: {len(v)} clips, {np.mean(v):.2f} s each")


def cmd_render(arm, out, workers, n_clips, seed):
    from voice_analyser_synth.synth.shards import write_set

    _, b, bi = configs()
    purpose = {"b": "D-211 B: train_v2w with the source guards (CHIMERA in the cascade 25 %, independent source length 25 %)",
               "bi": "D-211 B+I: B with half the tube clips interactive coupled (CHIMERA 75 %, Rosenberg 25 %), acoustic labels"}
    write_set(out, n_clips, {"b": b, "bi": bi}[arm], seed=seed, workers=workers, generator=generate_d211,
              extra_index={"purpose": purpose[arm]}, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        cmd_check()
    elif cmd == "time":
        cmd_time(sys.argv[2], int(sys.argv[3]))
    else:
        cmd_render(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 24,
                   int(sys.argv[5]) if len(sys.argv) > 5 else N_CLIPS, int(sys.argv[6]) if len(sys.argv) > 6 else SEED)
