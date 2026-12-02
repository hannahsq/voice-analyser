r"""Mechanics check (no model; after `fujimura_check.py`): which difference between our murmur pole-zero sets (the
continuous model, current nose, Story's size) and Fujimura's (1962) makes ours bright? Spectra rebuilt from the poles and
zeros, one feature swapped at a time; the same bands and vowel reference as `fujimura_check.py`.

    python fujimura_swap.py > reports/analysis/nose_ingredients/fujimura_swap.txt
"""
import sys

import numpy as np


def main():
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fujimura_check as fc
    from voice_analyser_synth.synth import branches as br
    from voice_analyser_synth.synth import kl, murmur, tube
    from vocal_analysis.features.vqt import bin_frequencies

    f = bin_frequencies()
    dx = kl.section_length()
    vow = []
    for v in ("A", "i", "u", "E", "o"):
        a = kl.uniform_areas(tube.build_shape(*tube.STORY_VOWELS[v], tube.STORY_LENGTH_CM))
        vow.append(20 * np.log10(np.abs(tube.transfer(f, tube.TubeShape(a, np.full(len(a), dx))))))
    spk = tube.TubeSpeaker(tube.STORY_LENGTH_CM, np.ones(44), 1.0, 1.0, 1.0, 1.0)
    nas = br.nasal(tube.STORY_LENGTH_CM, dx)
    for place in ("m", "n"):
        top = fc.TOP[place]
        ref = fc.bands(np.array(vow), f, top).mean(0)
        s = murmur.murmur_shape(place, spk)
        a = kl._controls([s], kl.OVERSAMPLE, None, True)[0][0]
        oral = tube.TubeShape(a, np.full(len(a), dx))
        j = br.port_junction(br.port_position_cm(s), len(a), dx)
        mu = br.murmur_poles(oral, j, murmur.STH96_PORT_CM2[place], nas, 7500.0)
        P = list(zip(mu.F, mu.B))
        Z = list(zip(mu.zeros_F, mu.zeros_B)) + [(mu.sinus_F, mu.sinus_B)]
        show = lambda name, P, Z: print(f"  {name}: " + " ".join(f"{x:+.1f}" for x in fc.bands(20 * np.log10(np.abs(fc.pz(f, P, Z))), f, top) - ref))  # noqa: E731
        print(f"== /{place}/ poles " + ", ".join(f"{F:.0f}({B:.0f})" for F, B in P) + "; zeros " + ", ".join(f"{F:.0f}({B:.0f})" for F, B in Z))
        show("ours, from its poles and zeros", P, Z)
        # 1: drop the pole nearest the sinus zero and the sinus zero (the ~450 Hz pair)
        k = int(np.argmin([abs(F - mu.sinus_F) for F, _ in P]))
        P1 = [p for i, p in enumerate(P) if i != k]
        Z1 = Z[:-1]
        show(f"  without the sinus pair ({P[k][0]:.0f} / {mu.sinus_F:.0f})", P1, Z1)
        # 2: Fujimura-like bandwidths: x3 on every pole above 1.5 kHz
        P2 = [(F, B * 3 if F > 1500 else B) for F, B in P]
        show("  poles above 1.5 kHz with bandwidths x3", P2, Z)
        # 3: first pole lowered to 280 Hz
        P3 = [(280.0, P[0][1])] + P[1:]
        show("  first pole at 280 Hz", P3, Z)
        # 4: all three
        P4 = [(280.0, P1[0][1])] + [(F, B * 3 if F > 1500 else B) for F, B in P1[1:]]
        show("  all three", P4, Z1)
    print("real Common Voice: /m/ +5.8 -3.2 -3.2; /n/ +5.7 -2.9 -2.9; Fujimura /m/ +4.3 -4.9 +1.4, +3.8 -3.4 -0.1; /n/ +4.3 -2.1 -2.0")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
