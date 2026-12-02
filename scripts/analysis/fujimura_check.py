r"""Mechanics check (no model; considering.md 2026-12-02, after D-170): murmur minus vowel band shape for Fujimura's
(1962, JASA 34(12), 1865-1875) fitted murmur pole-zero sets, our continuous models, and real Common Voice Korean frames,
all on the VQT's bins and restricted to the band his fits cover.

Fujimura's sets (talker KS, read from the paper's page images): /m/ Fig. 4 sample 28: poles 280 (60), 940 (30),
1240 (30), 1950 (300), 2560 (50), zero 980 (50); sample 36: poles 290 (30), 980 (40), 1360 (50), 1950 (300), 2300 (120),
zero 1170 (50); his /m/ correction: zeros on the negative real axis at 1000 and 2000 Hz, fitted up to 2300 Hz.
/n/ Fig. 3: poles 300 (30), 1050 (120), 1450 (100), 2000 (200), 2650 (100), 3300 (200), 3600 (200), zero 1600 (450);
his /n/ correction: fixed poles at 4500, 5000, 5500 and 7000 Hz (bandwidths not given: 200 Hz here), fitted up to
3100 Hz. These are transfer functions without source and radiation, as is a tube model's; the vowel reference is the
same for all: Story's /A i u E o/ through `tube.transfer` at Story's size.

Bands (Hz): 100-300, 300-1000, 1000-TOP, relative to the mean over 100-TOP, TOP = 2300 (/m/) or 3000 (/n/).

    python fujimura_check.py OUT_TXT
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

FUJ = {
    "m": [dict(poles=[(280, 60), (940, 30), (1240, 30), (1950, 300), (2560, 50)], zeros=[(980, 50)], real_zeros=[1000, 2000]),
          dict(poles=[(290, 30), (980, 40), (1360, 50), (1950, 300), (2300, 120)], zeros=[(1170, 50)], real_zeros=[1000, 2000])],
    "n": [dict(poles=[(300, 30), (1050, 120), (1450, 100), (2000, 200), (2650, 100), (3300, 200), (3600, 200),
                      (4500, 200), (5000, 200), (5500, 200), (7000, 200)], zeros=[(1600, 450)], real_zeros=[])],
}
TOP = {"m": 2300.0, "n": 3000.0}


def pz(f, poles, zeros, real_zeros=()):
    s = 2j * np.pi * f
    H = np.ones_like(s)
    for F, B in poles:
        p = -np.pi * B + 2j * np.pi * F
        H = H / ((1 - s / p) * (1 - s / np.conj(p)))
    for F, B in zeros:
        z = -np.pi * B + 2j * np.pi * F
        H = H * ((1 - s / z) * (1 - s / np.conj(z)))
    for r in real_zeros:
        H = H * (1 + s / (2 * np.pi * r))
    return H


def bands(d, f, top):
    m = (f >= 100) & (f < top)
    mean = d[..., m].mean(-1)
    return np.stack([d[..., (f >= lo) & (f < hi)].mean(-1) - mean for lo, hi in ((100, 300), (300, 1000), (1000, top))], -1)


def main(out: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import nose_ingredients as ni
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
    # real: Common Voice frames from D-170's cache (seed 2's voicing gate)
    import d170_murmur_probe as d

    cv = json.loads((d.CACHE / "cv_labels.json").read_text(encoding="utf-8"))
    cls = np.concatenate([np.array(r["cls"], int) for r in cv])
    pl = np.concatenate([np.array(r["place"], int) for r in cv])
    V = np.load(d.CACHE / "input.npz")["cv_v"].astype(np.float32)
    vp = np.load(d.CACHE / f"feat_{d.MODELS[1]}.npz")["cv_vp"]
    ok = np.isfinite(V).all(1) & (vp > 0.5)
    lines = ["murmur minus vowel, band shape (dB): 100-300 / 300-1000 / 1000-TOP, relative to the mean over 100-TOP"]
    for place, k in (("m", 0), ("n", 1)):
        top = TOP[place]
        ref = bands(np.array(vow), f, top).mean(0)
        lines.append(f"== /{place}/ (TOP {top:.0f} Hz)")
        for i, spec in enumerate(FUJ[place]):
            dm = 20 * np.log10(np.abs(pz(f, spec["poles"], spec["zeros"], spec["real_zeros"])))
            lines.append(f"  Fujimura set {i + 1}: " + " ".join(f"{x:+.1f}" for x in bands(dm, f, top) - ref))
        s = murmur.murmur_shape(place, spk)
        a = kl._controls([s], kl.OVERSAMPLE, None, True)[0][0]
        oral = tube.TubeShape(a, np.full(len(a), dx))
        j = br.port_junction(br.port_position_cm(s), len(a), dx)
        port = murmur.STH96_PORT_CM2[place]
        for name, H in (("model, current nose", br.murmur_transfer(f, oral, j, port, br.nasal(tube.STORY_LENGTH_CM, dx))),
                        ("model, Dang nose (variant E)", ni.murmur_H(f, oral, j, port, dx, walls=True, sinuses=ni.SINUSES, split=True, q=6.0))):
            lines.append(f"  {name}: " + " ".join(f"{x:+.1f}" for x in bands(20 * np.log10(np.abs(H)), f, top) - ref))
        mur = ok & (cls == 1) & (pl == k)
        vv = ok & (cls == 0)
        real = np.median(bands(V[mur], f, top), 0) - np.median(bands(V[vv], f, top), 0)
        lines.append(f"  real Common Voice /{place}/ ({mur.sum()} frames): " + " ".join(f"{x:+.1f}" for x in real))
    print("\n".join(lines))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
