r"""Exploratory, after D-238's result: the first-harmonic polarity check (`d238_polarity_h1.py`) on the other EGG
corpora, as a check of the reasoning. ARCTIC (bdl, jmk, slt; orig/ 32 kHz, channel 0 speech, channel 1 EGG) and
PTDB-TUG dev speakers (MIC and LAR). Running speech, so the measure uses steady stretches: at least 15 consecutive
EGG cycles (`egg_instants`) whose periods vary by under 5 % (CV), the first harmonic at their median f0."""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
N_FILES = 25


def stretches(e, fs, min_cycles=15, cv=0.05):
    g, nx = e["gci"], e["next_gci"]
    out, start = [], 0
    for k in range(1, len(g) + 1):
        if k == len(g) or g[k] != nx[k - 1]:
            run = slice(start, k)
            T = (nx[run] - g[run]).astype(float)
            if k - start >= min_cycles and T.std() / T.mean() < cv:
                out.append((int(g[start]), int(nx[k - 1]), fs / float(np.median(T))))
            start = k
    return out


def angles(x, egg, fs):
    from voice_analyser_bench.eval.closed_phase import egg_instants
    e = egg_instants(egg, fs)
    ip = np.cumsum(x - x.mean())
    ref = -e["polarity"] * egg
    out = []
    for a, b, f0 in stretches(e, fs):
        t = np.arange(a, b) / fs
        w = np.exp(-2j * np.pi * f0 * t)
        h_p = np.sum((ip[a:b] - ip[a:b].mean()) * w)
        h_e = np.sum((ref[a:b] - ref[a:b].mean()) * w)
        out.append(np.degrees(np.angle(h_p / h_e)))
    return out


def arctic():
    res = {}
    for v in ("bdl", "jmk", "slt"):
        fl = sorted((ROOT / "data/cmu_arctic" / f"cmu_us_{v}_arctic" / "orig").glob("arctic_a*.wav"))[:N_FILES]
        ang = []
        for f in fl:
            d, fs = sf.read(f, dtype="float64")
            ang += angles(d[:, 0], d[:, 1], fs)
        res[f"arctic {v}"] = np.array(ang)
    return res


def ptdb():
    import json
    import voice_analyser_bench.eval as ev
    tiers = json.loads((Path(ev.__file__).parent / "tiers.json").read_text(encoding="utf-8"))["speakers"]
    res = {}
    for sexdir in ("FEMALE", "MALE"):
        for spk_dir in sorted((ROOT / "data/ptdb_tug" / sexdir / "MIC").iterdir()):
            if tiers.get(f"ptdb_tug:{spk_dir.name}") != "dev":
                continue
            ang = []
            for f in sorted(spk_dir.glob("mic_*.wav"))[:N_FILES]:
                x, fs = sf.read(f, dtype="float64")
                lar = ROOT / "data/ptdb_tug" / sexdir / "LAR" / spk_dir.name / f.name.replace("mic_", "lar_", 1)
                egg, fs2 = sf.read(lar, dtype="float64")
                x = x.mean(1) if x.ndim > 1 else x
                egg = egg.mean(1) if egg.ndim > 1 else egg
                if fs != fs2:
                    continue
                ang += angles(x, egg, fs)
            res[f"ptdb {spk_dir.name}"] = np.array(ang)
    return res


if __name__ == "__main__":
    for name, a in {**arctic(), **ptdb()}.items():
        if len(a) == 0:
            print(f"{name}: no steady stretches")
            continue
        print(f"{name}: {len(a)} stretches; median angle {np.median(a):+.0f} deg; |angle| > 90 in {int((np.abs(a) > 90).sum())}")
