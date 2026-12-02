r"""D-172: is CHIMERA's dull murmur shape real against a shared vowel reference (check 1), and does its nose make our
murmurs dull (check 2)? No model.

Check 1 needs D-135's local CHIMERA driver (`$CHIMERA_DRIVER`; the fork with D-171's switches, none set here): its
`murmur` mode (CHIMERA's /m n/ postures, man's body, port 0.45 cm^2) and `storyref` mode (Story's /A i u E o/ through
CHIMERA's area override, man's body). Check 2 uses `branches.murmur_transfer` and `murmur_poles` as
`fujimura_check.py`, with the current central nose (B0), CHIMERA's nose in our `Nasal` (B1) and B1 with perimeter
factor 8 (B2). Measures: Fujimura's bands (`fujimura_check.bands`), D-170's level over 50-7945 Hz, the lowest murmur
pole.

    python d172_reference.py WORK_DIR OUT_DIR
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

VOWELS = ("A", "i", "u", "E", "o")
TOP = {"m": 2300.0, "n": 3000.0}
F_LO, F_HI = 50.0, 7945.0


def load(csv: Path):
    rows = csv.read_text(encoding="utf-8").splitlines()
    fr = np.array([float(x) for x in rows[0].split(",")[6:]])
    out = []
    for r in rows[1:]:
        p = r.split(",")
        out.append(dict(female=float(p[0]), kind=p[1], name=p[2], peaks=p[5], d=np.array([float(x) for x in p[6:]])))
    return fr, out


def chimera_nose(dx: float):
    from voice_analyser_synth.synth import branches as br

    n = max(8, round(11.4 / dx))
    u = (np.arange(n) + 0.5) / n
    a = np.where(u < 0.18, 2.6, np.where(u < 0.75, 2.0 - 0.6 * (u - 0.18), np.where(u < 0.9, 1.4, 1.0)))
    return n, lambda pf: br.Nasal(a, dx, pf, int(round(0.45 * n)), 14.0, 0.12, 0.5)


def main(work: Path, out: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fujimura_check as fc
    from voice_analyser_synth.synth import branches as br
    from voice_analyser_synth.synth import kl, murmur, tube
    from vocal_analysis.features.vqt import bin_frequencies

    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    fall = bin_frequencies()
    f = fall[(fall >= F_LO) & (fall <= F_HI)]
    lines = ["D-172: murmur minus vowel; Fujimura's bands 100-300 / 300-1000 / 1000-TOP (dB; TOP 2300 /m/, 3000 /n/), "
             "D-170's level over 50-7945 Hz"]
    res = {}

    # ---- check 2 first (its B0 gives "ours")
    dx = kl.section_length()
    vow_tube = np.array([20 * np.log10(np.abs(tube.transfer(f, tube.TubeShape(a, np.full(len(a), dx)))))
                         for a in (kl.uniform_areas(tube.build_shape(*tube.STORY_VOWELS[v], tube.STORY_LENGTH_CM)) for v in VOWELS)])
    spk = tube.TubeSpeaker(tube.STORY_LENGTH_CM, np.ones(44), 1.0, 1.0, 1.0, 1.0)
    n_ch, ch = chimera_nose(dx)
    noses = {"B0": ("current central nose", br.nasal(tube.STORY_LENGTH_CM, dx)),
             "B1": (f"CHIMERA's nose ({n_ch} sections), perimeter 3.2", ch(3.2)),
             "B2": ("CHIMERA's nose, perimeter 8 (3.2 x 2.5)", ch(8.0))}
    lines.append("== check 2: noses in our continuous model (STH96 /m n/ shapes and ports; Story's vowels through tube.transfer)")
    for key, (what, nas) in noses.items():
        parts = []
        for pl in ("m", "n"):
            s = murmur.murmur_shape(pl, spk)
            a = kl._controls([s], kl.OVERSAMPLE, None, True)[0][0]
            oral = tube.TubeShape(a, np.full(len(a), dx))
            j = br.port_junction(br.port_position_cm(s), len(a), dx)
            port = murmur.STH96_PORT_CM2[pl]
            d = 20 * np.log10(np.abs(br.murmur_transfer(f, oral, j, port, nas)))
            b = fc.bands(d, f, TOP[pl]) - fc.bands(vow_tube, f, TOP[pl]).mean(0)
            mu = br.murmur_poles(oral, j, port, nas, 5000.0)
            r = dict(bands=[round(float(x), 2) for x in b], level=round(float(d.mean() - vow_tube.mean()), 2),
                     F1=round(float(mu.F[0]), 1), B1=round(float(mu.B[0]), 1),
                     poles=[f"{F:.0f}({B:.0f})" for F, B in zip(mu.F[:6], mu.B[:6])])
            res[f"check2|{key}|{pl}"] = r
            parts.append(f"/{pl}/ " + " ".join(f"{x:+.1f}" for x in r["bands"]) + f", level {r['level']:+.1f}, poles " + " ".join(r["poles"]))
        lines.append(f"  {key} {what}: " + "; ".join(parts))
    drop = {pl: res[f"check2|B0|{pl}"]["bands"][2] - res[f"check2|B1|{pl}"]["bands"][2] for pl in ("m", "n")}
    if all(v >= 3.0 for v in drop.values()):
        v2 = "the nose is the cause"
    elif all(v < 1.0 for v in drop.values()):
        v2 = "not the nose"
    else:
        v2 = "partly"
    lines.append(f"  B1's fall in the 1000-TOP band from B0: /m/ {drop['m']:+.1f}, /n/ {drop['n']:+.1f} dB -> check 2: {v2}")

    # ---- check 1
    drv = os.environ["CHIMERA_DRIVER"]
    shapes = work / "story_shapes.csv"
    shapes.write_text("name,length_cm," + ",".join(f"a{i}" for i in range(44)) + "\n"
                      + "".join(f"{v},{tube.STORY_LENGTH_CM:g}," + ",".join(f"{x:.6f}" for x in tube.vowel_areas(*tube.STORY_VOWELS[v])) + "\n"
                                for v in VOWELS), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("D171", "VELUM")}
    subprocess.run([drv, "storyref", str(shapes), str(work / "storyref.csv")], env=env, check=True)
    subprocess.run([drv, "murmur", str(work / "murmur_default.csv")], env=env, check=True)
    fr, st = load(work / "storyref.csv")
    fr2, mu_rows = load(work / "murmur_default.csv")
    assert np.allclose(fr, fr2)
    vow_ch = np.array([np.interp(f, fr, r["d"]) for r in st])
    vow_open = np.array([np.interp(f, fr, r["d"]) for r in mu_rows if r["female"] == 0.0 and r["kind"] == "vowel"])
    lines.append("== check 1: CHIMERA's /m n/ (man's body, port 0.45) against two references")
    lines.append("  Story's vowels through CHIMERA, peaks: " + "; ".join(f"{r['name']} {' '.join(r['peaks'].split()[:4])}" for r in st))
    ts = {}
    for ref_name, vow in (("Story's vowels through CHIMERA", vow_ch), ("CHIMERA's 40 open postures", vow_open)):
        parts = []
        for pl in ("m", "n"):
            r0 = next(r for r in mu_rows if r["female"] == 0.0 and r["kind"] == "nasal" and r["name"] == pl)
            d = np.interp(f, fr, r0["d"])
            b = fc.bands(d, f, TOP[pl]) - fc.bands(vow, f, TOP[pl]).mean(0)
            lvl = float(d.mean() - vow.mean())
            res[f"check1|{ref_name}|{pl}"] = dict(bands=[round(float(x), 2) for x in b], level=round(lvl, 2))
            if ref_name.startswith("Story"):
                ts[pl] = float(b[2])
            parts.append(f"/{pl}/ " + " ".join(f"{x:+.1f}" for x in b) + f", level {lvl:+.1f}")
        lines.append(f"  against {ref_name}: " + "; ".join(parts))
    ours = {pl: res[f"check2|B0|{pl}"]["bands"][2] for pl in ("m", "n")}
    gap = {pl: ours[pl] - ts[pl] for pl in ("m", "n")}
    if all(g >= 3.0 for g in gap.values()):
        v1 = "holds"
    elif all(g <= 1.0 for g in gap.values()):
        v1 = "a reference artefact"
    else:
        v1 = "partly"
    lines.append(f"  1000-TOP band, ours (B0) minus CHIMERA's against Story's vowels: /m/ {gap['m']:+.1f}, /n/ {gap['n']:+.1f} dB -> check 1: {v1}")
    for pl in ("m", "n"):
        dv = fc.bands(vow_ch, f, TOP[pl]).mean(0) - fc.bands(vow_tube, f, TOP[pl]).mean(0)
        do = fc.bands(vow_ch, f, TOP[pl]).mean(0) - fc.bands(vow_open, f, TOP[pl]).mean(0)
        lines.append(f"  (TOP {TOP[pl]:.0f}) Story's vowels through CHIMERA minus through tube.transfer: " + " ".join(f"{x:+.1f}" for x in dv)
                     + "; minus CHIMERA's open postures: " + " ".join(f"{x:+.1f}" for x in do))
    lines.append("references: Fujimura /m/ +4.3 -4.9 +1.4 and +3.8 -3.4 -0.1, /n/ +4.3 -2.1 -2.0; Common Voice /m/ +5.8 -3.2 -3.2, "
                 "/n/ +5.7 -2.9 -2.9, level -5.1")
    res["verdicts"] = {"check1": v1, "check2": v2}
    print("\n".join(lines))
    (out / "d172.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d172.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
