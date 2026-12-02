r"""D-173: does the closed oral cavity make CHIMERA's /n/ dull? No model.

Check 1: CHIMERA's own closed /m n/ area functions (driver `shapes` mode: man's body, velum 0.45) in our continuous
model (`branches.murmur_transfer`, the current central nose, STH96's ports, Story's vowels through `tube.transfer`),
against STH96's shapes (C0). Nodes below CHIMERA's closed area (2e-4 cm^2) become exact closures; the port sits at the
pharynx tube's end. Check 2: STH96's shapes through CHIMERA (driver `override` mode, velum 0.45, the closure kept by
the resampler) against CHIMERA's own postures (driver `murmur` mode), both against Story's vowels through the same
`override` mode with the port shut. Needs `$CHIMERA_DRIVER` (D-135's local driver; D-171's fork, no switch set).

    python d173_cavity.py WORK_DIR OUT_DIR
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
CHIMERA_CLOSED = 2e-4


def load(csv: Path):
    rows = csv.read_text(encoding="utf-8").splitlines()
    fr = np.array([float(x) for x in rows[0].split(",")[6:]])
    out = []
    for r in rows[1:]:
        p = r.split(",")
        out.append(dict(female=float(p[0]), kind=p[1], name=p[2], peaks=p[5], d=np.array([float(x) for x in p[6:]])))
    return fr, out


def fmt(b) -> str:
    return " ".join(f"{x:+.1f}" for x in b)


def verdict(delta: float, yes: str, no: str) -> str:
    return yes if delta >= 3.0 else (no if delta < 1.0 else "partly")


def main(work: Path, out: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fujimura_check as fc
    from voice_analyser_synth.synth import branches as br
    from voice_analyser_synth.synth import kl, murmur, tube
    from vocal_analysis.features.vqt import bin_frequencies

    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    drv = os.environ["CHIMERA_DRIVER"]
    env = {k: v for k, v in os.environ.items() if k not in ("D171", "VELUM")}
    fall = bin_frequencies()
    f = fall[(fall >= F_LO) & (fall <= F_HI)]
    dx = kl.section_length()
    spk = tube.TubeSpeaker(tube.STORY_LENGTH_CM, np.ones(44), 1.0, 1.0, 1.0, 1.0)
    nas = br.nasal(tube.STORY_LENGTH_CM, dx)
    res = {}
    lines = ["D-173: murmur minus vowel; Fujimura's bands 100-300 / 300-1000 / 1000-TOP (dB; TOP 2300 /m/, 3000 /n/), "
             "D-170's level over 50-7945 Hz. /n/ decides, /m/ is reported"]

    # ---- check 1
    subprocess.run([drv, "shapes", str(work / "chimera_shapes.csv")], env=env, check=True)
    ch = {}
    for r in (work / "chimera_shapes.csv").read_text(encoding="utf-8").splitlines()[1:]:
        p = r.split(",")
        ph_len, or_len, n_ph, n_or = float(p[1]), float(p[2]), int(p[3]), int(p[4])
        a = np.array([float(x) for x in p[5:]])
        a[a < CHIMERA_CLOSED] = 0.0
        ch[p[0]] = (ph_len, or_len, n_ph, n_or, a)
    vow_tube = np.array([20 * np.log10(np.abs(tube.transfer(f, tube.TubeShape(a, np.full(len(a), dx)))))
                         for a in (kl.uniform_areas(tube.build_shape(*tube.STORY_VOWELS[v], tube.STORY_LENGTH_CM)) for v in VOWELS)])

    def ours(pl: str, shape: tube.TubeShape, port_cm: float):
        a = kl._controls([shape], kl.OVERSAMPLE, None, True)[0][0]
        oral = tube.TubeShape(a, np.full(len(a), dx))
        j = br.port_junction(port_cm, len(a), dx)
        port = murmur.STH96_PORT_CM2[pl]
        d = 20 * np.log10(np.abs(br.murmur_transfer(f, oral, j, port, nas)))
        mu = br.murmur_poles(oral, j, port, nas, 5000.0)
        k0 = br.closure_section(a)
        return dict(bands=[round(float(x), 2) for x in fc.bands(d, f, TOP[pl]) - fc.bands(vow_tube, f, TOP[pl]).mean(0)],
                    level=round(float(d.mean() - vow_tube.mean()), 2), poles=[f"{F:.0f}({B:.0f})" for F, B in zip(mu.F[:6], mu.B[:6])],
                    length_cm=round(len(a) * dx, 2), closure_cm=None if k0 is None else round(float(k0 * dx), 2),
                    zeros=[f"{F:.0f}({B:.0f})" for F, B in zip(mu.zeros_F[:2], mu.zeros_B[:2])])

    lines.append("== check 1: closed oral area functions in our continuous model (current central nose, STH96 ports)")
    for key, what in (("C0", "STH96's shapes"), ("C1", "CHIMERA's closed postures"), ("C1s", "CHIMERA's, scaled to Story's length")):
        parts = []
        for pl in ("m", "n"):
            if key == "C0":
                s = murmur.murmur_shape(pl, spk)
                r = ours(pl, s, br.port_position_cm(s))
            else:
                ph_len, or_len, n_ph, n_or, a = ch[pl]
                k = tube.STORY_LENGTH_CM / (ph_len + or_len) if key == "C1s" else 1.0
                s = tube.TubeShape(a, np.r_[np.full(n_ph, ph_len / n_ph), np.full(n_or, or_len / n_or)] * k)
                r = ours(pl, s, ph_len * k)
            res[f"check1|{key}|{pl}"] = r
            parts.append(f"/{pl}/ {fmt(r['bands'])}, level {r['level']:+.1f}, length {r['length_cm']} cm, closure at {r['closure_cm']} cm, "
                         f"poles {' '.join(r['poles'])}, zeros {' '.join(r['zeros'])}")
        lines.append(f"  {key} {what}: " + "; ".join(parts))
    d1 = {pl: res[f"check1|C0|{pl}"]["bands"][2] - res[f"check1|C1|{pl}"]["bands"][2] for pl in ("m", "n")}
    v1 = verdict(d1["n"], "the closed cavity is the cause", "not the cavity")
    lines.append(f"  C1's fall in the 1000-TOP band from C0: /n/ {d1['n']:+.1f} dB (/m/ {d1['m']:+.1f}) -> check 1: {v1}")

    # ---- check 2
    rows = ["name,velum,ph_len,or_len,n_src_ph,areas"]
    for v in VOWELS:
        A = tube.vowel_areas(*tube.STORY_VOWELS[v])
        L = tube.STORY_LENGTH_CM
        rows.append(f"{v},NaN,{L * 22 / 44:.5f},{L * 22 / 44:.5f},22," + ",".join(f"{x:.6f}" for x in A))
    for pl in ("m", "n"):
        s = murmur.murmur_shape(pl, spk)
        rows.append(f"{pl},0.45,{s.lengths[:22].sum():.5f},{s.lengths[22:].sum():.5f},22," + ",".join(f"{x:.6f}" for x in s.areas))
    (work / "override_rows.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    subprocess.run([drv, "override", str(work / "override_rows.csv"), str(work / "override.csv")], env=env, check=True)
    subprocess.run([drv, "murmur", str(work / "murmur_default.csv")], env=env, check=True)
    fr, ov = load(work / "override.csv")
    fr2, mr = load(work / "murmur_default.csv")
    assert np.allclose(fr, fr2)
    vow = np.array([np.interp(f, fr, r["d"]) for r in ov if r["name"] in VOWELS])
    lines.append("== check 2: through CHIMERA (man's body, port 0.45), against Story's vowels through the override")
    for key, what, src in (("D0", "CHIMERA's own postures", [r for r in mr if r["female"] == 0.0 and r["kind"] == "nasal"]),
                           ("D1", "STH96's shapes", [r for r in ov if r["name"] in ("m", "n")])):
        parts = []
        for pl in ("m", "n"):
            r0 = next(r for r in src if r["name"] == pl)
            d = np.interp(f, fr, r0["d"])
            b = fc.bands(d, f, TOP[pl]) - fc.bands(vow, f, TOP[pl]).mean(0)
            res[f"check2|{key}|{pl}"] = dict(bands=[round(float(x), 2) for x in b], level=round(float(d.mean() - vow.mean()), 2),
                                             peaks=" ".join(r0["peaks"].split()[:6]))
            parts.append(f"/{pl}/ {fmt(b)}, level {d.mean() - vow.mean():+.1f}, peaks {' '.join(r0['peaks'].split()[:6])}")
        lines.append(f"  {key} {what}: " + "; ".join(parts))
    d2 = {pl: res[f"check2|D1|{pl}"]["bands"][2] - res[f"check2|D0|{pl}"]["bands"][2] for pl in ("m", "n")}
    v2 = verdict(d2["n"], "confirms", "doesn't")
    lines.append(f"  D1's rise in the 1000-TOP band from D0: /n/ {d2['n']:+.1f} dB (/m/ {d2['m']:+.1f}) -> check 2: {v2}")
    lines.append("references: ours (C0) /m/ top +4.3, /n/ +5.0; Fujimura /m/ +4.3 -4.9 +1.4 and +3.8 -3.4 -0.1, /n/ +4.3 -2.1 -2.0; "
                 "Common Voice /m/ +5.8 -3.2 -3.2, /n/ +5.7 -2.9 -2.9, level -5.1")
    res["verdicts"] = {"check1": v1, "check2": v2}
    print("\n".join(lines))
    (out / "d173.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d173.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
