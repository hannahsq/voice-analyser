r"""D-171 Part A: what makes CHIMERA's nasal murmurs dull? One ablation at a time (no model).

Needs D-135's local CHIMERA driver (`$CHIMERA_DRIVER`, the driver's executable; not in this repo), built against the
local fork of CHIMERA 6259e88 with D-171's switches: the environment variable D171 names one ablation (A1 no wall
radiation; A2 rigid pharynx and oral walls; A3 rigid nasal walls; A4 nasal viscous factor 1; A5 nasal perimeter
factor 1; A6 no maxillary sinus; A7 no piriform fossae). The driver's `murmur` mode writes, per body (man, woman),
|U_rad / U_in| in dB (glottis cut, injected at the pharynx's first node) for CHIMERA's /m n ŋ/ postures (inventory
targets on NEUTRAL, velum port 0.45) and 40 open postures (seed 169, narrowest area >= 0.1 cm^2), with the peaks and
their -3 dB bandwidths. Measures: Fujimura's bands (`fujimura_check.bands`; TOP 2300 Hz for /m/, 3000 for /n/) and
D-170's level, murmur minus the mean open posture, on the VQT's bins.

    python d171_chimera.py WORK_DIR OUT_DIR
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ABLATIONS = {
    "default": "CHIMERA as it is",
    "A1": "no wall radiation",
    "A2": "rigid pharynx and oral walls",
    "A3": "rigid nasal walls",
    "A4": "nasal viscous factor 2.5 -> 1",
    "A5": "nasal perimeter factor 3.2 -> 1",
    "A6": "no maxillary sinus",
    "A7": "no piriform fossae",
}
TOP = {"m": 2300.0, "n": 3000.0}
CARRY_DB = 2.0


def load(csv: Path):
    rows = csv.read_text(encoding="utf-8").splitlines()
    fr = np.array([float(x) for x in rows[0].split(",")[6:]])
    out = []
    for r in rows[1:]:
        p = r.split(",")
        out.append(dict(female=float(p[0]), kind=p[1], name=p[2], peaks=p[5], d=np.array([float(x) for x in p[6:]])))
    return fr, out


def lowest_peak(peaks: str) -> tuple[float, float]:
    F, B = peaks.split()[0].rstrip(")").split("(")
    return float(F), float(B)


def main(work: Path, out: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fujimura_check as fc
    from vocal_analysis.features.vqt import bin_frequencies

    drv = os.environ["CHIMERA_DRIVER"]
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for ab in ABLATIONS:
        csv = work / f"murmur_{ab}.csv"
        env = {k: v for k, v in os.environ.items() if k not in ("D171", "VELUM")}
        if ab != "default":
            env["D171"] = ab
        subprocess.run([drv, "murmur", str(csv)], env=env, check=True)
        fr, recs = load(csv)
        f = bin_frequencies()
        f = f[(f >= fr[0]) & (f <= fr[-1])]
        for body, fe in (("man", 0.0), ("woman", 1.0)):
            vow = np.array([np.interp(f, fr, r["d"]) for r in recs if r["female"] == fe and r["kind"] == "vowel"])
            for r in recs:
                if r["female"] != fe or r["kind"] != "nasal" or r["name"] not in TOP:
                    continue
                d = np.interp(f, fr, r["d"])
                b = fc.bands(d, f, TOP[r["name"]]) - fc.bands(vow, f, TOP[r["name"]]).mean(0)
                F1, B1 = lowest_peak(r["peaks"])
                res[(ab, body, r["name"])] = dict(bands=[round(float(x), 2) for x in b], level=round(float(d.mean() - vow.mean()), 2),
                                                  F1=F1, B1=B1, peaks=r["peaks"])
    lines = ["D-171 Part A: CHIMERA murmur minus open postures; Fujimura's bands 100-300 / 300-1000 / 1000-TOP (dB), "
             "D-170's level (dB), lowest peak (Hz, -3 dB bandwidth)",
             f"an ablation carries the dull shape if it raises the 1000-TOP band by >= {CARRY_DB} dB for /m/ or /n/ (man's body)"]
    verdict = {}
    for body in ("man", "woman"):
        lines.append(f"== {body}'s body")
        for ab, what in ABLATIONS.items():
            parts = []
            for pl in ("m", "n"):
                x = res[(ab, body, pl)]
                dh = x["bands"][2] - res[("default", body, pl)]["bands"][2]
                parts.append(f"/{pl}/ " + " ".join(f"{v:+.1f}" for v in x["bands"]) + f" (top {dh:+.1f}), level {x['level']:+.1f}, "
                             f"F {x['F1']:.0f} ({x['B1']:.0f})")
            carries = ab != "default" and any(res[(ab, body, pl)]["bands"][2] - res[("default", body, pl)]["bands"][2] >= CARRY_DB for pl in ("m", "n"))
            if body == "man" and ab != "default":
                verdict[ab] = carries
            lines.append(f"  {ab:7s} {what}: " + "; ".join(parts) + ("  CARRIES" if carries else ""))
    lines.append("reading (man's body): " + (", ".join(a for a, c in verdict.items() if c) or "no ablation") + " carries the dull shape")
    lines.append("references: Fujimura /m/ +4.3 -4.9 +1.4 and +3.8 -3.4 -0.1, /n/ +4.3 -2.1 -2.0; Common Voice /m/ +5.8 -3.2 -3.2, "
                 "/n/ +5.7 -2.9 -2.9, level -5.1")
    print("\n".join(lines))
    (out / "d171_chimera.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d171_chimera.json").write_text(json.dumps({"|".join(k): v for k, v in res.items()} | {"carries": verdict}, indent=1),
                                           encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
