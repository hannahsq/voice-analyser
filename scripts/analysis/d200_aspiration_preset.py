r"""D-200: the cascade's fitted aspiration as adopted (a decision, not an experiment; see decisions.md D-200).

    python d200_aspiration_preset.py OUT    (CPU, seconds: reads cache/d199, writes OUT/preset.json and preset.txt)

From D-199's fit clips: LF's shape (D-199's fit); floor and k fitted per clip against each clip's measured flow
(D-199's post-hoc timing fit), linear in Rd - 1.5 and log2 of the Ra factor (the cascade's LF has no Rg or Rk factor);
LF's level law with its Rd and Ra terms, shifted to the CHIMERA anchor: minus the mean gap between D-199's CHIMERA law
at CHIMERA's defaults and CHIMERA's own levels at fixed f0 (D-198 amendment 1's five points).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d199_source_fitted_aspiration as d199  # noqa: E402

# CHIMERA's own turbulence-to-voice ratio (dB) at fixed f0 and body (D-198 amendment 1): (f0 Hz, neutral length cm, dB)
CHIMERA_OWN = [(70, 17.13, -0.9), (110, 17.13, -9.7), (220, 17.13, -24.2), (140, 14.64, -17.1), (400, 14.64, -36.4)]
CHIMERA_DEFAULTS = {"tension": 0.5, "breathiness": 0.15}


def chimera_anchor_shift(fits: dict) -> tuple[float, list[float]]:
    ch = {k: v["coef"] for k, v in fits["chimera"]["level"]["terms"].items()}
    gaps = []
    for f0, length, own in CHIMERA_OWN:
        pred = (ch["a"] + ch["b log2(f0/200)"] * np.log2(f0 / 200) + ch["c log2(L/17.5)"] * np.log2(length / 17.5)
                + ch["tension-0.5"] * (CHIMERA_DEFAULTS["tension"] - 0.5) + ch["breath-0.25"] * (CHIMERA_DEFAULTS["breathiness"] - 0.25))
        gaps.append(float(pred - own))
    return -float(np.mean(gaps)), gaps


def timing_fit(out: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = [r for e in d199.ENGINES for r in d199._split(d199._load(out, e, "lf"), "lf", False)]
    fk = np.array([d199._fit_timing_clip(np.asarray(r["flow_profile"]) / np.max(r["flow_profile"]), np.asarray(r["timing"]))
                   for r in rows])
    X = np.array([[1.0, r["rd"] - 1.5, np.log2(r["ra_f"])] for r in rows])
    return np.linalg.lstsq(X, fk[:, 0], rcond=None)[0], np.linalg.lstsq(X, fk[:, 1], rcond=None)[0]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    src = Path("cache/d199")
    fits = json.loads((src / "fit.json").read_text(encoding="utf-8"))
    shift, gaps = chimera_anchor_shift(fits)
    cf, ck = timing_fit(src)
    lv = {k: v["coef"] for k, v in fits["lf"]["level"]["terms"].items()}
    preset = {
        "asp_fit_shape": fits["lf"]["shape"],
        "asp_fit_timing": [float(cf[0]), float(ck[0])],
        "asp_fit_timing_slopes": [float(cf[1]), float(cf[2]), float(ck[1]), float(ck[2])],  # floor: Rd, log2 Ra; k: Rd, log2 Ra
        "asp_fit_level": [lv["a"] + shift, lv["b log2(f0/200)"], lv["c log2(L/17.5)"], fits["lf"]["level"]["sd"]],
        "asp_fit_level_slopes": [lv["Rd-1.5"], lv["log2 Ra_f"]],
    }
    (out / "preset.json").write_text(json.dumps({"preset": preset, "chimera_anchor_shift_db": shift, "gaps_db": gaps}, indent=1),
                                     encoding="utf-8")
    lines = ["D-200: the cascade's fitted aspiration as adopted (LF; CHIMERA anchor)",
             f"CHIMERA anchor: shift {shift:+.2f} dB (gaps at CHIMERA's five points: " + ", ".join(f"{g:+.1f}" for g in gaps) + ")"]
    lines += [f"{k}: " + ", ".join(f"{x:.4g}" for x in v) for k, v in preset.items()]
    print("\n".join(lines))
    (out / "preset.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
