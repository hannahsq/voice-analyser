r"""Mechanics check, no model (docs/considering.md, 2026-12-02): what do measured vowel area functions hold that the
sampler's two-mode tract (Story 2005, tier I, plus `sample_speaker`'s 4-cosine warp of Omega) can't make?

Measured: Story, Titze & Hoffman (1996) Table III (speaker BS imaged 1994; 10 vowels, the set Story's modes were
computed from, so their residuals are in-sample) and Story (2008) Table I (the same speaker imaged 2002; 11 vowels,
out of sample). Every area function is normalised to 44 sections (as Story did before his PCA) and measured at
17.46 cm, so only shape differs.

Per vowel: q1, q2 by least squares in the diameter domain (d = Omega + q1 phi1 + q2 phi2 is linear), the residual
(measured minus fit, cm of diameter), and what the residual does to F1-F4 (measured shape against its two-mode fit).
Against it: the warp's effect on the same fit (300 draws), and how much of the residual the warp's basis (Omega times
cos(pi k x), k = 1-4) can express. Then 1994 against 2002 (one speaker's change of setting).

    python story_residuals.py STH96_TABLE_JSON STORY2008_ROWS_JSON OUT_JSON [STH98_TABLE_JSON]

STH98: Story, Titze & Hoffman (1998) Table III, a woman (DJ), ten vowels (the EBCT duplicates left out). Her shapes
are also run at their own lengths through `tube.poles` and compared with her measured formants and Story's computed
ones (their Table V, no piriform sinus), as a check on the tube code.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

N = 44
WARP_SD = 0.06  # tube.sample_speaker
MAP08 = {"i": "i", "ɪ": "I", "e": "e", "ε": "E", "æ": "ae", "ʌ": "V", "ɑ": "A", "ɔ": "O", "o": "o", "ʊ": "U", "u": "u"}
V96 = ("i", "I", "E", "ae", "V", "A", "O", "o", "U", "u")
# Story, Titze & Hoffman (1998) Table V (read from the page): f0, measured F1-F3 (N), computed F1-F3 without piriform (np)
DJ_TABLE_V = {
    "i": (315, (489, 2387, 3526), (386, 2615, 3054)), "I": (280, (649, 2079, 2799), (721, 2197, 3313)),
    "E": (272, (799, 2112, 2874), (863, 2219, 3255)), "ae": (274, (837, 2028, 2814), (933, 2338, 3660)),
    "V": (255, (759, 1360, 2756), (884, 1528, 3412)), "A": (249, (961, 1488, 2779), (792, 1585, 2933)),
    "O": (266, (817, 1264, 2574), (727, 1327, 2835)), "o": (264, (706, 1157, 3030), (730, 1546, 3147)),
    "U": (267, (675, 1122, 3157), (883, 1548, 2972)), "u": (296, (533, 1152, 3122), (463, 981, 3273)),
}


def _resample(a, n=N):
    """Area function on len(a) equal sections -> n equal sections over the same (normalised) length."""
    x0 = (np.arange(len(a)) + 0.5) / len(a)
    x1 = (np.arange(n) + 0.5) / n
    return np.interp(x1, x0, a)


def fit_q(areas):
    from voice_analyser_synth.synth.tube import OMEGA, PHI1, PHI2

    d = np.sqrt(4 * np.maximum(areas, 0) / np.pi)
    M = np.c_[PHI1, PHI2]
    q, *_ = np.linalg.lstsq(M, d - OMEGA, rcond=None)
    return q, d - OMEGA - M @ q


def formants(areas, k=4):
    from voice_analyser_synth.synth import tube

    try:
        F, _ = tube.poles(tube.TubeShape(np.maximum(areas, 1e-4), np.full(N, tube.STORY_TUBELET_CM)), f_max_hz=5500.0)
    except RuntimeError:  # the pole search loses a root on a few extreme shapes: counted as missing
        return np.full(k, np.nan)
    F = F[F > 150.0]
    return np.r_[F[:k], np.full(max(0, k - len(F)), np.nan)]


def cents(a, b):
    return 1200 * np.log2(a / b)


def main(t96: Path, t08: Path, out: Path, t98: Path | None = None) -> None:
    from voice_analyser_synth.synth import tube

    A96 = json.loads(t96.read_text(encoding="utf-8"))["areas_cm2"]
    rows = json.loads(t08.read_text(encoding="utf-8"))
    head = rows[0][1:]
    sec = [r for r in rows[1:] if r and r[0].isdigit()]
    assert len(sec) == N, len(sec)
    A08 = {MAP08[h]: np.array([float(r[c + 1]) for r in sec]) for c, h in enumerate(head)}
    sets = {"1994": {v: _resample(np.array(A96[v])) for v in V96}, "2002": A08}
    if t98 is not None:
        A98 = json.loads(t98.read_text(encoding="utf-8"))["areas_cm2"]
        sets["DJ"] = {v: _resample(np.array(A98[v])) for v in V96}
    x = (np.arange(N) + 0.5) / N
    W = np.c_[[tube.OMEGA * np.cos(np.pi * k * x) for k in range(1, 5)]].T  # the warp's first-order basis, diameter
    rng = np.random.default_rng(0)
    res = {}
    for tag, S in sets.items():
        for v, a in S.items():
            q, r = fit_q(a)
            fit = tube.vowel_areas(*q)
            Fm, Ff = formants(a), formants(fit)
            dres = cents(Fm, Ff)
            # the warp on the same fit: Omega x exp(sum_k N(0, sd) cos(pi k x))
            dw = []
            for _ in range(300):
                w = np.exp(sum(rng.normal(0, WARP_SD) * np.cos(np.pi * k * x) for k in range(1, 5)))
                dw.append(cents(formants(tube.vowel_areas(*q, omega=tube.OMEGA * w)), Ff))
            dw = np.array(dw)
            coef, *_ = np.linalg.lstsq(W, r, rcond=None)
            expl = 1 - np.sum((r - W @ coef) ** 2) / np.sum(r**2)
            res[f"{tag}/{v}"] = dict(q=q.tolist(), resid_rms_cm=float(np.sqrt(np.mean(r**2))), resid=r.tolist(),
                                     F_meas=Fm.tolist(), F_fit=Ff.tolist(), resid_effect_c=dres.tolist(),
                                     warp_effect_med_abs_c=np.nanmedian(np.abs(dw), 0).tolist(),
                                     warp_effect_p90_abs_c=np.nanpercentile(np.abs(dw), 90, axis=0).tolist(),
                                     warp_basis_explains=float(expl))
    lines = ["vowel     q1     q2   resid rms (cm diam)   residual's effect F1-F4 (c)      warp |effect| median / 90 %   warp basis explains"]
    for k, d in res.items():
        lines.append(f"{k:8s} {d['q'][0]:6.2f} {d['q'][1]:6.2f}   {d['resid_rms_cm']:.3f}   "
                     f"{' '.join(f'{c:+6.0f}' for c in d['resid_effect_c'])}   "
                     f"{' '.join(f'{c:4.0f}' for c in d['warp_effect_med_abs_c'])} / {' '.join(f'{c:4.0f}' for c in d['warp_effect_p90_abs_c'])}   {d['warp_basis_explains']:.0%}")
    for tag in sets:
        R = [d for k, d in res.items() if k.startswith(tag)]
        e = np.abs(np.array([d["resid_effect_c"] for d in R]))
        w = np.array([d["warp_effect_med_abs_c"] for d in R])
        lines.append(f"{tag}: median |residual effect| F1-F4 {np.nanmedian(e, 0).round(0).tolist()} c; "
                     f"median warp |effect| {np.nanmedian(w, 0).round(0).tolist()} c; warp basis explains a median "
                     f"{np.median([d['warp_basis_explains'] for d in R]):.0%} of the residual")
    lines.append("1994 -> 2002, same vowel (measured shapes at 17.46 cm; q change; formant change F1-F4 in cents):")
    for v in V96:
        a, b = res[f"1994/{v}"], res[f"2002/{v}"]
        dq = np.subtract(b["q"], a["q"])
        dF = cents(np.array(b["F_meas"]), np.array(a["F_meas"]))
        lines.append(f"  {v:3s} dq {dq[0]:+.2f} {dq[1]:+.2f}; dF {' '.join(f'{c:+5.0f}' for c in dF)}")
    q94 = np.array([res[f"1994/{v}"]["q"] for v in V96])
    q02 = np.array([res[f"2002/{v}"]["q"] for v in V96])
    lines.append(f"  mean dq {np.mean(q02 - q94, 0).round(2).tolist()}; sampler box q1 {tube.Q1_RANGE}, q2 {tube.Q2_RANGE}; "
                 f"2002 q outside the box: {[v for v in A08 if not (tube.Q1_RANGE[0] <= res['2002/' + v]['q'][0] <= tube.Q1_RANGE[1] and tube.Q2_RANGE[0] <= res['2002/' + v]['q'][1] <= tube.Q2_RANGE[1])]}")
    if t98 is not None:
        lines.append("DJ at her own lengths (tube.poles, no piriform): F1-F3 ours / Story's computed np / measured (Hz):")
        dd = []
        for v in V96:
            a = np.array(A98[v])
            try:
                F, _ = tube.poles(tube.TubeShape(np.maximum(a, 1e-4), np.full(len(a), 0.396825)), f_max_hz=4500.0)
            except RuntimeError:
                F = np.full(3, np.nan)
            F = F[F > 150.0][:3]
            f0, meas, comp = DJ_TABLE_V[v]
            dd.append(cents(F, np.array(comp, float)))
            lines.append(f"  {v:3s} L {len(a) * 0.396825:5.2f} cm, f0 {f0}: {np.round(F).astype(int).tolist()} / {list(comp)} / {list(meas)}")
        lines.append(f"  ours minus Story's computed, median |cents| F1-F3: {np.nanmedian(np.abs(dd), 0).round(0).tolist()}")
    print("\n".join(lines))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    out.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]) if len(sys.argv) == 5 else None)
