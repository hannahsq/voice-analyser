r"""D-174: a KL murmur revision chosen against Fujimura (1962)'s targets, in the continuous model (no model, no
synthesis change). One nose for both places (N0 current central, N1 Dang's Table II geometry with per-portion
perimeters and one lumped sinus, N2 CHIMERA's nose; perimeter x1 / x2) and one /n/ variant behind the closure (S0
STH96; W(T) a wedge; F(T) a filled neck; T 0.4-2.0 cm). Targets T1 (lowest pole 250-320 Hz, bandwidth 30-100), T2 (no
spectral peak at 400-800 Hz with prominence >= 3 dB), T4 (Fujimura's band shape within 2 dB), T5 (/n/'s first zero at
1450-2200 Hz); the Common Voice Korean check on D-170's measure. See decisions.md D-174.

The continuous model takes a per-section nasal perimeter here (`_nasal_load` patched with the same equations;
`branches.mode`'s oral shares are skipped for such noses, as nothing here uses them).

    python d174_fit.py OUT_DIR
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

VOWELS = ("A", "i", "u", "E", "o")
TOP = {"m": 2300.0, "n": 3000.0}
FUJ = {"m": (4.05, -4.15, 0.65), "n": (4.3, -2.1, -2.0)}
CV_LEVEL, CV_BANDS = -5.1, (5.0, -3.1, -3.0, -4.2)
CV_BAND_EDGES = ((40, 300), (300, 1000), (1000, 3000), (3000, 8000))
TS = (0.4, 0.8, 1.2, 1.6, 2.0)
# Dang, Honda & Suzuki (1994) Table II averages (D-171's nose-ingredient variant B)
DANG_L, DANG_A, DANG_PF = (3.9, 4.4, 3.4), (2.0, 2.43, 1.35), (1.16, 3.65, 2.08)
DANG_SINUS = (33.0, np.pi * 0.198**2, 0.41, 6.1)  # both maxillary sinuses lumped: volume, ostium area, length, position


def patch_branches(br):
    from voice_analyser_synth.synth.tube import TubeShape, _radiation, chain_matrix

    def _nasal_load(s, nas, port_cm2, loss):
        k = nas.sinus_at + 1
        pf = nas.perimeter_factor
        if np.ndim(pf):
            pfa = np.asarray(pf, float)
            pf_head = (pfa[:k] if port_cm2 is None else np.r_[pfa[0], pfa[:k]]).reshape(-1, 1)
            pf_rest = pfa[k:].reshape(-1, 1)
        else:
            pf_head = pf_rest = pf
        head = nas.areas[:k] if port_cm2 is None else np.r_[port_cm2, nas.areas[:k]]
        first = TubeShape(head, np.full(len(head), nas.dx), pf_head)
        rest = TubeShape(nas.areas[k:], np.full(len(nas.areas) - k, nas.dx), pf_rest)
        m, r, cinv = nas.helmholtz()
        zh = loss * r + s * m + cinv / s
        one = np.ones_like(s)
        M = br._mul(br._mul(chain_matrix(s, first, loss, walls=False), (zh, 0 * s, one, zh)), chain_matrix(s, rest, loss, walls=False))
        zr = loss * _radiation(s, nas.areas[-1])
        return M[2] * zr + M[3], M[0] * zr + M[1]

    mode0 = br.mode

    def mode(z, tr, j, port_cm2, nas):
        if np.ndim(nas.perimeter_factor):
            return (np.nan,)
        return mode0(z, tr, j, port_cm2, nas)

    br._nasal_load = _nasal_load
    br.mode = mode


def dang_nose(br, dx):
    n = int(round(sum(DANG_L) / dx))
    x = (np.arange(n) + 0.5) * dx
    e = np.cumsum(DANG_L)
    xs = [0, e[0] - 0.5, e[0] + 0.5, e[1] - 0.5, e[1] + 0.5, e[2]]
    a = np.interp(x, xs, [DANG_A[0]] * 2 + [DANG_A[1]] * 2 + [DANG_A[2]] * 2)
    pf = np.interp(x, xs, [DANG_PF[0]] * 2 + [DANG_PF[1]] * 2 + [DANG_PF[2]] * 2)
    vol, neck, neck_len, pos = DANG_SINUS
    return br.Nasal(a, dx, pf, int(np.searchsorted(x, pos)), vol, neck, neck_len)


def chimera_nose(br, dx):
    n = max(8, round(11.4 / dx))
    u = (np.arange(n) + 0.5) / n
    a = np.where(u < 0.18, 2.6, np.where(u < 0.75, 2.0 - 0.6 * (u - 0.18), np.where(u < 0.9, 1.4, 1.0)))
    return br.Nasal(a, dx, 3.2, int(round(0.45 * n)), 14.0, 0.12, 0.5)


def scaled(br, nas, k):
    pf = nas.perimeter_factor
    return br.Nasal(nas.areas, nas.dx, np.asarray(pf) * k if np.ndim(pf) else pf * k, nas.sinus_at, nas.sinus_volume_cm3,
                    nas.sinus_neck_cm2, nas.sinus_neck_cm)


def n_variant(areas: np.ndarray, kind: str, T: float, sect_cm: float, port_sect: int) -> np.ndarray:
    a = areas.copy()
    if kind == "S0":
        return a
    k0 = int(np.flatnonzero(a <= 0.0)[0])
    m = int(round(T / sect_cm))
    if kind == "W":
        A = a[k0 - m - 1]
        a[k0 - m:k0] = A * (1.0 - (np.arange(m) + 1.0) / (m + 1.0))
    else:
        med = float(np.median(a[port_sect:k0 - m]))
        a[k0 - m:k0] = np.maximum(a[k0 - m:k0], med)
    return a


def main(out: Path) -> None:
    from scipy.signal import find_peaks

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fujimura_check as fc
    from voice_analyser_synth.synth import branches as br
    from voice_analyser_synth.synth import kl, murmur, tube
    from vocal_analysis.features.vqt import bin_frequencies

    patch_branches(br)
    out.mkdir(parents=True, exist_ok=True)
    dx = kl.section_length()
    fall = bin_frequencies()
    f = fall[fall < 8000]
    fg = np.arange(100.0, 2000.0, 2.0)
    vt = [kl.uniform_areas(tube.build_shape(*tube.STORY_VOWELS[v], tube.STORY_LENGTH_CM)) for v in VOWELS]
    vow = np.array([20 * np.log10(np.abs(tube.transfer(f, tube.TubeShape(a, np.full(len(a), dx))))) for a in vt])
    spk = tube.TubeSpeaker(tube.STORY_LENGTH_CM, np.ones(44), 1.0, 1.0, 1.0, 1.0)
    base_noses = {"N0": br.nasal(tube.STORY_LENGTH_CM, dx), "N1": dang_nose(br, dx), "N2": chimera_nose(br, dx)}

    def score(place: str, shape, nas) -> dict:
        a = kl._controls([shape], kl.OVERSAMPLE, None, True)[0][0]
        oral = tube.TubeShape(a, np.full(len(a), dx))
        j = br.port_junction(br.port_position_cm(shape), len(a), dx)
        port = murmur.STH96_PORT_CM2[place]
        d = 20 * np.log10(np.abs(br.murmur_transfer(f, oral, j, port, nas)))
        mu = br.murmur_poles(oral, j, port, nas, 5000.0)
        dg = 20 * np.log10(np.abs(br.murmur_transfer(fg, oral, j, port, nas)))
        pk, pr = find_peaks(dg, prominence=3.0)
        mid = [(float(fg[i]), float(p)) for i, p in zip(pk, pr["prominences"]) if 400.0 <= fg[i] <= 800.0]
        r = {"F1": float(mu.F[0]), "B1": float(mu.B[0]), "poles": [f"{F:.0f}({B:.0f})" for F, B in zip(mu.F[:7], mu.B[:7])]}
        r["peaks_400_800"] = [f"{F:.0f} ({p:.1f} dB)" for F, p in mid]
        r["T1"] = bool(250 <= r["F1"] <= 320 and 30 <= r["B1"] <= 100)
        r["T2"] = not mid
        if place in TOP:
            b = fc.bands(d, f, TOP[place]) - fc.bands(vow, f, TOP[place]).mean(0)
            r["bands"] = [round(float(x), 2) for x in b]
            r["T4_err"] = float(np.abs(b - np.array(FUJ[place])).sum())
            r["T4"] = bool(np.all(np.abs(b - np.array(FUJ[place])) <= 2.0))
            cvb = [float(np.mean([(d[(f >= lo) & (f < hi)].mean() - d.mean()) - (v[(f >= lo) & (f < hi)].mean() - v.mean()) for v in vow]))
                   for lo, hi in CV_BAND_EDGES]
            lvl = float(d.mean() - vow.mean())
            r["cv"] = [round(lvl, 2)] + [round(x, 2) for x in cvb]
            r["CV"] = bool(abs(lvl - CV_LEVEL) <= 2.0 and all(abs(x - y) <= 2.5 for x, y in zip(cvb, CV_BANDS)))
        mid13 = [B for F, B in zip(mu.F, mu.B) if 1000 <= F <= 3000]
        r["T3_median_bw"] = round(float(np.median(mid13)), 1) if mid13 else None
        z = sorted(zip(mu.zeros_F, mu.zeros_B))
        r["zero1"] = [round(float(z[0][0]), 1), round(float(z[0][1]), 1)] if z else None
        if place == "n":
            r["T5"] = bool(z and 1450 <= z[0][0] <= 2200)
        return r

    sm = murmur.murmur_shape("m", spk)
    sn = murmur.murmur_shape("n", spk)
    sect = float(sn.lengths[0])
    rows = []
    for (nk, nas0), pk in itertools.product(base_noses.items(), (1.0, 2.0)):
        nas = scaled(br, nas0, pk)
        rm = score("m", sm, nas)
        for kind, T in [("S0", 0.0)] + [(k, t) for k in ("W", "F") for t in TS]:
            a = n_variant(np.asarray(sn.areas, float), kind, T, sect, tube.PHARYNX_SECTIONS)
            rn = score("n", tube.TubeShape(a, sn.lengths, sn.perimeter_factor), nas)
            ok = rm["T1"] and rm["T2"] and rm["T4"] and rn["T1"] and rn["T2"] and rn["T4"] and rn["T5"]
            n_met = sum([rm["T1"], rm["T2"], rm["T4"], rn["T1"], rn["T2"], rn["T4"], rn["T5"]])
            rank = (nk != "N0", pk != 1.0, {"S0": 0, "W": 1, "F": 2}[kind], T)
            rows.append(dict(nose=nk, perim=pk, n_var=kind, T=T, m=rm, n=rn, all_met=ok, n_met=n_met,
                             err=rm["T4_err"] + rn["T4_err"], rank=rank))
    lines = ["D-174: candidates (continuous model, Story's size). Targets per place: T1 lowest pole 250-320 Hz bw 30-100; "
             "T2 no 400-800 Hz peak with prominence >= 3 dB; T4 bands within 2 dB of Fujimura; T5 (/n/) first zero 1450-2200 Hz",
             "Fujimura bands: /m/ +4.05 -4.15 +0.65, /n/ +4.3 -2.1 -2.0. CV check (level; 4 bands): -5.1; +5.0 -3.1 -3.0 -4.2"]
    for r in rows:
        def flags(x, keys):
            return "".join(k if x[k] else "." for k in keys)
        tag = f"{r['nose']} x{r['perim']:g} {r['n_var']}{'' if r['n_var'] == 'S0' else f'({r[chr(84)]:g})'}"
        lines.append(f"{tag:16s} /m/ [{flags(r['m'], ('T1', 'T2', 'T4'))}] {' '.join(f'{x:+.1f}' for x in r['m']['bands'])} "
                     f"F1 {r['m']['F1']:.0f}({r['m']['B1']:.0f}) pk {r['m']['peaks_400_800']} | "
                     f"/n/ [{flags(r['n'], ('T1', 'T2', 'T4', 'T5'))}] {' '.join(f'{x:+.1f}' for x in r['n']['bands'])} "
                     f"F1 {r['n']['F1']:.0f}({r['n']['B1']:.0f}) zero {r['n']['zero1']} pk {r['n']['peaks_400_800']} | met {r['n_met']}/7, |T4| {r['err']:.1f}")
    full = [r for r in rows if r["all_met"]]
    if full:
        best = min(full, key=lambda r: (round(r["err"], 6), r["rank"]))
        verdict = "met" if best["m"]["CV"] and best["n"]["CV"] else "partly"
    else:
        best = min(rows, key=lambda r: (-r["n_met"], round(r["err"], 6), r["rank"]))
        t1t4 = any(r["m"]["T1"] and r["m"]["T4"] and r["n"]["T1"] and r["n"]["T4"] for r in rows)
        verdict = "partly" if t1t4 else "not met"
    lines.append(f"chosen: {best['nose']} x{best['perim']:g} {best['n_var']} T {best['T']:g}; all targets met: {best['all_met']} ({best['n_met']}/7)")
    for pl in ("m", "n"):
        x = best[pl]
        lines.append(f"  /{pl}/ poles {' '.join(x['poles'])}; T3 median bw 1-3 kHz {x['T3_median_bw']}; first zero {x['zero1']}; "
                     f"CV check {x['cv']} -> {'pass' if x['CV'] else 'fail'}")
    # /ng/ reported, against Fujimura's KS /ng/: 350, 1050, 1900, 2750 Hz; 80, 100, 230, 100
    nas_best = scaled(br, base_noses[best["nose"]], best["perim"])
    for name, nas in (("N0 x1", base_noses["N0"]), ("chosen", nas_best)):
        r = score("ng", murmur.murmur_shape("ng", spk), nas)
        lines.append(f"  /ng/ ({name}) poles {' '.join(r['poles'])}; Fujimura KS 350(80) 1050(100) 1900(230) 2750(100)")
    lines.append(f"verdict: {verdict}")
    print("\n".join(lines))
    (out / "d174_fit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d174_fit.json").write_text(json.dumps({"rows": [{k: v for k, v in r.items() if k != "rank"} for r in rows],
                                                   "chosen": {k: v for k, v in best.items() if k != "rank"}, "verdict": verdict},
                                                  indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
