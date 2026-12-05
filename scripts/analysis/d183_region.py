r"""D-183: D-180's question in the region where its three-mass model gives a normal male voice (Galindo et al. 2017's
operating point). The glottis is D-180's `synth/bodycover.py` (voice-analyser-synth branch d180-bodycover), unchanged.
See decisions.md D-183.

    python d183_region.py run OUT_DIR    (Part A, then Parts B and C if it passes)

Flow measures as Holmberg et al. (1988) made them: the glottal flow low-pass filtered at 900 Hz by an eight-pole Bessel
filter (phase-normalised), applied twice forward, before AC flow, MFDR and open quotient (D-180's definitions
otherwise). Part B and C reuse D-182's utterance, counterfactual and measures with this glottis.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

A_CT, A_TA, A_LC, P_KPA = (0.13, 0.22, 0.32), (0.78, 0.87, 0.95), 0.458, (0.48, 0.58, 0.68)
HOLMBERG_N = dict(ac=(0.16, 0.42), mfdr=(139.5, 470.1), oq=(0.46, 0.77))  # Table AI, men, normal
F0_RANGE = (80.0, 250.0)
FS_IN = 128000.0
PLACES = ("m", "n", "ng")


def _mods():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import d180_bodycover as d0
    import d182_fit as d2

    return d0, d2


def holmberg_filter(u: np.ndarray, fs: float = FS_IN) -> np.ndarray:
    from scipy.signal import bessel, sosfilt

    sos = bessel(8, 900.0, fs=fs, norm="phase", output="sos")
    return sosfilt(sos, sosfilt(sos, u))


def parta(out: Path):
    d0, _ = _mods()
    from voice_analyser_synth.synth import bodycover as bc
    from voice_analyser_synth.synth import kl

    shape, sub = d0.vowel_setup()
    n = int(d0.DUR * kl.FS)
    rows = []
    for p in P_KPA:
        for a_ct in A_CT:
            for a_ta in A_TA:
                r = bc.render([shape] * (n // kl.HOP + 2), bc.rules(a_ct, a_ta, A_LC), d0.lung(p, n), n, subglottal=sub)
                ok, info = d0.oscillates(r["area"], FS_IN)
                row = dict(p_kpa=p, a_ct=a_ct, a_ta=a_ta, a_lc=A_LC, oscillates=ok, **info)
                if ok:
                    row.update(d0.flow_measures(r["area"], holmberg_filter(r["ug_internal"]), FS_IN))
                rows.append(row)
    osc = [r for r in rows if r["oscillates"]]
    med = {k: float(np.median([r[k] for r in osc])) for k in ("ac", "mfdr", "oq", "f0", "peak_area")} if osc else {}
    within = {k: HOLMBERG_N[k][0] <= med[k] <= HOLMBERG_N[k][1] for k in HOLMBERG_N} if osc else {}
    if osc:
        within["f0"] = F0_RANGE[0] <= med["f0"] <= F0_RANGE[1]
    passed = len(osc) >= 14 and bool(within) and all(within.values())
    lines = [f"D-183 Part A: {len(rows)} settings (a_LC {A_LC}) on Story's /A/ through KL; oscillating {len(osc)} (need 14)"]
    if osc:
        lines.append(f"  medians (flow low-passed at 900 Hz): AC flow {med['ac']:.3f} l/s (0.16-0.42) {'ok' if within['ac'] else 'OUT'}; "
                     f"MFDR {med['mfdr']:.0f} l/s^2 (139.5-470.1) {'ok' if within['mfdr'] else 'OUT'}; OQ {med['oq']:.2f} (0.46-0.77) "
                     f"{'ok' if within['oq'] else 'OUT'}; f0 {med['f0']:.0f} Hz (80-250; table 93-135) {'ok' if within['f0'] else 'OUT'}; "
                     f"peak area {med['peak_area']:.3f} cm^2")
    lines.append(f"Gate: {'PASSED' if passed else 'FAILED'}")
    for r in rows:
        lines.append(f"  {r['p_kpa']} {r['a_ct']} {r['a_ta']}: " + (
            f"yes; {r['f0']:.0f} Hz, AC {r['ac']:.3f} l/s, MFDR {r['mfdr']:.0f} l/s^2, OQ {r['oq']:.2f}" if r["oscillates"]
            else f"no ({r['n_cycles']} cycles)"))
    print("\n".join(lines[:3]), flush=True)
    (out / "d183_parta.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d183_parta.json").write_text(json.dumps(dict(rows=rows, medians=med, passed=passed), indent=1), encoding="utf-8")
    return passed, osc


def _render(place, folds, p_kpa, area=None):
    _, d2 = _mods()
    from voice_analyser_synth.synth import bodycover as bc
    from voice_analyser_synth.synth import kl

    d0, _ = _mods()
    shapes, port, nas, port_cm, sub = d2.utterance(place)
    n = int(d2.DUR * kl.FS)
    return bc.render(shapes, folds, d0.lung(p_kpa, n), n, subglottal=sub, nasal=nas, port_cm=port_cm, port_cm2=port,
                     closable=True, area_internal=area)


def _repeat_area(ra):
    _, d2 = _mods()
    a = ra["area"]
    i0, i1 = int(0.1 * FS_IN), int(d2.T_V1 * FS_IN)
    seg = a[i0:i1]
    z = np.flatnonzero((seg[:-1] < seg.mean()) & (seg[1:] >= seg.mean())) + i0
    if len(z) < 11:
        return None
    s, e = z[-11], z[-1]
    out = a.copy()
    k = len(out) - s
    out[s:] = np.tile(a[s:e], k // (e - s) + 1)[:k]
    return out


def _rule(med):
    mech = sum(med[p]["level"] <= -1.0 and med[p]["band13"] <= -0.5 for p in PLACES)
    none = all(abs(med[p]["level"]) < 0.5 and abs(med[p]["band13"]) < 0.5 for p in PLACES)
    return "mechanical" if mech >= 2 else "not mechanical" if none else "partly"


def partb(settings):
    _, d2 = _mods()
    from voice_analyser_synth.synth import bodycover as bc

    rows = []
    for s in settings:
        f = bc.rules(s["a_ct"], s["a_ta"], s["a_lc"])
        for place in PLACES:
            ra = _render(place, f, s["p_kpa"])
            src = _repeat_area(ra)
            if src is None:
                continue
            rb = _render(place, f, s["p_kpa"], area=src)
            ma, mb = d2._bands(ra["audio"]), d2._bands(rb["audio"])
            rows.append(dict(place=place, p_kpa=s["p_kpa"], a_ct=s["a_ct"], a_ta=s["a_ta"], a=ma, b=mb, d={k: ma[k] - mb[k] for k in ma},
                             src_vowel=d2._src(ra, 0.1, 0.25), src_murmur=d2._src(ra, 0.4, 0.55)))

    def meds(sel):
        return {p: {k: float(np.median([r["d"][k] for r in sel if r["place"] == p])) if any(r["place"] == p for r in sel) else float("nan")
                    for k in ("level", "band13", "band38")} for p in PLACES}

    pooled = meds(rows)
    verdict = _rule(pooled)
    per_p = {p: _rule(meds([r for r in rows if r["p_kpa"] == p])) for p in P_KPA}
    final = verdict if all(v == verdict for v in per_p.values()) else "unsettled by the operating point"
    return dict(pooled=pooled, verdict=verdict, per_pressure=per_p, final=final, rows=rows,
                n={p: sum(r["place"] == p for r in rows) for p in PLACES})


def partc():
    _, d2 = _mods()
    from voice_analyser_synth.synth import bodycover as bc

    d0, _ = _mods()
    res = {}
    for tag, a_ct, a_ta in (("modal", 0.22, 0.87), ("M2-like", 0.5, 0.1)):
        f = bc.rules(a_ct, a_ta, A_LC)
        res[tag] = {}
        for p in PLACES:
            ra = _render(p, f, 0.58)
            ok = _repeat_area(ra) is not None  # at least ten cycles in the first vowel (100-300 ms)
            res[tag][p] = dict(oscillates_vowel=bool(ok), **d2._bands(ra["audio"]))
    res["M2-like minus modal, 3-8 kHz"] = {p: res["M2-like"][p]["band38"] - res["modal"][p]["band38"] for p in PLACES}
    return res


def run(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    ok, settings = parta(out)
    if not ok:
        return
    b = partb(settings)
    c = partc()
    lines = ["D-183 Part B: (a) three-mass folds throughout minus (b) the vowel's glottal area repeated; medians over settings, dB "
             "(D-170 level, 1-3 kHz band, 3-8 kHz band)"]
    lines += [f"  /{p}/ (n {b['n'][p]}): level {b['pooled'][p]['level']:+.2f}, 1-3 kHz {b['pooled'][p]['band13']:+.2f}, 3-8 kHz "
              f"{b['pooled'][p]['band38']:+.2f}" for p in PLACES]
    lines.append(f"Pooled verdict: {b['verdict']}; per lung pressure: " + ", ".join(f"{p} kPa {v}" for p, v in b["per_pressure"].items()))
    lines.append(f"Part B: {b['final']}")
    sv = [r for r in b["rows"] if r["src_vowel"] and r["src_murmur"]]
    if sv:
        for k in ("f0", "oq", "peak_area"):
            dv = [r["src_murmur"][k] - r["src_vowel"][k] for r in sv]
            lines.append(f"  (a) source, murmur minus vowel, median {k}: {np.median(dv):+.3f} (n {len(dv)})")
    lines.append("Part C (reported): M2-like minus modal, murmur against vowel at 3-8 kHz: " + ", ".join(
        f"/{p}/ {v:+.2f}" for p, v in c["M2-like minus modal, 3-8 kHz"].items())
        + "; oscillating: " + ", ".join(f"{t} {all(c[t][p]['oscillates_vowel'] for p in PLACES)}" for t in ("modal", "M2-like")))
    print("\n".join(lines), flush=True)
    (out / "d183_partbc.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d183_partbc.json").write_text(json.dumps(dict(partb=b, partc=c), indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "run":
        run(Path(sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(2)
