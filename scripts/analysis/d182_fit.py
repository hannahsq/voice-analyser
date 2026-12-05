r"""D-182: D-181's bar-plate glottis (voice-analyser-synth `synth/barplate.py`, branch d180-bodycover) with its three
damping ratios fitted to Titze & Story (2002)'s Fig. 3, checked on their Figs. 5 and 2, then D-180's Parts A-C. See
decisions.md D-182.

    python d182_fit.py run OUT_DIR    (every step in order; each stops the run if it fails, as registered)

Operational choices fixed here before any of it ran: Part B's sensitivity combinations use the settings that oscillate
in Part A at the fitted damping, and a setting is left out of a combination if (a)'s first vowel gives fewer than ten
cycles at 100-300 ms (no source to repeat). Cycles are the A55 area's upward mean-crossings.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ZG = (0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0)
FS_IN = 128000.0
FIG5 = [(0.05, 0.25, 111, 0.165), (0.3, 0.25, 128, 0.15), (0.6, 0.25, 161, 0.13), (0.9, 0.25, 362, 0.035),
        (0.25, 0.05, 101, 0.29), (0.25, 0.3, 132, 0.14), (0.25, 0.6, 136, 0.10), (0.25, 0.9, 117, 0.085)]  # a_CT, a_TA
FIG2_IN = [(0.1, 0.5), (0.4, 0.5), (0.65, 0.5), (0.2, 0.525), (0.2, 0.475), (0.15, 0.45)]  # a_TA, a_LC
FIG2_OUT = [(0.2, 0.6), (0.2, 0.3), (0.9, 0.5), (0.7, 0.45)]
PLACES = ("m", "n", "ng")
PLACE_KEY = {"m": "m", "n": "n", "ng": "ng"}
T_V1, T_M0, T_M1, T_V2, DUR = 0.30, 0.35, 0.60, 0.65, 0.95
PORT = 0.3


def _mods():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import d176_bright as d6
    import d177_level as d7
    import d180_bodycover as d0
    import d181_barplate as d1

    return d0, d1, d6, d7


def _bp():
    from voice_analyser_synth.synth import barplate

    return barplate


# ----------------------------------------------------------------------------- Steps 1-2


def _match(f0, pk, f0_ref, pk_ref, d1):
    return bool(f0 == f0 and abs(f0 - f0_ref) <= d1.F0_TOL * f0_ref and abs(pk - pk_ref) <= d1.AREA_TOL * pk_ref)


def _err(f0, pk, f0_ref, pk_ref):
    ef = np.log(f0 / f0_ref) ** 2 if f0 == f0 else np.log(2.0) ** 2
    return float(ef + np.log(max(pk, 1e-6) / pk_ref) ** 2)


def fig3(zeta) -> dict:
    d0, d1, _, _ = _mods()
    bp = _bp()
    rows, n, e = [], 0, 0.0
    for fig, a_ct, a_ta, a_lc, f0_ref, pk_ref in d1.FIG3:
        area = bp.decoupled(bp.rules(a_ct, a_ta, a_lc).params(zeta), 0.8e4, int(0.2 * FS_IN), 1.0 / FS_IN)
        f0, pk = d1._fig_measures(area, FS_IN)
        ok = _match(f0, pk, f0_ref, pk_ref, d1)
        n += ok
        e += _err(f0, pk, f0_ref, pk_ref)
        rows.append(dict(fig=fig, a_ta=a_ta, a_lc=a_lc, f0=f0, peak=pk, paper=[f0_ref, pk_ref], match=ok))
    return dict(zeta=list(zeta), matches=n, err=e, rows=rows)


def step1(out: Path) -> dict:
    res = [fig3(z) for z in itertools.product(ZG, ZG, ZG)]
    res.sort(key=lambda r: (-r["matches"], r["err"]))
    acc = [r for r in res if r["matches"] >= 6]
    best = res[0]
    lines = [f"D-182 Step 1: damping grid {len(res)} combinations on Titze & Story Fig. 3; acceptable (>= 6 of 8): {len(acc)}",
             f"Fit: zeta (translation, rotation, body) = {best['zeta']}, {best['matches']} of 8, error {best['err']:.3f}",
             "Distribution of matches: " + ", ".join(f"{k}: {sum(r['matches'] == k for r in res)}" for k in range(9))]
    for r in best["rows"]:
        lines.append(f"  {r['fig']} a_TA {r['a_ta']:.3f} a_LC {r['a_lc']:.3f}: {r['f0']:.1f} Hz {r['peak']:.3f} cm^2 (paper {r['paper'][0]}, {r['paper'][1]}) "
                     f"{'yes' if r['match'] else 'no'}")
    lines.append("Top ten: " + "; ".join(f"{r['zeta']} {r['matches']} {r['err']:.2f}" for r in res[:10]))
    lines.append(f"Step 1: {'PASSED' if acc else 'FAILED'}")
    print("\n".join(lines), flush=True)
    (out / "d182_step1.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d182_step1.json").write_text(json.dumps(dict(ranked=res, n_acceptable=len(acc)), indent=1), encoding="utf-8")
    return dict(best=best, acceptable=acc, passed=bool(acc))


def step2(out: Path, zeta) -> bool:
    d0, d1, _, _ = _mods()
    bp = _bp()
    lines = [f"D-182 Step 2 (held out), zeta {list(zeta)}"]
    n5 = 0
    for a_ct, a_ta, f0_ref, pk_ref in FIG5:
        pl = bp.rules(a_ct, a_ta, 0.5, xi01=0.0005, xi02=0.0)
        f0, pk = d1._fig_measures(bp.decoupled(pl.params(zeta), 0.8e4, int(0.2 * FS_IN), 1.0 / FS_IN), FS_IN)
        ok = _match(f0, pk, f0_ref, pk_ref, d1)
        n5 += ok
        lines.append(f"  Fig. 5 a_CT {a_ct} a_TA {a_ta}: {f0:.1f} Hz {pk:.3f} cm^2 (paper {f0_ref}, {pk_ref}) {'yes' if ok else 'no'}")
    n2 = 0
    for pts, want in ((FIG2_IN, True), (FIG2_OUT, False)):
        for a_ta, a_lc in pts:
            area = bp.decoupled(bp.rules(0.2, a_ta, a_lc).params(zeta), 0.8e4, int(0.2 * FS_IN), 1.0 / FS_IN)
            f0, _ = d1._fig_measures(area, FS_IN)
            last = area[-int(0.1 * FS_IN):]
            osc = bool(f0 == f0 and np.ptp(last) >= 0.01)
            n2 += osc == want
            lines.append(f"  Fig. 2 a_TA {a_ta} a_LC {a_lc}: {'oscillates' if osc else 'no'} (paper: {'inside' if want else 'outside'}) "
                         f"{'agrees' if osc == want else 'DISAGREES'}")
    passed = n5 >= 6 and n2 >= 8
    lines.append(f"Fig. 5: {n5} of 8; Fig. 2: {n2} of 10 -> Step 2 {'PASSED' if passed else 'FAILED'}")
    print("\n".join(lines), flush=True)
    (out / "d182_step2.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return passed


# ----------------------------------------------------------------------------- Part A


def parta(out: Path, zeta) -> tuple[bool, list]:
    d0, _, _, _ = _mods()
    bp = _bp()
    from voice_analyser_synth.synth import kl

    shape, sub = d0.vowel_setup()
    n = int(d0.DUR * kl.FS)
    rows = []
    for p in d0.P_KPA:
        for a_ct in d0.A_CT:
            for a_ta in d0.A_TA:
                for a_lc in d0.A_LC:
                    r = bp.render([shape] * (n // kl.HOP + 2), bp.rules(a_ct, a_ta, a_lc), d0.lung(p, n), n, sub, zeta=tuple(zeta))
                    ok, info = d0.oscillates(r["area"], FS_IN)
                    row = dict(p_kpa=p, a_ct=a_ct, a_ta=a_ta, a_lc=a_lc, oscillates=ok, **info)
                    if ok:
                        row.update(d0.flow_measures(r["area"], r["ug_internal"], FS_IN))
                    rows.append(row)
    n_osc = sum(r["oscillates"] for r in rows)
    passed = n_osc >= len(rows) / 2
    lines = [f"D-182 Part A (bar-plate, zeta {list(zeta)}): {len(rows)} settings on Story's /A/ through KL; oscillating {n_osc}"]
    for p in d0.P_KPA:
        osc = [r for r in rows if r["p_kpa"] == p and r["oscillates"]]
        h = d0.HOLMBERG[p]
        if not osc:
            passed = False
            lines.append(f"  {p} kPa: no setting oscillates")
            continue
        med = {k: float(np.median([r[k] for r in osc])) for k in ("ac", "mfdr", "oq", "f0", "peak_area")}
        ok = {k: h[k][0] <= med[k] <= h[k][1] for k in ("ac", "mfdr", "oq")}
        ok["f0"] = d0.F0_RANGE[0] <= med["f0"] <= d0.F0_RANGE[1]
        passed &= all(ok.values())
        lines.append(f"  {p} kPa (Holmberg Table {h['table']}), {len(osc)} oscillating: AC flow {med['ac']:.3f} l/s ({h['ac'][0]}-{h['ac'][1]}) "
                     f"{'ok' if ok['ac'] else 'OUT'}; MFDR {med['mfdr']:.0f} ({h['mfdr'][0]}-{h['mfdr'][1]}) {'ok' if ok['mfdr'] else 'OUT'}; "
                     f"OQ {med['oq']:.2f} ({h['oq'][0]}-{h['oq'][1]}) {'ok' if ok['oq'] else 'OUT'}; f0 {med['f0']:.0f} Hz "
                     f"(gate 80-250; table {h['f0'][0]}-{h['f0'][1]}) {'ok' if ok['f0'] else 'OUT'}; peak area {med['peak_area']:.3f} cm^2")
    lines.append(f"Gate: {'PASSED' if passed else 'FAILED'}")
    for r in rows:
        lines.append(f"  {r['p_kpa']} {r['a_ct']} {r['a_ta']} {r['a_lc']}: " + (
            f"yes; {r['f0']:.0f} Hz, {r['ac']:.3f} l/s, {r['mfdr']:.0f} l/s^2, OQ {r['oq']:.2f}" if r["oscillates"] else f"no ({r['n_cycles']} cycles)"))
    print("\n".join(lines[:5 + len(d0.P_KPA)]), flush=True)
    (out / "d182_parta.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d182_parta.json").write_text(json.dumps(dict(rows=rows, passed=passed, zeta=list(zeta)), indent=1), encoding="utf-8")
    return passed, [r for r in rows if r["oscillates"]]


# ----------------------------------------------------------------------------- Part B and C


def utterance(place: str):
    """Frames (10 ms) of /A/ - murmur - /A/, the port per frame, the nose, the port position and the subglottal tract."""
    from voice_analyser_synth.synth import branches, interactive, kl, murmur, tube

    spk = tube.TubeSpeaker(tube.STORY_LENGTH_CM, np.ones(tube.N_SECTIONS), 1.0, 1.0, 1.0, 1.0)
    vow = tube.build_shape(*tube.STORY_VOWELS["A"], tube.STORY_LENGTH_CM)
    mur = murmur.murmur_shape(PLACE_KEY[place], spk, None, 0.0)
    n_fr = int(round(DUR * 100)) + 2
    t = np.arange(n_fr) * 0.01
    w = np.clip(np.minimum((t - T_V1) / (T_M0 - T_V1), (T_V2 - t) / (T_V2 - T_M1)), 0.0, 1.0)
    shapes = [vow if x <= 0 else (mur if x >= 1 else interactive.blend_shapes(vow, mur, float(x))) for x in w]
    dx = kl.section_length()
    return shapes, PORT * w, branches.nasal(tube.STORY_LENGTH_CM, dx), branches.port_position_cm(vow), \
        branches.subglottal(tube.STORY_LENGTH_CM, dx)


def _render(place, plate, p_kpa, zeta, area=None):
    from voice_analyser_synth.synth import kl

    d0, _, _, _ = _mods()
    bp = _bp()
    shapes, port, nas, port_cm, sub = utterance(place)
    n = int(DUR * kl.FS)
    return bp.render(shapes, plate, d0.lung(p_kpa, n), n, sub, nasal=nas, port_cm=port_cm, port_cm2=port, closable=True,
                     area_internal=area, zeta=tuple(zeta))


def _repeat_source(ra) -> np.ndarray | None:
    a, ad = ra["area"], ra["ad"]
    i0, i1 = int(0.1 * FS_IN), int(T_V1 * FS_IN)
    seg = a[i0:i1]
    z = np.flatnonzero((seg[:-1] < seg.mean()) & (seg[1:] >= seg.mean())) + i0
    if len(z) < 11:
        return None
    s, e = z[-11], z[-1]
    out = ad.copy()
    cyc = ad[s:e]
    k = len(out) - s
    out[s:] = np.tile(cyc, k // len(cyc) + 1)[:k]
    return out


def _bands(audio):
    _, _, d6, d7 = _mods()
    n = len(audio) // 160
    V = d6._vqt(audio, n)
    lev, b = d7.frame_feats(V)
    vf = np.arange(n)
    vow = (vf >= 5) & (vf < 25)
    mur = (vf >= 40) & (vf < 55)
    return dict(level=float(np.median(lev[mur]) - np.median(lev[vow])),
                band13=float(np.median(b[mur, 2]) - np.median(b[vow, 2])), band38=float(np.median(b[mur, 3]) - np.median(b[vow, 3])))


def _src(ra, t0, t1):
    """Per-cycle medians in a window of (a): f0, open quotient of the flow (D-180's 10 % rule), peak area."""
    i0, i1 = int(t0 * FS_IN), int(t1 * FS_IN)
    a, u = ra["area"][i0:i1], ra["ug_internal"][i0:i1]
    z = np.flatnonzero((a[:-1] < a.mean()) & (a[1:] >= a.mean()))
    if len(z) < 3:
        return None
    oq = [float(np.mean(u[i:j] > u[i:j].min() + 0.1 * np.ptp(u[i:j]))) for i, j in zip(z[:-1], z[1:])]
    return dict(f0=float(FS_IN / np.median(np.diff(z))), oq=float(np.median(oq)),
                peak_area=float(np.median([a[i:j].max() for i, j in zip(z[:-1], z[1:])])))


def partb(zeta, settings) -> dict:
    """Per place, (a) - (b) per setting; the rule on the medians."""
    bp = _bp()
    per = {p: [] for p in PLACES}
    for s in settings:
        plate = bp.rules(s["a_ct"], s["a_ta"], s["a_lc"])
        for place in PLACES:
            ra = _render(place, plate, s["p_kpa"], zeta)
            src = _repeat_source(ra)
            if src is None:
                continue
            rb = _render(place, plate, s["p_kpa"], zeta, area=src)
            ma, mb = _bands(ra["audio"]), _bands(rb["audio"])
            per[place].append(dict(setting=[s["p_kpa"], s["a_ct"], s["a_ta"], s["a_lc"]], a=ma, b=mb,
                                   d={k: ma[k] - mb[k] for k in ma}, src_vowel=_src(ra, 0.1, 0.25), src_murmur=_src(ra, 0.4, 0.55)))
    med = {p: {k: float(np.median([r["d"][k] for r in per[p]])) if per[p] else float("nan") for k in ("level", "band13", "band38")}
           for p in PLACES}
    mech = sum(med[p]["level"] <= -1.0 and med[p]["band13"] <= -0.5 for p in PLACES)
    none = all(abs(med[p]["level"]) < 0.5 and abs(med[p]["band13"]) < 0.5 for p in PLACES)
    verdict = "mechanical" if mech >= 2 else "not mechanical" if none else "partly"
    return dict(zeta=list(zeta), medians=med, n={p: len(per[p]) for p in PLACES}, verdict=verdict, rows=per)


def partc(zeta) -> dict:
    bp = _bp()
    out = {}
    for tag, a_ct, a_ta in (("M1", 0.1, 0.5), ("M2", 0.5, 0.0)):
        plate = bp.rules(a_ct, a_ta, 0.5)
        out[tag] = {p: _bands(_render(p, plate, 1.0, zeta)["audio"]) for p in PLACES}
    out["M2-M1 band 3-8 kHz"] = {p: out["M2"][p]["band38"] - out["M1"][p]["band38"] for p in PLACES}
    return out


def sensitivity(acc: list, best: dict) -> list:
    picks = []
    for i in range(3):
        for pick in (min(acc, key=lambda r: (r["zeta"][i], -r["matches"], r["err"])),
                     max(acc, key=lambda r: (r["zeta"][i], r["matches"], -r["err"]))):
            if pick["zeta"] != best["zeta"] and pick["zeta"] not in [p["zeta"] for p in picks]:
                picks.append(pick)
    return picks


def run(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    s1 = step1(out)
    if not s1["passed"]:
        return
    zeta = s1["best"]["zeta"]
    if not step2(out, zeta):
        return
    ok, settings = parta(out, zeta)
    if not ok:
        return
    lines = ["D-182 Part B: (a) bar-plate throughout minus (b) the vowel's source repeated; medians over settings (level, 1-3 kHz band, 3-8 kHz band; dB)"]
    results = [partb(zeta, settings)]
    for pick in sensitivity(s1["acceptable"], s1["best"]):
        results.append(partb(pick["zeta"], settings))
    for k, r in enumerate(results):
        lines.append(f"  {'fit' if k == 0 else 'sensitivity'} zeta {r['zeta']}: " + "; ".join(
            f"/{p}/ {r['medians'][p]['level']:+.2f} {r['medians'][p]['band13']:+.2f} {r['medians'][p]['band38']:+.2f} (n {r['n'][p]})" for p in PLACES)
            + f" -> {r['verdict']}")
    verdicts = {r["verdict"] for r in results}
    final = results[0]["verdict"] if len(verdicts) == 1 else "unsettled by the fit"
    lines.append(f"Part B: {final}")
    pc = partc(zeta)
    lines.append("Part C (reported): M2 - M1, murmur against vowel at 3-8 kHz (dB): " + ", ".join(f"/{p}/ {v:+.2f}" for p, v in pc["M2-M1 band 3-8 kHz"].items()))
    print("\n".join(lines), flush=True)
    (out / "d182_partbc.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d182_partbc.json").write_text(json.dumps(dict(partb=results, final=final, partc=pc), indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "run":
        run(Path(sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(2)
