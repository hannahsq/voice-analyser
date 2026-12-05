r"""D-184: Galindo et al. (2017)'s posterior gap (triangular glottis) and turbulent noise in D-180's three-mass glottis,
at D-183's region. The kernel is voice-analyser-synth's `synth/bodycover.py` on branch d180-bodycover (`pgd_cm`,
`n_strips`, `noise`, `galindo_noise`). See decisions.md D-184.

    python d184_gap.py step1 OUT_DIR                 (the implementation check)
    python d184_gap.py arm OUT_DIR RUN_DIR PGD_MM NOISE   (Part A and Part B's renders for one arm; NOISE 0 or 1)
    python d184_gap.py counterfactual OUT_DIR        (D-183's rule at 0.48 mm, no noise)
    python d184_gap.py summarise OUT_DIR RUN_DIR     (the gate and the three verdicts)

Arms write `d184_arm_<pgd>_<noise>.json` to OUT_DIR and their audio to RUN_DIR (not committed).

Measures as D-183 (Holmberg et al.'s filtering for the flows; D-182's utterance and frames for murmur minus vowel).
Reported bandwidths: covariance LPC, order 18, on the 16 kHz audio with no pre-emphasis, over the vowel (50-250 ms) and the
murmur (400-550 ms); the vowel's F1 is the lowest pole above 300 Hz with a bandwidth under 500 Hz, the murmur's lowest
pole the lowest above 150 Hz with a bandwidth under 500 Hz.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

A_CT, A_TA, A_LC, P_KPA = (0.13, 0.22, 0.32), (0.78, 0.87, 0.95), 0.458, (0.48, 0.58, 0.68)
PGD_MM = (0.0, 0.12, 0.48)
PGD_REPORTED = 1.5
DECIDE = 0.48
SEED = 1841
FS_IN = 128000.0
PLACES = ("m", "n", "ng")
HNR_BAND = (33.0, 53.0)
CENTRAL = (0.58, 0.22, 0.87)


def _mods():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import d180_bodycover as d0
    import d182_fit as d2
    import d183_region as d3

    return d0, d2, d3


def _noise(n_internal: int):
    from voice_analyser_synth.synth import bodycover as bc

    return bc.galindo_noise(n_internal, FS_IN, SEED)


def _vowel(p_kpa, a_ct, a_ta, pgd_mm, noise, n_strips=32, area=None):
    d0, _, _ = _mods()
    from voice_analyser_synth.synth import bodycover as bc
    from voice_analyser_synth.synth import kl

    shape, sub = d0.vowel_setup()
    n = int(d0.DUR * kl.FS)
    nz = _noise(n * kl.OVERSAMPLE) if noise else None
    return bc.render([shape] * (n // kl.HOP + 2), bc.rules(a_ct, a_ta, A_LC), d0.lung(p_kpa, n), n, subglottal=sub,
                     pgd_cm=pgd_mm / 10.0, n_strips=n_strips, noise=nz, area_internal=area)


def _utt(place, p_kpa, a_ct, a_ta, pgd_mm, noise, area=None):
    _, d2, _ = _mods()
    d0, _, _ = _mods()
    from voice_analyser_synth.synth import bodycover as bc
    from voice_analyser_synth.synth import kl

    shapes, port, nas, port_cm, sub = d2.utterance(place)
    n = int(d2.DUR * kl.FS)
    nz = _noise(n * kl.OVERSAMPLE) if noise else None
    return bc.render(shapes, bc.rules(a_ct, a_ta, A_LC), d0.lung(p_kpa, n), n, subglottal=sub, nasal=nas,
                     port_cm=port_cm, port_cm2=port, closable=True, area_internal=area, pgd_cm=pgd_mm / 10.0, noise=nz)


def _flows(r):
    d0, _, d3 = _mods()
    ok, info = d0.oscillates(r["area"], FS_IN)
    row = dict(oscillates=ok, **info)
    if ok:
        uf = d3.holmberg_filter(r["ug_internal"])
        row.update(d0.flow_measures(r["area"], uf, FS_IN))
        z = d0.cycles(r["area"], FS_IN, d0.DUR - d0.LAST)
        row["min_flow"] = float(np.median([uf[i:j].min() for i, j in zip(z[:-1], z[1:])]) / 1000.0)
    return row


def _band_energy(x, lo, hi, fs=16000.0):
    X = np.fft.rfft(x * np.hanning(len(x)))
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    return float(np.sum(np.abs(X[(f >= lo) & (f < hi)]) ** 2))


def step1(out: Path):
    from voice_analyser_synth.synth import bodycover as bc

    out.mkdir(parents=True, exist_ok=True)
    d0, _, _ = _mods()
    ref = {(r["p_kpa"], r["a_ct"], r["a_ta"]): r for r in json.loads(
        (Path(__file__).resolve().parents[2] / "reports/analysis/d183/d183_parta.json").read_text(encoding="utf-8"))["rows"]}
    lines, ok_all = ["D-184 Step 1"], True

    def sf3(a, b):  # amendment 1: the same means a relative difference under 0.05 %
        return abs(a - b) <= 5e-4 * abs(b)

    lines.append("(1) PGD 0 in the strip code against D-183's Part A (relative difference under 0.05 %, amendment 1):")
    for s in ((0.48, 0.13, 0.78), CENTRAL, (0.68, 0.32, 0.95)):
        r = _flows(_vowel(*s, 0.0, False))
        same = all(sf3(r[k], ref[s][k]) for k in ("ac", "mfdr", "oq", "f0"))
        ok_all &= same
        lines.append(f"  {s}: AC {r['ac']:.4g} ({ref[s]['ac']:.4g}), MFDR {r['mfdr']:.4g} ({ref[s]['mfdr']:.4g}), "
                     f"OQ {r['oq']:.4g} ({ref[s]['oq']:.4g}), f0 {r['f0']:.4g} ({ref[s]['f0']:.4g}) -> {'same' if same else 'DIFFERENT'}")
    pgd05 = 2 * bc.LA_CM * np.sin(np.radians(0.5))
    pgo = bc.pgo_cm2(pgd05) * 100.0
    ok_pgo = abs(pgo - 1.0) <= 0.05
    ok_all &= ok_pgo
    lines.append(f"(2) rotation 0.5 deg: PGD {pgd05 * 10:.3f} mm, PGO {pgo:.3f} mm^2 (about 1, within 5 %) -> {'ok' if ok_pgo else 'OUT'}")
    r32, r128 = _flows(_vowel(*CENTRAL, DECIDE, False)), _flows(_vowel(*CENTRAL, DECIDE, False, n_strips=128))
    ok_s = r32["oscillates"] and r128["oscillates"] and all(abs(r32[k] / r128[k] - 1) <= 0.01 for k in ("ac", "mfdr"))
    ok_all &= ok_s
    lines.append(f"(3) PGD {DECIDE} mm, 32 against 128 strips: AC {r32.get('ac', np.nan):.4g} / {r128.get('ac', np.nan):.4g}, "
                 f"MFDR {r32.get('mfdr', np.nan):.4g} / {r128.get('mfdr', np.nan):.4g} -> {'ok' if ok_s else 'OUT'}")
    # (4), amendment 1: the gate with the folds' motion held fixed; the feedback and the vowel's bands reported
    _, d2, _ = _mods()
    free0 = _vowel(*CENTRAL, 0.12, False)
    free1 = _vowel(*CENTRAL, 0.12, True)
    fix0 = _vowel(*CENTRAL, 0.12, False, area=free0["area"])
    fix1 = _vowel(*CENTRAL, 0.12, True, area=free0["area"])
    i0 = int((d0.DUR - d0.LAST) * 16000)
    ev, en = _band_energy(fix0["audio"][i0:], 0, 5000), _band_energy((fix1["audio"] - fix0["audio"])[i0:], 0, 5000)
    hnr = 10 * np.log10(ev / en) if en > 0 else np.inf
    ok_n = HNR_BAND[0] <= hnr <= HNR_BAND[1]
    j0 = int((d0.DUR - d0.LAST) * FS_IN)
    rf, rx = np.std(free1["un_internal"][j0:]), np.std(fix1["un_internal"][j0:])
    fb = 20 * np.log10(rf / rx) if rf > 0 and rx > 0 else np.nan
    same0 = float(np.max(np.abs(fix0["audio"] - free0["audio"])) / np.max(np.abs(free0["audio"])))
    lines.append(f"(4) noise level at {CENTRAL}, PGD 0.12 mm, folds' motion held fixed: HNR 0-5 kHz {hnr:.1f} dB (43 +- 10) -> "
                 f"{'ok' if ok_n else 'OUT: the noise arms do not run'}")
    lines.append(f"    (prescribed area without noise against the free render: max difference {same0:.1e} of the peak)")
    lines.append(f"    reported, the folds' feedback on the noise: noise flow RMS free {rf:.3g} against fixed {rx:.3g} cm^3/s, "
                 f"{fb:+.2f} dB ({'over 1 dB: significant; gate figure corrected ' + f'{hnr - fb:.1f} dB' if abs(fb) > 1 else 'within 1 dB'})")
    lines.append(f"    reported, the AC flow (unfiltered, last 0.5 s): {np.ptp(free0['ug_internal'][j0:]):.0f} cm^3/s")
    import d176_bright as d6
    import d177_level as d7

    def vb(y):
        n = len(y) // 160
        lev, B = d7.frame_feats(d6._vqt(y, n))
        k = np.arange(n) >= int((d0.DUR - d0.LAST) * 100)
        return np.median(lev[k]), np.median(B[k], 0)

    (l0, b0), (l1, b1) = vb(free0["audio"]), vb(free1["audio"])
    lines.append(f"    reported, the vowel with noise minus without (free renders): level {l1 - l0:+.2f} dB; bands "
                 + " / ".join(f"{x:+.2f}" for x in b1 - b0) + " (40-300 / 300-1000 / 1000-3000 / 3000-8000 Hz)")

    passed = bool(ok_all)
    lines.append(f"Step 1 (1-3): {'PASSED' if passed else 'FAILED'}; noise arms: {'run' if ok_n else 'not run'}")
    print("\n".join(lines), flush=True)
    (out / "d184_step1.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d184_step1.json").write_text(json.dumps(dict(passed=passed, noise_ok=bool(ok_n), hnr=float(hnr)), indent=1),
                                         encoding="utf-8")


def _lpc_poles(x, order=18, fs=16000.0):
    x = np.asarray(x, float)
    X = np.column_stack([x[order - k - 1:len(x) - k - 1] for k in range(order)])
    a, *_ = np.linalg.lstsq(X, x[order:], rcond=None)
    r = np.roots(np.concatenate([[1.0], -a]))
    r = r[np.imag(r) > 0]
    f = np.angle(r) * fs / (2 * np.pi)
    bw = -np.log(np.abs(r)) * fs / np.pi
    o = np.argsort(f)
    return f[o], bw[o]


def _lowest(x, fmin):
    f, bw = _lpc_poles(x)
    k = np.flatnonzero((f > fmin) & (bw < 500.0))
    return (float(f[k[0]]), float(bw[k[0]])) if len(k) else (np.nan, np.nan)


def arm(out: Path, run: Path, pgd_mm: float, noise: bool):
    _, d2, d3 = _mods()
    out.mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=True)
    tag = f"{pgd_mm:g}_{int(noise)}"
    rows, audio = [], {}
    for p in P_KPA:
        for a_ct in A_CT:
            for a_ta in A_TA:
                row = dict(p_kpa=p, a_ct=a_ct, a_ta=a_ta, **_flows(_vowel(p, a_ct, a_ta, pgd_mm, noise)), places={})
                if row["oscillates"]:
                    for place in PLACES:
                        ra = _utt(place, p, a_ct, a_ta, pgd_mm, noise)
                        usable = d3._repeat_area(ra) is not None
                        y = ra["audio"]
                        audio[f"{p}_{a_ct}_{a_ta}_{place}"] = y
                        vf, vb = _lowest(y[int(0.05 * 16000):int(0.25 * 16000)], 300.0)
                        mf, mb = _lowest(y[int(0.40 * 16000):int(0.55 * 16000)], 150.0)
                        row["places"][place] = dict(usable=usable, **d2._bands(y), f1=vf, b1=vb, murmur_f=mf, murmur_b=mb,
                                                    src_vowel=d2._src(ra, 0.1, 0.25), src_murmur=d2._src(ra, 0.4, 0.55))
                rows.append(row)
                print(tag, p, a_ct, a_ta, row["oscillates"], flush=True)
    np.savez_compressed(run / f"d184_audio_{tag}.npz", **audio)
    (out / f"d184_arm_{tag}.json").write_text(json.dumps(dict(pgd_mm=pgd_mm, noise=noise, rows=rows), indent=1, default=float),
                                              encoding="utf-8")


def counterfactual(out: Path):
    _, d2, d3 = _mods()
    rows = []
    arm_rows = json.loads((out / f"d184_arm_{DECIDE:g}_0.json").read_text(encoding="utf-8"))["rows"]
    for s in arm_rows:
        if not s["oscillates"]:
            continue
        for place in PLACES:
            ra = _utt(place, s["p_kpa"], s["a_ct"], s["a_ta"], DECIDE, False)
            src = d3._repeat_area(ra)
            if src is None:
                continue
            rb = _utt(place, s["p_kpa"], s["a_ct"], s["a_ta"], DECIDE, False, area=src)
            ma, mb = d2._bands(ra["audio"]), d2._bands(rb["audio"])
            rows.append(dict(place=place, p_kpa=s["p_kpa"], d={k: ma[k] - mb[k] for k in ma}))

    def meds(sel):
        return {p: {k: float(np.median([r["d"][k] for r in sel if r["place"] == p])) if any(r["place"] == p for r in sel)
                    else float("nan") for k in ("level", "band13", "band38")} for p in PLACES}

    pooled = meds(rows)
    verdict = d3._rule(pooled)
    per_p = {p: d3._rule(meds([r for r in rows if r["p_kpa"] == p])) for p in P_KPA}
    final = verdict if all(v == verdict for v in per_p.values()) else "unsettled by the operating point"
    (out / "d184_counterfactual.json").write_text(json.dumps(dict(pooled=pooled, verdict=verdict, per_pressure=per_p,
                                                                  final=final, rows=rows), indent=1), encoding="utf-8")
    print("counterfactual:", final, pooled, flush=True)


def _gate(rows):
    _, _, d3 = _mods()
    osc = [r for r in rows if r["oscillates"]]
    med = {k: float(np.median([r[k] for r in osc])) for k in ("ac", "mfdr", "oq", "f0", "peak_area", "min_flow")} if osc else {}
    within = {k: d3.HOLMBERG_N[k][0] <= med[k] <= d3.HOLMBERG_N[k][1] for k in d3.HOLMBERG_N} if osc else {}
    if osc:
        within["f0"] = d3.F0_RANGE[0] <= med["f0"] <= d3.F0_RANGE[1]
    return len(osc), med, len(osc) >= 14 and bool(within) and all(within.values())


def _rule(med):
    helps = sum(med[p]["level"] <= -1.0 and med[p]["band13"] <= -0.5 for p in PLACES)
    none = all(abs(med[p]["level"]) < 0.5 and abs(med[p]["band13"]) < 0.5 for p in PLACES)
    return "helps" if helps >= 2 else "doesn't" if none else "partly"


def _compare(A, B):
    """Per place, medians over settings usable in both arms of (A - B) murmur-minus-vowel measures."""
    key = lambda r: (r["p_kpa"], r["a_ct"], r["a_ta"])
    bmap = {key(r): r for r in B["rows"]}
    med, n = {}, {}
    for p in PLACES:
        d = []
        for r in A["rows"]:
            s = bmap.get(key(r))
            if s is None or p not in r["places"] or p not in s["places"]:
                continue
            ra, rb = r["places"][p], s["places"][p]
            if not (ra["usable"] and rb["usable"]):
                continue
            d.append({k: ra[k] - rb[k] for k in ("level", "band13", "band38", "b1", "murmur_b", "murmur_f")})
        n[p] = len(d)
        med[p] = {k: float(np.nanmedian([x[k] for x in d])) if d else float("nan") for k in ("level", "band13", "band38", "b1",
                                                                                             "murmur_b", "murmur_f")}
    return med, n


def summarise(out: Path, run: Path):
    _, d2, _ = _mods()
    st1 = json.loads((out / "d184_step1.json").read_text(encoding="utf-8"))
    arms = {}
    for f in sorted(out.glob("d184_arm_*.json")):
        a = json.loads(f.read_text(encoding="utf-8"))
        arms[(a["pgd_mm"], bool(a["noise"]))] = a
    lines = [f"D-184 summary. Step 1 {'passed' if st1['passed'] else 'FAILED'}; noise HNR {st1['hnr']:.1f} dB "
             f"({'noise arms run' if st1['noise_ok'] else 'noise arms not run'})", "Part A (medians over oscillating settings):"]
    gates = {}
    for k in sorted(arms):
        n, med, ok = _gate(arms[k]["rows"])
        gates[k] = ok
        lines.append(f"  PGD {k[0]:g} mm, noise {int(k[1])}: {n}/27 oscillate; AC {med.get('ac', np.nan):.3f} l/s, MFDR "
                     f"{med.get('mfdr', np.nan):.0f}, OQ {med.get('oq', np.nan):.2f}, f0 {med.get('f0', np.nan):.0f}, min flow "
                     f"{med.get('min_flow', np.nan):.3f} l/s (Perkell 0.08 +- 0.05), peak area {med.get('peak_area', np.nan):.3f}"
                     f" -> {'pass' if ok else 'fail'}")
    decide = DECIDE if gates.get((DECIDE, False)) else 0.12 if gates.get((0.12, False)) else None
    lines.append(f"Gate (0.48 mm without noise, else 0.12 mm): deciding arm {decide}")
    res = dict(gates={f"{k[0]:g}_{int(k[1])}": v for k, v in gates.items()}, decide=decide, comparisons={})
    if decide is not None:
        comps = [("gap", (decide, False), (0.0, False)), ("noise", (decide, True), (decide, False)),
                 ("both", (decide, True), (0.0, False))]
        others = [g for g in (0.12, DECIDE, PGD_REPORTED) if g != decide]
        rep = [("gap", (g, False), (0.0, False)) for g in others] + \
              [("noise", (g, True), (g, False)) for g in [0.0] + others] + \
              [("both", (g, True), (0.0, False)) for g in others]
        for label, A, B, deciding in [(*c, True) for c in comps] + [(*c, False) for c in rep]:
            if A not in arms or B not in arms or (A[1] and not st1["noise_ok"]):
                continue
            med, n = _compare(arms[A], arms[B])
            v = _rule(med)
            name = f"{label}: PGD {A[0]:g}{' + noise' if A[1] else ''} minus PGD {B[0]:g}{' + noise' if B[1] else ''}"
            res["comparisons"][name] = dict(deciding=deciding, verdict=v, medians=med, n=n)
            lines.append(f"{'DECIDING' if deciding else 'reported'} {name}: {v}")
            for p in PLACES:
                m = med[p]
                lines.append(f"    /{p}/ (n {n[p]}): level {m['level']:+.2f}, 1-3 kHz {m['band13']:+.2f}, 3-8 kHz {m['band38']:+.2f}; "
                             f"vowel B1 {m['b1']:+.1f} Hz, murmur pole {m['murmur_f']:+.1f} Hz, its bandwidth {m['murmur_b']:+.1f} Hz")
    # the noise's own murmur-minus-vowel level, and /m/'s peak area
    for g in (0.0, 0.12, DECIDE, PGD_REPORTED):
        fa, fb = run / f"d184_audio_{g:g}_1.npz", run / f"d184_audio_{g:g}_0.npz"
        if fa.exists() and fb.exists() and st1["noise_ok"]:
            A, B = np.load(fa), np.load(fb)
            lv = {p: [] for p in PLACES}
            for k in A.files:
                if k in B.files:
                    lv[k.rsplit("_", 1)[1]].append(d2._bands(A[k] - B[k])["level"])
            res.setdefault("noise_level", {})[f"{g:g}"] = {p: float(np.median(v)) if v else float("nan") for p, v in lv.items()}
            lines.append(f"  noise alone, murmur minus vowel level at PGD {g:g}: " + ", ".join(
                f"/{p}/ {np.median(v):+.2f}" for p, v in lv.items() if v))
    for g in (0.0, 0.12, DECIDE):
        a = arms.get((g, False))
        if a:
            pk = [(r["places"]["m"]["src_vowel"]["peak_area"], r["places"]["m"]["src_murmur"]["peak_area"]) for r in a["rows"]
                  if "m" in r["places"] and r["places"]["m"]["src_vowel"] and r["places"]["m"]["src_murmur"]]
            if pk:
                lines.append(f"  /m/ peak area vowel -> murmur at PGD {g:g}: {np.median([x[0] for x in pk]):.3f} -> "
                             f"{np.median([x[1] for x in pk]):.3f} cm^2 (n {len(pk)})")
    cf = out / "d184_counterfactual.json"
    if cf.exists():
        c = json.loads(cf.read_text(encoding="utf-8"))
        lines.append(f"D-183's counterfactual at {DECIDE} mm: {c['final']} (pooled {c['verdict']}; per pressure {c['per_pressure']})")
        for p in PLACES:
            m = c["pooled"][p]
            lines.append(f"    /{p}/: level {m['level']:+.2f}, 1-3 kHz {m['band13']:+.2f}, 3-8 kHz {m['band38']:+.2f}")
    print("\n".join(lines), flush=True)
    (out / "d184_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d184_summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "step1" and len(sys.argv) == 3:
        step1(Path(sys.argv[2]))
    elif cmd == "arm" and len(sys.argv) == 6:
        arm(Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]), sys.argv[5] == "1")
    elif cmd == "counterfactual" and len(sys.argv) == 3:
        counterfactual(Path(sys.argv[2]))
    elif cmd == "summarise" and len(sys.argv) == 4:
        summarise(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        print(__doc__)
        sys.exit(2)
