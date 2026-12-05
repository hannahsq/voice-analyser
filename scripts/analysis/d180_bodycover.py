r"""D-180: is the source change during a closure mechanical? A Story-Titze body-cover glottis in KL. The model lives in
voice-analyser-synth (`synth/bodycover.py`, branch d180-bodycover): Story & Titze (1995), doi:10.1121/1.412234, with
Titze & Story (2002)'s rules, doi:10.1121/1.1496080. See decisions.md D-180 and its amendments.

    python d180_bodycover.py rules OUT_DIR       (the lumped constants, against Titze & Story's Figs. 7-8)
    python d180_bodycover.py decoupled OUT_DIR   (no tract, against their Fig. 3: implementation check, amendment 3)
    python d180_bodycover.py parta OUT_DIR       (Part A: the grid on Story's /A/ through KL, the validation gate)

Part A's operational definitions (fixed here before the grid was rendered): cycles are the area's upward crossings of
its mean after 200 ms. A setting *oscillates* if it has at least 40 cycles, every cycle's area swing (peak minus
minimum) is at least 0.02 cm^2 and every cycle's minimum lies within 10 % of the median swing of the median minimum
(each cycle closes, or comes as near as the others), and the median absolute cycle-to-cycle change of period is under
2 %. Measures per setting, medians over the cycles of the last 500 ms, from the glottal flow at the internal rate:
f0; AC flow (cycle peak minus minimum, l/s); MFDR (the largest negative flow derivative in the cycle, l/s^2); open
quotient (the share of the period with flow above its minimum plus 10 % of the AC flow).
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

A_CT, A_TA, A_LC, P_KPA = (0.1, 0.3, 0.5), (0.1, 0.3, 0.5), (0.45, 0.5), (0.8, 1.2)  # amendment 2
# Holmberg, Hillman & Perkell (1988), men (amendment 1): (lo, hi) ranges; flows l/s, MFDR l/s^2
HOLMBERG = {0.8: dict(table="AI (normal)", ac=(0.16, 0.42), mfdr=(139.5, 470.1), oq=(0.46, 0.77), f0=(93, 135)),
            1.2: dict(table="AIII (loud)", ac=(0.21, 0.59), mfdr=(247.5, 894.1), oq=(0.47, 0.75), f0=(98, 152))}
F0_RANGE = (80.0, 250.0)
DUR, SETTLE, LAST = 1.0, 0.2, 0.5


def _bc():
    from voice_analyser_synth.synth import bodycover

    return bodycover


# ----------------------------------------------------------------------------- implementation checks


def check_rules(out: Path):
    bc = _bc()
    out.mkdir(parents=True, exist_ok=True)
    lines = ["D-180 rules check: the three-mass constants (a_LC 0.5) to compare with Titze & Story (2002) Figs. 7-8",
             f"{'a_CT':>5} {'a_TA':>5} {'eps':>6} {'m1 g':>7} {'m2 g':>7} {'M g':>7} {'k1':>9} {'k2':>9} {'kc':>8} {'K':>9}"]
    for a_ct in (0.0, 0.2, 0.5, 0.8):
        for a_ta in (0.1, 0.25, 0.5, 0.75):
            r = asdict(bc.rules(a_ct, a_ta, 0.5))
            lines.append(f"{r['a_ct']:5.2f} {r['a_ta']:5.2f} {r['eps']:+6.3f} {r['m1']:7.4f} {r['m2']:7.4f} {r['M']:7.4f} "
                         f"{r['k1']:9.0f} {r['k2']:9.0f} {r['kc']:8.0f} {r['K']:9.0f}")
    print("\n".join(lines))
    (out / "d180_rules.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def decoupled_area(f, ps: float, dur: float = 0.2, fs: float = 128000.0) -> np.ndarray:
    bc = _bc()
    p, s = f.params(), np.zeros(6)
    out = np.empty(int(dur * fs))
    for i in range(len(out)):
        a1, a2 = bc._areas(p, s[0], s[1])
        out[i] = min(a1, a2)
        bc._fold_step(p, s, ps, 0.0, 1.0 / fs)
    return out


def _f0_peak(area: np.ndarray, fs: float, last: float = 0.1):
    a = area[-int(last * fs):]
    z = np.flatnonzero((a[:-1] < a.mean()) & (a[1:] >= a.mean()))
    if len(z) < 3 or np.ptp(a) < 1e-4:
        return np.nan, float(a.max()), float(a.min())
    return float(fs / np.median(np.diff(z))), float(np.median([a[i:j].max() for i, j in zip(z[:-1], z[1:])])), float(a.min())


def check_decoupled(out: Path):
    bc = _bc()
    out.mkdir(parents=True, exist_ok=True)
    fs = 128000.0
    cases = [("3a", 0.2, t, 0.5) for t in (0.025, 0.3, 0.5, 0.7)] + [("3b", 0.2, 0.25, l) for l in (0.425, 0.465, 0.5, 0.525)]
    ref = {("3a", 0.025): (111, 0.17), ("3a", 0.3): (128, 0.15), ("3a", 0.5): (131, 0.10), ("3a", 0.7): (123, 0.08),
           ("3b", 0.425): (114, 0.25), ("3b", 0.465): (156, 0.29), ("3b", 0.5): (121, 0.19), ("3b", 0.525): (113, 0.09)}
    lines = ["D-180 decoupled check (no tract, 0.8 kPa, 200 ms, last 100 ms), against Titze & Story (2002) Fig. 3 (their bar-plate model)",
             f"{'fig':>3} {'a_TA':>5} {'a_LC':>5} | {'f0':>6} {'peak':>6} {'min':>6} | paper f0, peak"]
    res = []
    for fig, a_ct, a_ta, a_lc in cases:
        f0, pk, mn = _f0_peak(decoupled_area(bc.rules(a_ct, a_ta, a_lc), 0.8 * bc.KPA, 0.2, fs), fs)
        key = (fig, a_ta if fig == "3a" else a_lc)
        lines.append(f"{fig:>3} {a_ta:5.3f} {a_lc:5.3f} | {f0:6.1f} {pk:6.3f} {mn:6.3f} | {ref[key][0]}, {ref[key][1]}")
        res.append(dict(fig=fig, a_ct=a_ct, a_ta=a_ta, a_lc=a_lc, f0=f0, peak=pk, min=mn, paper=ref[key]))
    print("\n".join(lines))
    (out / "d180_decoupled.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d180_decoupled.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------- Part A


def cycles(area: np.ndarray, fs: float, start: float) -> np.ndarray:
    a = area[int(start * fs):]
    m = a.mean()
    return np.flatnonzero((a[:-1] < m) & (a[1:] >= m)) + int(start * fs)


def oscillates(area: np.ndarray, fs: float) -> tuple[bool, dict]:
    z = cycles(area, fs, SETTLE)
    if len(z) < 41:
        return False, dict(n_cycles=int(max(len(z) - 1, 0)))
    pk = np.array([area[i:j].max() for i, j in zip(z[:-1], z[1:])])
    mn = np.array([area[i:j].min() for i, j in zip(z[:-1], z[1:])])
    sw = pk - mn
    per = np.diff(z).astype(float)
    jit = float(np.median(np.abs(np.diff(per)) / per[:-1]))
    ok = bool(sw.min() >= 0.02 and np.all(np.abs(mn - np.median(mn)) <= 0.1 * np.median(sw)) and jit < 0.02)
    return ok, dict(n_cycles=int(len(per)), swing_min=float(sw.min()), min_spread=float(np.ptp(mn)), period_jitter=jit)


def flow_measures(area: np.ndarray, ug: np.ndarray, fs: float) -> dict:
    z = cycles(area, fs, DUR - LAST)
    u = ug / 1000.0  # l/s
    du = np.diff(u, prepend=u[0]) * fs
    ac, mfdr, oq = [], [], []
    for i, j in zip(z[:-1], z[1:]):
        c = u[i:j]
        a = c.max() - c.min()
        ac.append(a)
        mfdr.append(-du[i:j].min())
        oq.append(float(np.mean(c > c.min() + 0.1 * a)))
    return dict(f0=float(fs / np.median(np.diff(z))), ac=float(np.median(ac)), mfdr=float(np.median(mfdr)),
                oq=float(np.median(oq)), peak_area=float(np.median([area[i:j].max() for i, j in zip(z[:-1], z[1:])])))


def vowel_setup():
    from voice_analyser_synth.synth import branches, kl, tube

    shape = tube.build_shape(*tube.STORY_VOWELS["A"], tube.STORY_LENGTH_CM)
    sub = branches.subglottal(tube.STORY_LENGTH_CM, kl.section_length())
    return shape, sub


def lung(p_kpa: float, n: int, fs: float = 16000.0) -> np.ndarray:
    return p_kpa * 1.0e4 * np.minimum(1.0, np.arange(n) / (0.02 * fs))  # a 20 ms onset ramp


def parta(out: Path):
    from voice_analyser_synth.synth import kl

    bc = _bc()
    out.mkdir(parents=True, exist_ok=True)
    shape, sub = vowel_setup()
    n = int(DUR * kl.FS)
    fs_in = kl.FS * kl.OVERSAMPLE
    rows = []
    for p in P_KPA:
        for a_ct in A_CT:
            for a_ta in A_TA:
                for a_lc in A_LC:
                    f = bc.rules(a_ct, a_ta, a_lc)
                    r = bc.render([shape] * (n // kl.HOP + 2), f, lung(p, n), n, subglottal=sub)
                    ok, info = oscillates(r["area"], fs_in)
                    row = dict(p_kpa=p, a_ct=a_ct, a_ta=a_ta, a_lc=a_lc, oscillates=ok, **info)
                    if ok:
                        row.update(flow_measures(r["area"], r["ug_internal"], fs_in))
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    n_osc = sum(r["oscillates"] for r in rows)
    lines = [f"D-180 Part A: {len(rows)} settings on Story's /A/ through KL ({DUR:.0f} s each); oscillating {n_osc}"]
    passed = n_osc >= len(rows) / 2
    groups = {}
    for p in P_KPA:
        osc = [r for r in rows if r["p_kpa"] == p and r["oscillates"]]
        h = HOLMBERG[p]
        if not osc:
            groups[p] = dict(n=0, passed=False)
            passed = False
            lines.append(f"  {p} kPa (Holmberg Table {h['table']}): no setting oscillates")
            continue
        med = {k: float(np.median([r[k] for r in osc])) for k in ("ac", "mfdr", "oq", "f0", "peak_area")}
        ok = {k: h[k][0] <= med[k] <= h[k][1] for k in ("ac", "mfdr", "oq")}
        ok["f0"] = F0_RANGE[0] <= med["f0"] <= F0_RANGE[1]
        g_pass = all(ok.values())
        passed &= g_pass
        groups[p] = dict(n=len(osc), medians=med, within=ok, passed=g_pass)
        lines.append(f"  {p} kPa (Holmberg Table {h['table']}), {len(osc)} oscillating: AC flow {med['ac']:.3f} l/s "
                     f"({h['ac'][0]}-{h['ac'][1]}) {'ok' if ok['ac'] else 'OUT'}; MFDR {med['mfdr']:.0f} l/s^2 "
                     f"({h['mfdr'][0]}-{h['mfdr'][1]}) {'ok' if ok['mfdr'] else 'OUT'}; OQ {med['oq']:.2f} ({h['oq'][0]}-{h['oq'][1]}) "
                     f"{'ok' if ok['oq'] else 'OUT'}; f0 {med['f0']:.0f} Hz ({F0_RANGE[0]:.0f}-{F0_RANGE[1]:.0f}; table "
                     f"{h['f0'][0]}-{h['f0'][1]}) {'ok' if ok['f0'] else 'OUT'}; peak area {med['peak_area']:.3f} cm^2")
    lines.append(f"Gate: {'PASSED' if passed else 'FAILED'} (at least half oscillate: {n_osc} of {len(rows)}; each pressure group's medians in range)")
    lines.append("Per setting (p kPa, a_CT, a_TA, a_LC): oscillates; f0, AC, MFDR, OQ")
    for r in rows:
        lines.append(f"  {r['p_kpa']} {r['a_ct']} {r['a_ta']} {r['a_lc']}: " + (
            f"yes; {r['f0']:.0f} Hz, {r['ac']:.3f} l/s, {r['mfdr']:.0f} l/s^2, OQ {r['oq']:.2f}" if r["oscillates"]
            else f"no ({r['n_cycles']} cycles" + (f", min swing {r['swing_min']:.3f}, min spread {r['min_spread']:.3f}, "
                                                    f"period jitter {r['period_jitter']:.3f})" if "swing_min" in r else ")")))
    print("\n".join(lines))
    (out / "d180_parta.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "d180_parta.json").write_text(json.dumps(dict(rows=rows, groups={str(k): v for k, v in groups.items()}, passed=passed), indent=1),
                                         encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "rules":
        check_rules(Path(sys.argv[2]))
    elif cmd == "decoupled":
        check_decoupled(Path(sys.argv[2]))
    elif cmd == "parta":
        parta(Path(sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(2)
