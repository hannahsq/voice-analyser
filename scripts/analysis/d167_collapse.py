"""D-167: does a collapse of the high band (steep source tilt) and of the aspiration noise make F1 read low, between H1
and H2, on a back rounded vowel, and does it matter whether the collapse is sudden? Synthetic women's vowels at a falling
f0, read by v3.1 and D-160. CPU, inference only.

    python scripts/analysis/d167_collapse.py check            -> the stimuli's band levels (no model)
    python scripts/analysis/d167_collapse.py run [MODEL ...]  -> cache/d167/<model>.json (one process per model)
    python scripts/analysis/d167_collapse.py report           -> reports/analysis/d167/d167.{txt,json}
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports/analysis/d167"
CACHE = ROOT / "cache/d167"
FS = 16000
DUR = 3.0
FAMILIES = {"v3.1": ("d040_5b_s1_b20k", "d040_5b_s2_b20k"), "D-160": ("d160_s1", "d160_s2")}
# Peterson & Barney (1952), women's means, F1-F3; F4 fixed. /u/ and /ʊ/ decide; /ɑ/ is an open-vowel control
VOWELS = {"u": (370.0, 950.0, 2670.0), "ʊ": (470.0, 1160.0, 2680.0), "ɑ": (850.0, 1220.0, 2810.0)}
DECIDING = ("u", "ʊ")
F4 = 4300.0
BWS = (90.0, 110.0, 150.0, 200.0)
F0_START, F0_END = 210.0, 170.0
RD = 1.5
HNR_DB = 20.0
ASP_DROP_DB = 30.0  # the quiet arms: aspiration lowered by this much
LP_HZ, LP_ORDER = 1200.0, 4  # the tilt: zero-phase Butterworth low-pass on the voiced component only
SWITCH_S, XFADE_S = 1.5, 0.03
MEASURE = (1.6, 2.7)  # seconds; the same state in every arm (sudden arms switched at 1.5 s)
SEEDS = (30, 31, 32, 33, 34, 35)
# arm: (tilt, aspiration lowered, sudden)
ARMS = {"A0": (False, False, False), "T": (True, False, False), "N": (False, True, False), "TN": (True, True, False),
        "sT": (True, False, True), "sN": (False, True, True), "sTN": (True, True, True)}
UNDER = 0.8
UP, NONE = 0.10, 0.05
N_BOOT = 2000


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/analysis/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _components(F, seed):
    """Voiced and aspiration components of one clip (cascade, Rd on Fant's line, falling f0), and the control-rate f0."""
    from vocal_analysis.synth import sampler, tract, voice

    C = int(DUR * FS / voice.CTRL) + 1
    tc = np.arange(C) * voice.CTRL / FS
    pf = np.full((C, tract.N_POLES), np.nan)
    pb = pf.copy()
    pf[:, :4], pb[:, :4] = (*F, F4), BWS
    rng = np.random.default_rng(int(1670 + 1000 * seed + F[0]))
    f0 = np.linspace(F0_START, F0_END, C) * 2 ** sampler._smooth_noise(rng, C, 150, 0.3 / 12)
    tr = voice.Trajectories(f0=f0, rd=np.full(C, RD), voice_amp=np.clip(np.minimum(tc, tc[-1] - tc) / .02, 0, 1),
                            whisper_amp=np.zeros(C), fric_amp=np.zeros(C), poles_f=pf, poles_b=pb,
                            zeros_f=np.zeros((C, 0)), zeros_b=np.zeros((C, 0)))
    c = voice.synthesize(tr, rng, jitter=0.01, shimmer_db=0.5, hnr_db=HNR_DB)
    return c["voiced"], c["aspiration"], tc, f0


def _render(F, seed, arm):
    from scipy.signal import butter, sosfiltfilt

    tilt, quiet, sudden = ARMS[arm]
    v, a, tc, f0 = _components(F, seed)
    n = len(v)
    t = np.arange(n) / FS
    on = np.clip((t - SWITCH_S) / XFADE_S + 0.5, 0, 1) if sudden else np.ones(n)  # 0 before the switch, 1 after
    if tilt:
        lp = sosfiltfilt(butter(LP_ORDER, LP_HZ, "lowpass", fs=FS, output="sos"), v)
        v = (1 - on) * v + on * lp
    if quiet:
        a = ((1 - on) + on * 10 ** (-ASP_DROP_DB / 20)) * a
    y = v + a
    return 0.5 * y / np.abs(y).max(), tc, f0


def _keys():
    return [(arm, vw, sd) for arm in ARMS for vw in VOWELS for sd in SEEDS]


def _key(k):
    return f"{k[0]}|{k[1]}|s{k[2]}"


def _modes(p, centres, rel=0.3, sep_cents=150.0):
    """Local maxima >= rel x the peak, merged within sep_cents (the taller kept)."""
    pk = [i for i in range(1, len(p) - 1) if p[i] >= p[i - 1] and p[i] > p[i + 1] and p[i] >= rel * p.max()]
    pk.sort(key=lambda i: -p[i])
    keep = []
    for i in pk:
        if all(abs(1200 * np.log2(centres[i] / centres[j])) > sep_cents for j in keep):
            keep.append(i)
    return len(keep)


def _score(a, F, tc, f0c):
    from vocal_analysis.models.bins import FORMANT_AXIS

    t = a["t"]
    i = np.flatnonzero((t >= MEASURE[0]) & (t <= MEASURE[1]))
    i = i[(a["voiced_p"][i] > 0.5) & np.all(np.isfinite(a["formants"][i, :2]), 1)]
    if len(i) < 10:
        return None
    R = a["formants"][i]
    f0 = np.interp(t[i], tc, f0c)
    lg = a["formant_logits"][i]
    p = np.exp(lg - lg.max(-1, keepdims=True))
    C = FORMANT_AXIS.centres_hz
    return {"n": int(len(i)), "under": float(np.mean(R[:, 0] < UNDER * F[0])),
            "between": float(np.mean((R[:, 0] / f0 >= 1.2) & (R[:, 0] / f0 <= 1.8))),
            "f1_multi": float(np.mean([_modes(p[j, 0], C) >= 2 for j in range(len(i))])),
            "f2_multi": float(np.mean([_modes(p[j, 1], C) >= 2 for j in range(len(i))])),
            "e1": float(np.median(np.log2(R[:, 0] / F[0])) * 1200), "e2": float(np.median(np.log2(R[:, 1] / F[1])) * 1200)}


def cmd_check() -> None:
    """Mechanics only: band levels over the measured span, per arm, for one clip of each vowel; no model."""
    fr = np.fft.rfftfreq(640 * 4, 1 / FS)
    w = np.hanning(640)
    for vw, F in VOWELS.items():
        ref = None
        for arm in ARMS:
            y, _, _ = _render(F, SEEDS[0], arm)
            assert np.all(np.isfinite(y)) and len(y) >= DUR * FS
            lv = []
            for c in range(int(MEASURE[0] * FS), int(MEASURE[1] * FS) - 640, 160):
                S = np.abs(np.fft.rfft(y[c:c + 640] * w, 640 * 4)) ** 2
                lv.append([10 * np.log10(S[(fr >= lo) & (fr < hi)].sum()) for lo, hi in ((100, 1000), (1000, 2000), (2000, 5000))])
            lv = np.median(lv, 0)
            ref = lv if ref is None else ref
            print(f"{vw} {arm:4s} band levels re A0 (0.1-1k, 1-2k, 2-5k): " + " ".join(f"{x - r:+6.1f}" for x, r in zip(lv, ref)))


def cmd_run(models: list[str]) -> None:
    import torch

    from vocal_analysis.models.infer import load_teacher

    d165 = _mod("d165_mode_ratio")
    torch.set_num_threads(6)
    dev = torch.device("cpu")
    CACHE.mkdir(parents=True, exist_ok=True)
    for m in models:
        out = CACHE / f"{m}.json"
        if out.exists():
            continue
        md = load_teacher(str(ROOT / f"runs/{m}/ckpt_last.pt"), dev)[0]
        res = {}
        for k in _keys():
            F = VOWELS[k[1]]
            y, tc, f0 = _render(F, k[2], k[0])
            s = _score(d165._analyse_with_logits(md, y.astype(np.float32), dev), F, tc, f0)
            if s is not None:
                res[_key(k)] = s
        out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        print(m, len(res), flush=True)


def cmd_report() -> None:
    rng = np.random.default_rng(167)
    sc = {m: json.loads((CACHE / f"{m}.json").read_text(encoding="utf-8")) for ms in FAMILIES.values() for m in ms}

    def val(m, arm, vw, sd, q="under"):
        x = sc[m].get(_key((arm, vw, sd)))
        return np.nan if x is None else x[q]

    def contrast(m, hi, lo, vowels=DECIDING):
        d = np.array([val(m, hi, vw, sd) - val(m, lo, vw, sd) for vw in vowels for sd in SEEDS])
        d = d[np.isfinite(d)]
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)]
        return float(d.mean()), *map(float, np.percentile(b, [2.5, 97.5]))

    L = [f"D-167: back rounded vowels (/u/, /ʊ/; /ɑ/ as control; Peterson & Barney 1952 women), f0 {F0_START:g} -> {F0_END:g} Hz, "
         f"Rd {RD:g}, aspiration {HNR_DB:g} dB HNR (lowered {ASP_DROP_DB:g} dB in N arms); tilt = {LP_ORDER}th-order low-pass at {LP_HZ:g} Hz on the voiced part; "
         f"measured {MEASURE[0]:g}-{MEASURE[1]:g} s (sudden arms switch at {SWITCH_S:g} s)",
         f"underread: F1 < {UNDER} x true F1; between: read F1 / f0 in 1.2-1.8; multi: a second mode >= 0.3 of the peak", ""]
    for q, name in (("under", "underread share"), ("between", "F1 between H1 and H2"), ("f1_multi", "F1 multimodal"),
                    ("f2_multi", "F2 multimodal"), ("e1", "F1 error (c)"), ("e2", "F2 error (c)")):
        L.append(f"{name}, mean over seeds, per arm (/u/ /ʊ/ /ɑ/):")
        for m in sc:
            cells = []
            for arm in ARMS:
                v = [np.nanmean([val(m, arm, vw, sd, q) for sd in SEEDS]) for vw in VOWELS]
                cells.append(f"{arm}:" + "/".join(f"{x:.2f}" if q not in ("e1", "e2") else f"{x:+.0f}" for x in v))
            L.append(f"  {m:18s} " + "  ".join(cells))
        L.append("")
    readings, js = {}, {}
    rules = [("R1 state", "T", "A0"), ("R1 state", "N", "A0"), ("R1 state", "TN", "A0"),
             ("R2 sudden", "sT", "T"), ("R2 sudden", "sN", "N"), ("R2 sudden", "sTN", "TN")]
    for fam, ms in FAMILIES.items():
        for rule, hi, lo in rules:
            res = {m: contrast(m, hi, lo) for m in ms}
            js[f"{fam}|{hi}-{lo}"] = res
            up = all(r[0] >= UP and r[1] > 0 for r in res.values())
            flat = all(abs(r[0]) < NONE for r in res.values())
            rd = "more underread" if up else "no effect" if flat else "mixed"
            readings[f"{fam} {rule} {hi} - {lo}"] = rd
            ctl = {m: contrast(m, hi, lo, ("ɑ",)) for m in ms}
            L.append(f"{fam} {rule} {hi} - {lo}: " + "; ".join(f"{m} {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]" for m, r in res.items())
                     + f" -> {rd}   (/ɑ/: " + "; ".join(f"{r[0]:+.3f}" for r in ctl.values()) + ")")
    peak = max(np.nanmean([val(m, arm, vw, sd) for vw in DECIDING for sd in SEEDS]) for m in sc for arm in ARMS)
    if peak < NONE:
        readings["overall"] = "not reproduced (underread share < 0.05 in every arm and model)"
    L += ["", "Readings:"] + [f"  {k}: {v}" for k, v in readings.items()]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "d167.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "d167.json").write_text(json.dumps({"contrasts": js, "readings": readings, "scores": sc}, indent=1, ensure_ascii=False),
                                   encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    if a == ["check"]:
        cmd_check()
    elif a and a[0] == "run":
        cmd_run(a[1:] or [m for ms in FAMILIES.values() for m in ms])
    elif a == ["report"]:
        cmd_report()
    else:
        raise SystemExit(__doc__)
