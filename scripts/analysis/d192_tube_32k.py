r"""D-192: the interactive tube's coupled loop at 32 kHz (`interactive_oversample` 2) as the accurate render and clean
reference, against as is (16 kHz), D-191's 7 kHz roll-off and the uncoupled render; 64 kHz on 20 clips for convergence.
See decisions.md D-192.

    python d192_tube_32k.py run OUT      (CPU: 160 clips x 4 renders, then 64 kHz on the first 20 with voiced frames)
    python d192_tube_32k.py report OUT   (CPU: the decision -> OUT/d192.txt)
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d191_tube_nyquist import CENTRES, _bands, _frames, _share_hi  # noqa: E402  (D-191's measures, unchanged)

N_CLIPS = int(os.environ.get("D192_N", 160))
N_O4 = int(os.environ.get("D192_N_O4", 20))
SEED = 5192
ARMS = {"asis": dict(), "o2": dict(interactive_oversample=2), "r7": dict(interactive_z_rolloff_hz=7000.0),
        "unc": dict(interactive_coupled=False)}
OSC_MAX = 0.01  # rule 1: at most 1 % of a clip's voiced frames oscillating
FLOW_NYQ_DB = -40.0  # rule 2: the loop's flow above 0.75 of its Nyquist
S_MED_DB, S_MAX_DB, S_MIN_CLIPS = 0.5, 1.5, 19  # rule 3, of N_O4 clips


def _cfg(**kw):
    import d059_realness as d9
    return replace(d9.synth_config(), p_tube=1.0, p_interactive=1.0, **kw)


def _render(i, kw):
    from voice_analyser_synth.synth import interactive, sampler
    orig = interactive.render
    got = {}

    def spy(*a, **k):
        r = orig(*a, **k)
        got["flow_os"] = r.get("flow_os")
        return r

    interactive.render = spy
    try:
        t0 = time.perf_counter()
        c = sampler.generate(i, _cfg(**kw), SEED)
        dt = time.perf_counter() - t0
    finally:
        interactive.render = orig
    x = c.audio.astype(float)
    L = c.labels
    fr = _frames(x, L["t"], L["voiced"], L["f0"])
    rec = {"audio": c.audio.astype(np.float32), "hi": _share_hi(x), "bands": _bands(x, L["t"], L["voiced"]),
           "frames": fr, "osc": float(np.mean(fr[:, 1] > 0)) if len(fr) else np.nan, "time": dt}
    fo = got.get("flow_os")
    if fo is not None:
        m = kw.get("interactive_oversample", 1)
        s = np.abs(np.fft.rfft(np.asarray(fo, float))) ** 2
        f = np.fft.rfftfreq(len(fo), 1 / (16000 * m))
        rec["flow_nyq"] = float(10 * np.log10(s[f >= 0.75 * 8000 * m].sum() / s.sum())) if s.sum() > 0 else np.nan
    return c, rec


def _one(args):
    i, out = args
    p = out / "clips" / f"{i:04d}.npz"
    if p.exists():
        return i
    rec = {}
    for name, kw in ARMS.items():
        c, r = _render(i, kw)
        rec.update({f"{name}_{k}": v for k, v in r.items()})
    rec["length_cm"] = float(c.meta["length_cm"])
    rec["n_voiced"] = int(c.labels["voiced"].sum())
    np.savez(p, **rec)
    return i


def _o4(args):
    i, out = args
    p = out / "o4" / f"{i:04d}.npz"
    if not p.exists():
        _, r = _render(i, dict(interactive_oversample=4))
        np.savez(p, **{f"o4_{k}": v for k, v in r.items()})
    return i


def run(out: Path):
    (out / "clips").mkdir(parents=True, exist_ok=True)
    (out / "o4").mkdir(parents=True, exist_ok=True)
    w = int(os.environ.get("D192_WORKERS", "10"))
    with ProcessPoolExecutor(w) as ex:
        for k, _ in enumerate(ex.map(_one, [(i, out) for i in range(N_CLIPS)], chunksize=2), 1):
            if k % 20 == 0:
                print(f"clips {k}/{N_CLIPS}", flush=True)
    pick = [i for i in range(N_CLIPS) if int(np.load(out / "clips" / f"{i:04d}.npz")["n_voiced"]) > 0][:N_O4]
    (out / "o4_clips.json").write_text(json.dumps(pick), encoding="utf-8")
    with ProcessPoolExecutor(w) as ex:
        for k, _ in enumerate(ex.map(_o4, [(i, out) for i in pick], chunksize=1), 1):
            print(f"o4 {k}/{len(pick)}", flush=True)


def report(out: Path):
    z = [dict(np.load(out / "clips" / f"{i:04d}.npz", allow_pickle=True)) for i in range(N_CLIPS)]
    g = lambda key: np.array([float(r[key]) if np.ndim(r.get(key, np.nan)) == 0 else np.nan for r in z])  # noqa: E731
    osc = {a: g(f"{a}_osc") for a in ARMS}
    hi = {a: g(f"{a}_hi") for a in ARMS}
    tm = {a: g(f"{a}_time") for a in ARMS}
    fn = g("o2_flow_nyq")
    lines = ["D-192: the interactive tube's coupled loop at 32 kHz (seed 5192, "
             f"{N_CLIPS} clips, train_v2's synth config, p_tube 1, p_interactive 1)", "",
             "share of voiced frames oscillating per clip (median [max]; clips above 1 %): " + "; ".join(
                 f"{a} {np.nanmedian(osc[a]):.3f} [{np.nanmax(osc[a]):.3f}; {int(np.nansum(osc[a] > OSC_MAX))}]" for a in ARMS),
             "share above 7.5 kHz (dB, median [max]): " + "; ".join(f"{a} {np.nanmedian(hi[a]):+.1f} [{np.nanmax(hi[a]):+.1f}]" for a in ARMS),
             "render time per clip (s, median): " + "; ".join(f"{a} {np.nanmedian(tm[a]):.2f}" for a in ARMS), ""]
    r1 = bool(np.all(np.nan_to_num(osc["o2"], nan=0.0) <= OSC_MAX))
    worst = np.argsort(np.nan_to_num(osc["o2"], nan=-1))[::-1][:5]
    lines.append(f"1. stable {'PASS' if r1 else 'FAIL'}: O2 clips with more than 1 % of voiced frames oscillating: "
                 f"{int(np.nansum(osc['o2'] > OSC_MAX))} (worst {[(int(k), round(float(osc['o2'][k]), 3)) for k in worst]}); "
                 f"clips without voiced frames {int(np.sum(np.isnan(osc['o2'])))}")
    ok_fn = np.nan_to_num(fn, nan=-np.inf) <= FLOW_NYQ_DB
    r2 = bool(np.all(ok_fn))
    lines.append(f"2. clean at its own Nyquist {'PASS' if r2 else 'FAIL'}: O2 flow above 12 kHz median {np.nanmedian(fn):+.1f}, "
                 f"max {np.nanmax(fn):+.1f} dB (bar {FLOW_NYQ_DB:+.0f}); clips above {int((~ok_fn).sum())}; without flow {int(np.sum(np.isnan(fn)))}")
    pick = json.loads((out / "o4_clips.json").read_text(encoding="utf-8"))
    rows = []
    for i in pick:
        o4 = dict(np.load(out / "o4" / f"{i:04d}.npz", allow_pickle=True))
        d = z[i]["o2_bands"] - o4["o4_bands"]
        rows.append((i, float(np.nanmedian(np.abs(d))), float(np.nanmax(np.abs(d))), float(o4["o4_osc"]),
                     float(o4.get("o4_flow_nyq", np.nan)), float(o4["o4_time"])))
    rows = np.array(rows)
    good = (rows[:, 1] <= S_MED_DB) & (rows[:, 2] <= S_MAX_DB)
    r3 = int(good.sum()) >= S_MIN_CLIPS
    lines.append(f"3. converged {'PASS' if r3 else 'FAIL'}: O2 against O4 on {len(rows)} clips: within {S_MED_DB} / {S_MAX_DB} dB on "
                 f"{int(good.sum())} (bar {S_MIN_CLIPS}); median |Δ| median {np.median(rows[:, 1]):.3f}, max |Δ| median "
                 f"{np.median(rows[:, 2]):.3f}, largest {rows[:, 2].max():.2f} dB")
    lines.append(f"   O4 itself: oscillating frames max {rows[:, 3].max():.3f}; flow above 24 kHz max {np.nanmax(rows[:, 4]):+.1f} dB; "
                 f"render time median {np.median(rows[:, 5]):.1f} s")
    acc = r1 and r2 and r3
    lines += ["", f"Decision: O2 {'ACCEPTED' if acc else 'NOT ACCEPTED'}", ""]
    # reported, deciding nothing
    clean = np.nan_to_num(osc["asis"], nan=0.0) <= OSC_MAX
    d16 = np.array([r["asis_bands"] - r["o2_bands"] for r in z])
    lines.append(f"Reported: as is - O2 band levels on the {int(clean.sum())} clips that don't oscillate as is (the 16 kHz loop's "
                 f"discretisation): median |Δ| {np.nanmedian(np.abs(d16[clean])):.3f} dB, per band median "
                 + " ".join(f"{c:.0f}:{v:+.2f}" for c, v in zip(CENTRES, np.nanmedian(d16[clean], 0))))
    d7 = np.array([r["r7_bands"] - r["o2_bands"] for r in z])
    m7 = np.nanmedian(np.abs(d7), 1)
    x7 = np.nanmax(np.abs(d7), 1)
    lines.append(f"Reported: R7 - O2 on all clips: median |Δ| median {np.nanmedian(m7):.3f}, max |Δ| median {np.nanmedian(x7):.3f}, "
                 f"largest {np.nanmax(x7):.2f} dB; within 0.5 / 1.5 dB on {int(np.sum((m7 <= 0.5) & (x7 <= 1.5)))} of "
                 f"{int(np.sum(np.isfinite(m7)))}; R7 clips with > 1 % oscillating frames {int(np.nansum(osc['r7'] > OSC_MAX))}")
    fr = np.vstack([r["asis_frames"] for r in z if len(r["asis_frames"])])
    lines.append("As is, oscillating voiced frames by f0: " + "; ".join(
        f"{lo}-{hi_} Hz {np.mean(fr[(fr[:, 0] >= lo) & (fr[:, 0] < hi_), 1] > 0):.2f}"
        for lo, hi_ in ((0, 200), (200, 350), (350, 500), (500, 700), (700, 1000), (1000, 2000))
        if np.any((fr[:, 0] >= lo) & (fr[:, 0] < hi_))))
    ln = g("length_cm")
    edges = [*np.percentile(ln, [0, 33.3, 66.7]), np.inf]
    lines.append("As is, clips with > 1 % oscillating frames by tract length: " + "; ".join(
        f"{a:.1f}-{min(b, ln.max()):.1f} cm {np.mean(~clean[(ln >= a) & (ln < b)]):.2f} of {int(np.sum((ln >= a) & (ln < b)))}"
        for a, b in zip(edges[:-1], edges[1:])))
    text = "\n".join(lines)
    print(text)
    (out / "d192.txt").write_text(text + "\n", encoding="utf-8")
    (out / "d192.json").write_text(json.dumps({"accepted": acc, "rules": [r1, r2, r3]}), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, out = sys.argv[1], Path(sys.argv[2])
    {"run": run, "report": report}[cmd](out)
