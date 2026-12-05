r"""D-191: the interactive tube's coupled render oscillates at Nyquist; a roll-off of the loop's load impedance
(`interactive_z_rolloff_hz`, 7 or 6 kHz) against the as-is and uncoupled renders. See decisions.md D-191.

    python d191_tube_nyquist.py run OUT      (CPU: 160 clips x 4 renders, measures per clip -> OUT/clips/*.npz)
    python d191_tube_nyquist.py report OUT   (CPU: the decision -> OUT/d191.txt)

Recipes: train_v2's synth config, p_tube 1, p_interactive 1, seed 5191. Renders per clip: as is (None), R7 (7000 Hz),
R6 (6000 Hz), uncoupled (`interactive_coupled` False; the load isn't used, so no roll-off applies).
Measures: the energy share above 7.5 kHz (dB re the clip's total); third-octave band levels 100 Hz-5 kHz over voiced
frames; the glottal flow (captured from `interactive.render`); per-frame oscillation flags (energy above 7 kHz over
energy below 3 kHz > 0 dB) with f0.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
N_CLIPS = int(os.environ.get("D191_N", 160))
SEED = 5191
ARMS = {"asis": None, "r7": 7000.0, "r6": 6000.0}
CLEAN_DB = -20.0  # as-is share above 7.5 kHz below this: a clip that doesn't oscillate
TOL_N_DB = 3.0
S_MED_DB, S_MAX_DB, S_SHARE = 0.5, 1.5, 0.95
CENTRES = 1000.0 * 2.0 ** (np.arange(-10, 8) / 3.0)  # third octaves, 100 Hz to 5 kHz
CENTRES = CENTRES[(CENTRES >= 99) & (CENTRES <= 5100)]


def _cfg(rolloff, coupled=True):
    import d059_realness as d9
    return replace(d9.synth_config(), p_tube=1.0, p_interactive=1.0, interactive_z_rolloff_hz=rolloff,
                   interactive_coupled=coupled)


def _share_hi(x, lo=7500.0):
    s = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / 16000)
    return float(10 * np.log10(s[f >= lo].sum() / s.sum()))


def _bands(x, t, voiced):
    """Third-octave levels (dB) over voiced frames (512-point Hann frames at the label times)."""
    win = np.hanning(512)
    f = np.fft.rfftfreq(512, 1 / 16000)
    acc = np.zeros(len(f))
    for tt, v in zip(t, voiced):
        s = int(round(tt * 16000))
        if v and s + 512 <= len(x):
            acc += np.abs(np.fft.rfft(x[s:s + 512] * win)) ** 2
    if not acc.any():
        return np.full(len(CENTRES), np.nan)
    return np.array([10 * np.log10(acc[(f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))].sum() + 1e-30) for c in CENTRES])


def _frames(x, t, voiced, f0):
    from scipy.signal import butter, sosfilt
    h = sosfilt(butter(6, 7000, "high", fs=16000, output="sos"), x)
    lo = sosfilt(butter(6, 3000, "low", fs=16000, output="sos"), x)
    out = []
    for tt, v, ff in zip(t, voiced, f0):
        s = int(round(tt * 16000))
        if v and s + 160 <= len(x):
            out.append((ff, 10 * np.log10((np.mean(h[s:s + 160] ** 2) + 1e-30) / (np.mean(lo[s:s + 160] ** 2) + 1e-30))))
    return np.array(out).reshape(-1, 2)


def _one(args):
    i, out = args
    from voice_analyser_synth.synth import interactive, sampler
    p = out / "clips" / f"{i:04d}.npz"
    if p.exists():
        return i
    rec = {}
    orig = interactive.render
    flows = []

    def spy(*a, **kw):
        r = orig(*a, **kw)
        flows.append(np.asarray(r["flow"], np.float32))
        return r

    interactive.render = spy
    try:
        for name, ro in [*ARMS.items(), ("unc", None)]:
            flows.clear()
            c = sampler.generate(i, _cfg(ro, coupled=name != "unc"), SEED)
            x = c.audio.astype(float)
            L = c.labels
            rec[f"{name}_audio"] = c.audio.astype(np.float32)
            rec[f"{name}_hi"] = _share_hi(x)
            rec[f"{name}_bands"] = _bands(x, L["t"], L["voiced"])
            rec[f"{name}_frames"] = _frames(x, L["t"], L["voiced"], L["f0"])
            rec[f"{name}_flow"] = flows[0] if flows else np.zeros(0, np.float32)
        rec["length_cm"] = float(c.meta["length_cm"])
        rec["f0_median"] = float(np.median(L["f0"][L["voiced"]])) if L["voiced"].any() else np.nan
    finally:
        interactive.render = orig
    np.savez(p, **rec)
    return i


def run(out: Path):
    (out / "clips").mkdir(parents=True, exist_ok=True)
    jobs = [(i, out) for i in range(N_CLIPS)]
    with ProcessPoolExecutor(int(os.environ.get("D191_WORKERS", "10"))) as ex:
        for k, _ in enumerate(ex.map(_one, jobs, chunksize=2), 1):
            if k % 20 == 0:
                print(f"clips {k}/{N_CLIPS}", flush=True)


def report(out: Path):
    z = [dict(np.load(out / "clips" / f"{i:04d}.npz", allow_pickle=True)) for i in range(N_CLIPS)]
    hi = {a: np.array([float(r[f"{a}_hi"]) for r in z]) for a in [*ARMS, "unc"]}
    N = {a: hi[a] - hi["unc"] for a in ARMS}
    clean = hi["asis"] < CLEAN_DB
    n_clean = float(np.percentile(N["asis"][clean], 99))
    lines = ["D-191: the interactive tube's Nyquist oscillation and a roll-off of the loop's load (seed 5191, "
             f"{N_CLIPS} clips, train_v2's synth config, p_tube 1, p_interactive 1)", "",
             f"as is: {int((~clean).sum())} of {N_CLIPS} clips oscillate (share above 7.5 kHz >= {CLEAN_DB:.0f} dB); "
             f"{int((hi['asis'] > -3).sum())} have more than half their energy above 7.5 kHz",
             f"share above 7.5 kHz (dB, median [max]): " + "; ".join(f"{a} {np.median(hi[a]):+.1f} [{hi[a].max():+.1f}]" for a in [*ARMS, "unc"]),
             f"N_clean (99th percentile of as-is N over the {int(clean.sum())} clean clips): {n_clean:+.1f} dB; "
             f"bar {n_clean + TOL_N_DB:+.1f} dB", ""]
    verdict = {}
    for a in ("r7", "r6"):
        worst = np.argsort(N[a])[::-1][:5]
        stable = bool(np.all(N[a] <= n_clean + TOL_N_DB))
        d = np.array([r[f"{a}_bands"] - r["asis_bands"] for r in z])
        med = np.nanmedian(np.abs(d), 1)
        mx = np.nanmax(np.abs(d), 1)
        ok_clip = (med <= S_MED_DB) & (mx <= S_MAX_DB)
        has = clean & np.isfinite(med)  # clips with no voiced frames have no band levels: nothing to compare
        share = float(ok_clip[has].mean())
        kept = share >= S_SHARE
        fl = []
        for r, c in zip(z, clean):
            if c and len(r[f"{a}_flow"]) and len(r["asis_flow"]):
                u0, u1 = r["asis_flow"].astype(float), r[f"{a}_flow"].astype(float)
                fl.append(np.sqrt(np.mean((u1 - u0) ** 2)) / (np.sqrt(np.mean(u0 ** 2)) + 1e-20))
        verdict[a] = stable and kept
        lines += [f"{a.upper()}: 1. stable {'PASS' if stable else 'FAIL'}: N max {N[a].max():+.1f} dB, clips above the bar "
                  f"{int(np.sum(N[a] > n_clean + TOL_N_DB))} (worst {[(int(k), round(float(N[a][k]), 1)) for k in worst]})",
                  f"    2. speech band {'PASS' if kept else 'FAIL'}: clean clips with median |S| <= {S_MED_DB} and max |S| <= "
                  f"{S_MAX_DB} dB: {share:.3f} of {int(has.sum())} (bar {S_SHARE}; {int((clean & ~np.isfinite(med)).sum())} clean clips without voiced frames left out); median over clean clips of median |S| {np.nanmedian(med[clean]):.3f}, "
                  f"of max |S| {np.nanmedian(mx[clean]):.3f}, largest max |S| {np.nanmax(mx[clean]):.2f} dB",
                  f"    reported: glottal flow change on clean clips, RMS(diff)/RMS: median {np.median(fl):.4f}, max {np.max(fl):.4f}; "
                  f"on oscillating clips, share above 7.5 kHz {np.median(hi[a][~clean]):+.1f} dB (as is {np.median(hi['asis'][~clean]):+.1f})", ""]
    choice = "R7" if verdict["r7"] else "R6" if verdict["r6"] else "NEITHER"
    lines.append(f"Decision: {choice}" + (" (next: the loop at 32 kHz, its own entry)" if choice == "NEITHER" else " adopted"))
    fr = np.vstack([r["asis_frames"] for r in z if len(r["asis_frames"])])
    lines += ["", "As is, voiced frames oscillating (energy above 7 kHz over below 3 kHz > 0 dB) by f0:"]
    for lo, hi_ in ((0, 200), (200, 350), (350, 500), (500, 700), (700, 1000), (1000, 2000)):
        k = (fr[:, 0] >= lo) & (fr[:, 0] < hi_)
        if k.sum():
            lines.append(f"  f0 {lo}-{hi_} Hz: {k.sum():5d} frames, {np.mean(fr[k, 1] > 0):.2f} oscillating")
    ln = np.array([float(r["length_cm"]) for r in z])
    lines.append("As is, oscillating clips by tract length: " + "; ".join(
        f"{a:.1f}-{min(b, ln.max()):.1f} cm {np.mean(~clean[(ln >= a) & (ln < b)]):.2f} of {int(np.sum((ln >= a) & (ln < b)))}"
        for a, b in zip(np.percentile(ln, [0, 33.3, 66.7]), [*np.percentile(ln, [33.3, 66.7]), np.inf])))
    ref = {}
    for eng in ("kl", "cascade"):
        v = [_share_hi(np.load(p)["audio"].astype(float)) for p in sorted(Path(f"cache/d059/clips/{eng}").glob("*.npz"))]
        ref[eng] = (np.median(v), np.max(v))
    lines.append("Share above 7.5 kHz, other engines (D-059's clips, median [max]): " + "; ".join(f"{k} {m:+.1f} [{x:+.1f}]" for k, (m, x) in ref.items()))
    text = "\n".join(lines)
    print(text)
    (out / "d191.txt").write_text(text + "\n", encoding="utf-8")
    (out / "d191.json").write_text(json.dumps({"choice": choice, "n_clean": n_clean, "oscillating_as_is": int((~clean).sum())}), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, out = sys.argv[1], Path(sys.argv[2])
    {"run": run, "report": report}[cmd](out)
