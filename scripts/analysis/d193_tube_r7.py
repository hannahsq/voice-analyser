r"""D-193: D-191's 7 kHz roll-off (R7) as the interactive tube's fix, with matched Nyquist windows as the residual
oscillation measure. See decisions.md D-193.

    python d193_tube_r7.py run OUT      (CPU: 160 clips x 3 renders: as is, R7, uncoupled)
    python d193_tube_r7.py report OUT   (CPU: the decision -> OUT/d193.txt)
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
from d191_tube_nyquist import _bands  # noqa: E402  (D-191's band levels, unchanged)

N_CLIPS = int(os.environ.get("D193_N", 160))
SEED = 5193
ARMS = {"asis": dict(), "r7": dict(interactive_z_rolloff_hz=7000.0), "unc": dict(interactive_coupled=False)}
WIN, FLIP, QUIET = 160, 0.8, 0.05  # 10 ms windows; sign changes on > 80 % of samples; skip below 5 % of the render's RMS
RESID_MAX, MAX_CLIPS = 0.01, 4  # rule 1: residual above 1 % on at most 4 clips
S_MED_DB, S_MAX_DB, S_SHARE = 0.5, 1.5, 0.95  # rule 2 (D-191's)


def _windows(x):
    """(Nyquist-dominated, loud) per 10 ms window."""
    x = np.asarray(x, float)
    rms = np.sqrt(np.mean(x ** 2)) + 1e-20
    n = (len(x) - 1) // WIN
    seg = x[: n * WIN].reshape(n, WIN)
    flips = np.mean(np.abs(np.diff(np.sign(seg), axis=1)) > 0, axis=1) > FLIP
    loud = np.sqrt(np.mean(seg ** 2, axis=1)) >= QUIET * rms
    return flips, loud


def residual(coupled, uncoupled) -> float:
    """Share of windows loud in either render that are Nyquist-dominated in the coupled render and not in the
    uncoupled one (D-193's matched Nyquist windows)."""
    fc, lc = _windows(coupled)
    fu, lu = _windows(uncoupled)
    n = min(len(fc), len(fu))
    m = lc[:n] | lu[:n]
    return float(np.mean((fc[:n] & ~fu[:n])[m])) if m.any() else 0.0


def _cfg(**kw):
    import d059_realness as d9
    return replace(d9.synth_config(), p_tube=1.0, p_interactive=1.0, **kw)


def _one(args):
    i, out = args
    from voice_analyser_synth.synth import sampler
    p = out / "clips" / f"{i:04d}.npz"
    if p.exists():
        return i
    rec = {}
    for name, kw in ARMS.items():
        c = sampler.generate(i, _cfg(**kw), SEED)
        rec[f"{name}_audio"] = c.audio.astype(np.float32)
        rec[f"{name}_bands"] = _bands(c.audio.astype(float), c.labels["t"], c.labels["voiced"])
    rec["length_cm"] = float(c.meta["length_cm"])
    v = c.labels["voiced"]
    rec["f0_median"] = float(np.median(c.labels["f0"][v])) if v.any() else np.nan
    np.savez(p, **rec)
    return i


def run(out: Path):
    (out / "clips").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get("D193_WORKERS", "10"))) as ex:
        for k, _ in enumerate(ex.map(_one, [(i, out) for i in range(N_CLIPS)], chunksize=2), 1):
            if k % 20 == 0:
                print(f"clips {k}/{N_CLIPS}", flush=True)


def report(out: Path):
    z = [dict(np.load(out / "clips" / f"{i:04d}.npz", allow_pickle=True)) for i in range(N_CLIPS)]
    res = {a: np.array([residual(r[f"{a}_audio"], r["unc_audio"]) for r in z]) for a in ("asis", "r7")}
    ln = np.array([float(r["length_cm"]) for r in z])
    f0 = np.array([float(r["f0_median"]) for r in z])
    lines = [f"D-193: R7 (interactive_z_rolloff_hz 7000) on the interactive tube (seed {SEED}, {N_CLIPS} clips, train_v2's "
             "synth config, p_tube 1, p_interactive 1); residual = matched Nyquist windows", ""]
    for a, v in res.items():
        lines.append(f"{a}: residual median {np.median(v):.4f}, 99th {np.percentile(v, 99):.4f}, max {v.max():.4f}; "
                     f"clips above 0 {int(np.sum(v > 0))}, above {RESID_MAX:.0%} {int(np.sum(v > RESID_MAX))}")
    bad = np.flatnonzero(res["r7"] > RESID_MAX)
    r1 = len(bad) <= MAX_CLIPS
    lines += ["", f"1. stable nearly everywhere {'PASS' if r1 else 'FAIL'}: R7 clips with residual above {RESID_MAX:.0%}: "
              f"{len(bad)} (allowed {MAX_CLIPS})"]
    for k in bad:
        lines.append(f"   clip {k}: residual {res['r7'][k]:.3f} (as is {res['asis'][k]:.3f}), tract {ln[k]:.1f} cm, f0 median {f0[k]:.0f} Hz")
    nz = np.flatnonzero((res["r7"] > 0) & (res["r7"] <= RESID_MAX))
    if len(nz):
        lines.append("   below the bar but above 0: " + ", ".join(f"{k} ({res['r7'][k]:.3f})" for k in nz))
    clean = res["asis"] <= RESID_MAX
    d = np.array([r["r7_bands"] - r["asis_bands"] for r in z])
    med, mx = np.nanmedian(np.abs(d), 1), np.nanmax(np.abs(d), 1)
    has = clean & np.isfinite(med)
    ok = (med <= S_MED_DB) & (mx <= S_MAX_DB)
    share = float(ok[has].mean())
    r2 = share >= S_SHARE
    lines.append(f"2. speech band kept {'PASS' if r2 else 'FAIL'}: clips that don't oscillate as is (residual <= {RESID_MAX:.0%}): "
                 f"{int(clean.sum())}, with voiced frames {int(has.sum())}; within {S_MED_DB} / {S_MAX_DB} dB: {share:.3f} (bar {S_SHARE}); "
                 f"median of median |Δ| {np.nanmedian(med[has]):.3f}, largest |Δ| {np.nanmax(mx[has]):.2f} dB")
    acc = r1 and r2
    lines += ["", f"Decision: R7 {'ACCEPTED' if acc else 'NOT ACCEPTED'}"]
    edges = [*np.percentile(ln, [0, 33.3, 66.7]), np.inf]
    lines += ["", "As is, clips with residual above 1 % by tract length: " + "; ".join(
        f"{a:.1f}-{min(b, ln.max()):.1f} cm {np.mean(res['asis'][(ln >= a) & (ln < b)] > RESID_MAX):.2f} of {int(np.sum((ln >= a) & (ln < b)))}"
        for a, b in zip(edges[:-1], edges[1:]))]
    text = "\n".join(lines)
    print(text)
    (out / "d193.txt").write_text(text + "\n", encoding="utf-8")
    (out / "d193.json").write_text(json.dumps({"accepted": acc, "rules": [r1, r2], "r7_residual_clips": bad.tolist(),
                                               "residual_r7": res["r7"].tolist(), "residual_asis": res["asis"].tolist()}), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, out = sys.argv[1], Path(sys.argv[2])
    {"run": run, "report": report}[cmd](out)
