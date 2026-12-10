r"""D-215: is B+I's upward reading on D-203's uncoupled tube clips a shortcut through the pulse family? See decisions.md D-215.

    python d215_pulse_shortcut.py render     (CPU: D-203's first 1000 U clips again, with the LF pulse -> cache/d215/clips/Ulf)
    python d215_pulse_shortcut.py features   (GPU: D-211's six trunks on them, as D-211 read U)
    python d215_pulse_shortcut.py report     (CPU: the rule and the report -> reports/analysis/d215)
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
CACHE = ROOT / "cache/d215"
CLIPS = CACHE / "clips" / "Ulf"
OUT = ROOT / "reports/analysis/d215"
N = 1000
N_BOOT = 1000
BOOT_SEED = 5215
RUNS = {"5b": ("d040_5b_s1_b20k", "d040_5b_s2_b20k"), "B": ("d211_b_s1_b20k", "d211_b_s2_b20k"),
        "B+I": ("d211_bi_s1_b20k", "d211_bi_s2_b20k")}
ALL = [r for rs in RUNS.values() for r in rs]
F0_BANDS = ((0, 180), (180, 350), (350, 10000))


def _cfg():
    import d196_factorial as fac
    return replace(fac.cfg_for("tube_u.lf.turb.story")[1], duration_s=(1.5, 1.5), p_nasal=0.0)  # D-203's fixes


def _one(j):
    out = CLIPS / f"{j:05d}.npz"
    if out.exists():
        return
    import d203_tract_probe as d203
    from voice_analyser_synth.synth import sampler
    k, t = divmod(j, d203.TARGETS_PER)
    with d203._steady(k, t) as held:
        c = sampler.generate(k, _cfg(), d203.SEED, labels=False)
    assert all(abs(d["q1"] - held["v"][2]["q1"]) < 1e-12 for d in c.meta["tube"]["targets"]), "target not steady"
    np.savez(out, audio=c.audio.astype(np.float32), voiced=c.labels["voiced"])


def cmd_render():
    CLIPS.mkdir(parents=True, exist_ok=True)
    todo = [j for j in range(N) if not (CLIPS / f"{j:05d}.npz").exists()]
    with ProcessPoolExecutor(int(os.environ.get("D215_WORKERS", 12))) as ex:
        for q, _ in enumerate(ex.map(_one, todo, chunksize=8)):
            if (q + 1) % 100 == 0:
                print(f"rendered {q + 1} / {len(todo)}", flush=True)
    print("render done", flush=True)


def cmd_features():
    import torch

    import d045_discriminator as d45
    import d203_tract_probe as d203
    import d211_score as d211
    from vocal_analysis.device import DeviceConfig, setup_device
    from vocal_analysis.synth.channel import ChannelConfig
    dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
    cfg3 = json.load(open(d45.TEACHER_V3_CFG))
    channel = ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})
    for run in ALL:
        out = CACHE / f"feat_{run}_Ulf.npz"
        if out.exists():
            continue
        m = d203.V31(d211._ckpt(run), dev)
        F, nf = np.full((N, 4), np.nan), np.zeros(N, int)
        for j in range(N):
            z = np.load(CLIPS / f"{j:05d}.npz")
            x = d203._channel(z["audio"], z["voiced"], j, channel).astype(np.float32)  # D-211's draw for clip j
            r = m.file(x)
            ok = (r["voiced_p"] > 0.5) & (r["sonorant_p"] > 0.5) & (r["f0"] > 0)
            nf[j] = ok.sum()
            if ok.any():
                F[j] = np.median(r["F"][ok], 0)
        np.savez(out, ids=np.arange(N), F=F, n=nf)
        print(f"features {run} Ulf: {int((nf == 0).sum())} clips without voiced sonorant frames", flush=True)
        del m
        torch.cuda.empty_cache()


def _excess(e, runs_bi, runs_b, idx):
    """Mean over F1-F4 of (median e of B+I_s - median e of B_s), per seed."""
    return [float(np.mean(np.nanmedian(e[bi][idx], 0) - np.nanmedian(e[b][idx], 0))) for bi, b in zip(runs_bi, runs_b)]


def cmd_report():
    import d211_score as d211
    _, lab, keep, feats = d211._d203_set(ALL)
    lf = {r: dict(np.load(CACHE / f"feat_{r}_Ulf.npz")) for r in ALL}
    keep = keep[keep < N]
    ok = np.ones(len(keep), bool)
    for r in ALL:
        ok &= (lf[r]["n"][keep] > 0) & np.all(np.isfinite(lf[r]["F"][keep]), 1)
    dropped = int((~ok).sum())
    keep = keep[ok]
    pole = lab["F"][keep, :4]
    f0 = np.asarray(lab["f0"])[keep] if "f0" in lab else None
    e = {"chi": {r: 1200 * np.log2(feats[(r, "U")]["F"][keep] / pole) for r in ALL},
         "lf": {r: 1200 * np.log2(lf[r]["F"][keep] / pole) for r in ALL}}
    g = keep // 2
    allidx = np.arange(len(keep))
    X = {p: _excess(e[p], RUNS["B+I"], RUNS["B"], allidx) for p in e}
    Xm = {p: float(np.mean(v)) for p, v in X.items()}
    rng = np.random.default_rng(BOOT_SEED)
    u = np.unique(g)
    pos = {k: np.flatnonzero(g == k) for k in u}
    bx = {"chi": [], "lf": [], "diff": []}
    for _ in range(N_BOOT):
        idx = np.concatenate([pos[k] for k in rng.choice(u, len(u))])
        a = float(np.mean(_excess(e["chi"], RUNS["B+I"], RUNS["B"], idx)))
        b = float(np.mean(_excess(e["lf"], RUNS["B+I"], RUNS["B"], idx)))
        bx["chi"].append(a); bx["lf"].append(b); bx["diff"].append(a - b)
    ci = {k: np.percentile(v, [2.5, 97.5]) for k, v in bx.items()}
    R = Xm["lf"] / Xm["chi"] if Xm["chi"] != 0 else float("nan")
    if not ci["chi"][0] > 0:
        verdict = "NOT REPRODUCED: X(chi)'s interval doesn't lie above 0; no reading"
    elif R <= 1 / 3 and ci["diff"][0] > 0:
        verdict = "THE PULSE CARRIES IT"
    elif R >= 2 / 3:
        verdict = "NOT THE PULSE"
    else:
        verdict = "PARTLY THE PULSE"

    L = ["D-215: D-203's uncoupled tube clips (U: CHIMERA's pulse) and the same clips with the LF pulse (U_lf), through "
         "D-211's six trunks; signed error against the closed poles, cents",
         f"clips: {len(keep)} of j < {N} in D-211's rule-(2) set ({dropped} dropped for missing U_lf readings), "
         f"{len(u)} speaker draws", ""]
    for p in ("chi", "lf"):
        L.append(f"pulse {p}: signed median F1-F4 | 90th percentile of |e| F1-F4 | share of clips with F4 e > +50 c")
        for r in ALL:
            s = " ".join(f"{x:+6.1f}" for x in np.nanmedian(e[p][r], 0))
            t = " ".join(f"{x:6.1f}" for x in np.nanpercentile(np.abs(e[p][r]), 90, 0))
            L.append(f"   {r:18s} {s} | {t} | {np.mean(e[p][r][:, 3] > 50):.3f}")
        L.append("")
    for p in ("chi", "lf"):
        L.append(f"excess X_s({p}) (B+I - B, mean over F1-F4 of signed medians): seed 1 {X[p][0]:+.2f}, seed 2 {X[p][1]:+.2f}; "
                 f"mean {Xm[p]:+.2f} [{ci[p][0]:+.2f}, {ci[p][1]:+.2f}]")
    L.append(f"X(chi) - X(lf) {Xm['chi'] - Xm['lf']:+.2f} [{ci['diff'][0]:+.2f}, {ci['diff'][1]:+.2f}]; R = X(lf) / X(chi) = {R:.2f}")
    L += ["", "B+I - B per formant, signed medians, seed 1 | seed 2:"]
    for p in ("chi", "lf"):
        d = [np.nanmedian(e[p][bi], 0) - np.nanmedian(e[p][b], 0) for bi, b in zip(RUNS["B+I"], RUNS["B"])]
        L.append(f"   {p:4s} " + " ".join(f"{x:+6.1f}" for x in d[0]) + " | " + " ".join(f"{x:+6.1f}" for x in d[1]))
    if f0 is not None:
        L += ["", "B+I - B by f0 band, mean over F1-F4 of signed medians, seed mean (chi | lf):"]
        for lo, hi in F0_BANDS:
            b = np.flatnonzero((f0 >= lo) & (f0 < hi))
            L.append(f"   f0 {lo}-{hi} ({len(b)} clips): {np.mean(_excess(e['chi'], RUNS['B+I'], RUNS['B'], b)):+.2f} | "
                     f"{np.mean(_excess(e['lf'], RUNS['B+I'], RUNS['B'], b)):+.2f}")
    L += ["", f"DECISION: {verdict}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "d215.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    json.dump({"n_clips": int(len(keep)), "dropped": dropped, "X": X, "X_mean": Xm,
               "ci": {k: [float(v[0]), float(v[1])] for k, v in ci.items()}, "R": R, "verdict": verdict},
              open(OUT / "d215.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    {"render": cmd_render, "features": cmd_features, "report": cmd_report}[sys.argv[1]]()
