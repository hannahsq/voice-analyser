r"""D-201: can D_h and D_p hear the glottal noise at all? See decisions.md D-201.

    python d201_noise_sensitivity.py render OUT     (CPU: the tube with CHIMERA's pulse, turbulence level steps and classic)
    python d201_noise_sensitivity.py features OUT   (GPU in short bursts, then CPU: D_h's rows (d059) and D_p's (d196))
    python d201_noise_sensitivity.py score OUT      (GPU in short bursts, then CPU: D_h and D_p as D-196 stage 1, the rule)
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
N_CLIPS = int(os.environ.get("D201_N", 60))
SEED = int(os.environ.get("D201_SEED", 5201))  # registered: 5201 (smoke tests set another through the environment)
GAIN0 = 1.037e-5  # D-194's calibrated gain (replaced by cache/d194/calib.json's exact value when present)
STEPS = {"off": None, "m20": -20.0, "m10": -10.0, "m5": -5.0, "0": 0.0, "p5": 5.0, "p10": 10.0}
ARMS = tuple(STEPS) + ("classic",)


def _gain0() -> float:
    p = Path("cache/d194/calib.json")
    return float(json.loads(p.read_text(encoding="utf-8"))["gain"]) if p.exists() else GAIN0


def _cfg(arm: str):
    import d059_realness as d9
    base = replace(d9.synth_config(), p_tube=1.0, p_interactive=1.0, p_chimera_pulse=1.0)
    if arm == "classic":
        return replace(base, interactive_chimera_noise_gain=None)
    g = 1e-15 if STEPS[arm] is None else _gain0() * 10 ** (STEPS[arm] / 20)
    return replace(base, interactive_chimera_noise_gain=g)


def _one(args):
    from voice_analyser_synth.synth import interactive, sampler
    arm, i, out = args
    p = out / "clips" / arm / f"{i:04d}.npz"
    if p.exists():
        return
    cfg = _cfg(arm)
    c = sampler.generate(i, cfg, SEED)
    extra = {}
    if arm == "0":  # D-201: residual oscillation once per recipe, on the 0 dB arm
        u = sampler.generate(i, replace(cfg, interactive_coupled=False), SEED)
        extra["residual"] = interactive.residual_oscillation(c.audio, u.audio)
    np.savez(p, audio=c.audio, voiced=c.labels["voiced"], **extra)


def render(out: Path):
    for a in ARMS:
        (out / "clips" / a).mkdir(parents=True, exist_ok=True)
    jobs = [(a, i, out) for i in range(N_CLIPS) for a in ARMS]
    with ProcessPoolExecutor(int(os.environ.get("D201_WORKERS", "10"))) as ex:
        for k, _ in enumerate(ex.map(_one, jobs, chunksize=1), 1):
            if k % 80 == 0:
                print(f"rendered {k}/{len(jobs)}", flush=True)


def features(out: Path):
    import d059_realness as d9
    import d196_parakeet_realness as d196
    d9.N_CLIPS, d9.SETS = N_CLIPS, ARMS
    d9.features(out)  # D_h rows (teacher v3's h and D-045's measures), clean and channel, channel draw [5059, i]
    d196.SETS = {("D-201", a): (str(out), a) for a in ARMS}
    d196.sets(out)  # D_p rows, the same channel draw


def dropped(out: Path) -> set:
    return {i for i in range(N_CLIPS) if float(np.load(out / "clips" / "0" / f"{i:04d}.npz")["residual"]) > 0.01}


def _score(fd, kind: str, arm: str, cond: str, out: Path):
    """fd.score, with D_h's clip index parsed past the arm's name (d059 names rows f"{arm}{i}", and arms such as "p10"
    end in digits)."""
    import d196_parakeet_realness as d196
    d = d196._set(out, kind, "D-201", arm, cond)
    v, w, c = fd.score(d)
    if kind == "h":
        c = np.array([int(str(s_)[len(arm):]) for s_ in d["speaker"]])
    return v, w, c


def score(out: Path):
    import torch
    import d196_parakeet_realness as d196
    d196.SETS = {("D-201", a): (str(out), a) for a in ARMS}
    dev = torch.device(os.environ.get("VA_DEVICE", "cuda"))
    neg = {"p": d196._ld(Path("cache/d196/train_v2.npz")), "h": d196._ld(d196.D045_CACHE / "synth.npz")}
    drop = dropped(out)
    pairs = [(a, "off") for a in ARMS if a != "off"] + [("classic", "0")]
    res, lines = {}, [f"D-201: the tube with CHIMERA's pulse, seed {SEED}, {N_CLIPS} recipes ({len(drop)} dropped for residual "
                      f"oscillation: {sorted(drop)}); turbulence at off / -20 / -10 / -5 / 0 / +5 / +10 dB re D-194's gain, and the "
                      "classic aspiration. f0-weighted median log-odds real; paired differences [95 % bootstrap over recipes].", ""]
    kinds = os.environ.get("D201_KINDS", "h,p").split(",")  # smoke tests: one kind
    for kind in kinds:
        for corpus in d196.CORPORA:
            real_all = d196._real(Path("cache/d196"), kind, corpus)
            for sx in "fm":
                real = {k: v[real_all["sex"] == sx] for k, v in real_all.items()}
                fd = d196.Fitted(kind, neg[kind], real, dev=dev)
                key = f"{kind}|{corpus}|{sx}"
                for cond in ("channel", "clean"):
                    sc = {a: _score(fd, kind, a, cond, out) for a in ARMS}
                    meds = {a: d196.wmed(v[0], v[1]) for a, v in sc.items()}
                    lines.append(f"D_{kind} {corpus} {sx} {cond} (real {fd.real_med:+.2f}, train_v2 {fd.syn_med:+.2f}): "
                                 + "  ".join(f"{a} {m:+.2f}" for a, m in meds.items()))
                    for b, a in pairs:
                        rng = np.random.default_rng([SEED, ord(b[0]), ord(a[0]), cond == "channel"])
                        r_ = d196.paired(sc[b], sc[a], drop, rng)
                        res[f"{key}|{cond}|{b}-{a}"] = r_
                        lines.append(f"     {b:7s} - {a:3s} {r_[0]:+6.2f} [{r_[1]:+.2f}, {r_[2]:+.2f}]")
                    res[f"{key}|{cond}|medians"] = meds
                del fd
                torch.cuda.empty_cache()
            lines.append("")
    # the rule: speechocean762 adults, channel; +10 - off or 0 - off at least 1 in size, interval excluding 0, both sexes
    lines.append("Decision (speechocean762 adults, channel): a discriminator hears the noise if, for both sexes, +10 dB - off or "
                 "0 dB - off is at least 1 log-odds in size with its 95 % interval excluding 0")
    verdict = {}
    for kind in kinds:
        per_sex = []
        for sx in "fm":
            ok = False
            for b in ("p10", "0"):
                e, lo, hi = res[f"{kind}|so_adult|{sx}|channel|{b}-off"][:3]
                ok |= abs(e) >= 1.0 and (lo > 0 or hi < 0)
            per_sex.append(ok)
        verdict[kind] = all(per_sex)
        lines.append(f"   D_{kind}: {'HEARS the noise' if verdict[kind] else 'NOISE-BLIND at this resolution'} "
                     f"(women {'yes' if per_sex[0] else 'no'}, men {'yes' if per_sex[1] else 'no'})")
    # measures: HNR and CPP per arm against the real corpora (D-045's measures, voiced frames)
    lines += ["", "Measures (median over voiced frames, channel): HNR dB, CPP dB"]
    zer, so = d196._ld(d196.D045_CACHE / "zeroth.npz"), d196._ld(d196.D045_CACHE / "so.npz")
    so = {k: v[so["group"] == "adult"] for k, v in so.items()}
    for name, d in (("real speechocean762 adults", so), ("real Zeroth", zer)):
        for sx in "fm":
            m = d["sex"] == sx
            lines.append(f"   {name} {sx}: HNR {np.nanmedian(d['meas'][m, 3]):+.1f}, CPP {np.nanmedian(d['meas'][m, 2]):.1f}")
    for a in ARMS:
        d = d196._ld(out / f"{a}_channel.npz")
        lines.append(f"   {a:8s}: HNR {np.nanmedian(d['meas'][:, 3]):+.1f}, CPP {np.nanmedian(d['meas'][:, 2]):.1f}")
    text = "\n".join(lines)
    print(text)
    (out / "d201.txt").write_text(text + "\n", encoding="utf-8")
    (out / "d201.json").write_text(json.dumps({"results": res, "verdict": verdict, "dropped": sorted(drop)}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, o = sys.argv[1], Path(sys.argv[2])
    o.mkdir(parents=True, exist_ok=True)
    {"render": render, "features": features, "score": score}[cmd](o)
