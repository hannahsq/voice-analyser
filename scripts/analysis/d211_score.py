"""D-211 scoring and decision: teacher v3.2's arms B (`d211_b_s{1,2}_b20k`) and B+I (`d211_bi_s{1,2}_b20k`), against 5b
(`d040_5b_s{1,2}_b20k`, teacher v3.1's recipe), seeds paired.

    python scripts/analysis/d211_score.py features RUN[,RUN...]   GPU: D-203's cached clips (C, U, K) through each trunk
                                                                  -> cache/d211/feat_<run>_<arm>.npz
    python scripts/analysis/d211_score.py val RUN[,RUN...]        each set's held-out clips (B's and B+I's first 512),
                                                                  clean -> cache/d211/val_<run>.npz
    python scripts/analysis/d211_score.py report SW               -> reports/analysis/d211/d211.{txt,json}

Rules (registered):
(1) non-regression, each arm against 5b: D-051's guard-rails as in D-065 (decide_d065.py), with the women's F1 |error|
    against whole-cycle LPC (the windowed cache's `cycle`) in place of the closed phase. Seed means decide; each seed is
    reported; disagreement -> NOT ROBUST TO THE SEED.
(2) the interaction is learned, B+I against B: on D-203's clips, the median F1 |error| (cents) against the coupled arm's
    acoustic formants falls by at least 15 on seed means, each seed's paired bootstrap interval (speaker draws, 1000)
    below 0; and the uncoupled arm's F1 |error| against the closed poles rises by no more than +5 cents on seed means.
(3) D-203's question, decided separately: share* >= 0.05 in R^2 with its 95 % interval above 0, on at least two of q1,
    q2 and the pharynx length, for both B+I seeds; B's share* is the floor.
v3.2: B+I if (1) and (2) hold for it; otherwise B (if it passes (1)) or v3.1 is Hannah's call; otherwise v3.1 stays.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
CACHE = ROOT / "cache/d211"
D203 = ROOT / "cache/d203"
REP = ROOT / "reports/analysis/d211"
FIVEB = {1: "d040_5b_s1_b20k", 2: "d040_5b_s2_b20k"}
RUNS = {"B": {s: f"d211_b_s{s}_b20k" for s in (1, 2)}, "B+I": {s: f"d211_bi_s{s}_b20k" for s in (1, 2)}}
V31 = {1: "s1", 2: "s2"}  # D-203's own feature files for 5b
SETS = {"B": ROOT / "data/synth/train_v3b/flat", "B+I": ROOT / "data/synth/train_v3bi/flat"}
N_VAL, N_BOOT = 512, 1000
BAR_C, BAR_U, BAR_SHARE = -15.0, 5.0, 0.05
SE = {"F1": 0.71, "F2": 0.92, "F3": 1.58, "F4": 2.55}
F0_BANDS = ((0, 180), (180, 350), (350, 10000))


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _ckpt(run):
    return ROOT / "runs" / run / "ckpt_last.pt"


# ----------------------------------------------------------------------------- features (GPU)

def cmd_features(runs):
    import torch

    import d045_discriminator as d45
    d203 = _mod("d203_tract_probe")
    from vocal_analysis.device import DeviceConfig, setup_device
    from vocal_analysis.synth.channel import ChannelConfig
    CACHE.mkdir(parents=True, exist_ok=True)
    dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
    cfg3 = json.load(open(d45.TEACHER_V3_CFG))
    channel = ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})
    for run in runs:
        todo = [a for a in d203.ARMS if not (CACHE / f"feat_{run}_{a}.npz").exists()]
        if not todo:
            continue
        m = d203.V31(_ckpt(run), dev)
        for a in todo:
            ids = d203._clip_ids(a)
            H, F, B, nf = (np.full((len(ids), 128), np.nan), np.full((len(ids), 4), np.nan), np.full((len(ids), 4), np.nan),
                           np.zeros(len(ids), int))
            for q, j in enumerate(ids):
                z = np.load(D203 / "clips" / a / f"{j:05d}.npz")
                x = d203._channel(z["audio"], z["voiced"], j, channel).astype(np.float32)
                r = m.file(x)
                ok = (r["voiced_p"] > 0.5) & (r["sonorant_p"] > 0.5) & (r["f0"] > 0)
                nf[q] = ok.sum()
                if ok.any():
                    H[q] = r["h"][ok].mean(0)
                    F[q], B[q] = np.median(r["F"][ok], 0), np.median(r["B"][ok], 0)
            np.savez(CACHE / f"feat_{run}_{a}.npz", ids=np.array(ids), h=H, F=F, B=B, n=nf)
            print(f"features {run} {a}: {len(ids)} clips, {int((nf == 0).sum())} without voiced sonorant frames", flush=True)
        del m
        torch.cuda.empty_cache()


def cmd_val(runs):
    """Each set's first N_VAL validation clips, clean: per voiced sonorant frame the closed and acoustic labels, f0,
    whether the clip is interactive with feedback (its acoustic labels differ from the closed ones), and the model's
    F1-F4."""
    from vocal_analysis.device import DeviceConfig, setup_device
    from vocal_analysis.models.infer import analyse, load_teacher
    from vocal_analysis.train.data import split_ids
    CACHE.mkdir(parents=True, exist_ok=True)
    dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
    for run in runs:
        out = CACHE / f"val_{run}.npz"
        if out.exists():
            continue
        md = load_teacher(str(_ckpt(run)), dev)[0]
        acc = {}
        for name, flat in SETS.items():
            a = np.load(flat / "audio.npy", mmap_mode="r")
            ao, fo = np.load(flat / "audio_offsets.npy"), np.load(flat / "frame_offsets.npy")
            lab = {k: np.load(flat / f"label_{k}.npy", mmap_mode="r")
                   for k in ("formants", "formants_acoustic", "f0", "voiced", "sonorant")}
            rows = []
            for i in split_ids(len(ao) - 1)[1][:N_VAL]:
                y = np.asarray(a[ao[i]:ao[i + 1]], np.float32) / 32767.0
                r = analyse(md, y, dev)
                L = {k: np.asarray(v[fo[i]:fo[i + 1]]) for k, v in lab.items()}
                n = min(len(r["formants"]), len(L["f0"]))
                s = (L["sonorant"][:n] > 0.5) & (L["voiced"][:n] > 0.5)
                fc, fa = L["formants"][:n, :4], L["formants_acoustic"][:n, :4]
                inter = bool(np.any(np.isfinite(fa) & np.isfinite(fc) & (fa != fc)))
                rows.append(np.c_[fc[s], fa[s], L["f0"][:n][s], np.full(s.sum(), float(inter)), r["formants"][:n, :4][s]])
            acc[name.replace("+", "p")] = np.concatenate(rows)
        np.savez_compressed(out, **acc)
        print(f"val {run}: done", flush=True)


# ----------------------------------------------------------------------------- report

def _cents(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(1200 * np.log2(a / b))


def _feat(run, arm):
    if run in FIVEB.values():
        s = 1 if run.endswith("s1_b20k") else 2
        return dict(np.load(D203 / f"feat_{V31[s]}_{arm}.npz"))
    return dict(np.load(CACHE / f"feat_{run}_{arm}.npz"))


def _d203_set(runs):
    """D-203's clips with every trunk's readings: residual <= 0.01, closed F1-F4 finite, acoustic F1 finite, and voiced
    sonorant frames in C and U for every run."""
    d203 = _mod("d203_tract_probe")
    lab = d203.load_labels(D203)
    ok = (lab["residual"] <= d203.RESIDUAL_MAX) & np.all(np.isfinite(lab["F"][:, :4]), 1) & np.isfinite(lab["Fa"][:, 0])
    feats = {(r, a): _feat(r, a) for r in runs for a in ("C", "U")}
    for f in feats.values():
        assert np.array_equal(f["ids"], np.arange(len(ok))), "clip order"
        ok &= (f["n"] > 0) & np.all(np.isfinite(f["F"]), 1) & np.isfinite(f["h"][:, 0])
    return d203, lab, np.flatnonzero(ok), feats


def _boot_groups(g, rng):
    u = np.unique(g)
    idx = {k: np.flatnonzero(g == k) for k in u}
    for _ in range(N_BOOT):
        yield np.concatenate([idx[k] for k in rng.choice(u, len(u))])


def rule2(lab, keep, feats, rng, lines, res):
    g = keep // 2
    err = {}
    for (r, a), f in feats.items():
        ref = lab["Fa"][keep, :4] if a == "C" else lab["F"][keep, :4]
        err[(r, a)] = _cents(f["F"][keep], ref)  # (clips, 4)
    boots = list(_boot_groups(g, rng))
    lines += ["", f"Rule (2): D-203's clips ({len(keep)} with readings from every trunk), median |error| in cents against "
              "C's acoustic formants and U's closed poles, F1-F4"]
    for r in sorted({r for r, _ in feats}):
        lines.append(f"   {r:18s} C " + " ".join(f"{np.nanmedian(err[(r, 'C')][:, k]):5.1f}" for k in range(4))
                     + "   U " + " ".join(f"{np.nanmedian(err[(r, 'U')][:, k]):5.1f}" for k in range(4)))
    dC, dU, ok_seed = [], [], []
    for s in (1, 2):
        a, b = RUNS["B+I"][s], RUNS["B"][s]
        ec, eb = err[(a, "C")][:, 0], err[(b, "C")][:, 0]
        d = float(np.median(ec) - np.median(eb))
        bs = [np.median(ec[ix]) - np.median(eb[ix]) for ix in boots]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        du = float(np.median(err[(a, "U")][:, 0]) - np.median(err[(b, "U")][:, 0]))
        dC.append(d)
        dU.append(du)
        ok_seed.append(hi < 0)
        res[f"rule2|s{s}"] = {"C_F1": [d, float(lo), float(hi)], "U_F1": du}
        lines.append(f"   seed {s}: B+I - B, C F1 {d:+.1f} [{lo:+.1f}, {hi:+.1f}] c; U F1 {du:+.1f} c")
    mc, mu = float(np.mean(dC)), float(np.mean(dU))
    passed = mc <= BAR_C and all(ok_seed) and mu <= BAR_U
    res["rule2"] = {"C_F1_mean": mc, "U_F1_mean": mu, "seed_intervals_below_0": ok_seed, "pass": passed}
    lines.append(f"   seed means: C F1 {mc:+.1f} c (bar {BAR_C:+.0f}), U F1 {mu:+.1f} c (bar {BAR_U:+.0f}); "
                 f"each seed's interval below 0: {ok_seed} -> " + ("LEARNED" if passed else "NOT LEARNED"))
    # reported: by f0 band, B+I and B against 5b
    f0 = lab["f0"][keep]
    lines.append("   reported, C F1 |error| by f0 band (5b / B / B+I, seed 1 | seed 2):")
    for lo_, hi_ in F0_BANDS:
        m = (f0 >= lo_) & (f0 < hi_)
        row = [" / ".join(f"{np.median(err[(r, 'C')][m, 0]):.0f}" for r in (FIVEB[s], RUNS['B'][s], RUNS['B+I'][s])) for s in (1, 2)]
        lines.append(f"     f0 {lo_}-{hi_} ({int(m.sum())} clips): " + " | ".join(row))
    return passed


def rule3(d203, lab, keep, feats, lines, res):
    g = keep // d203.TARGETS_PER
    Fa, Ba = lab["Fa"][keep, :4], lab["Ba"][keep, :4]
    fin = np.all(np.isfinite(Fa) & np.isfinite(Ba), 1)
    sub, gs = keep[fin], g[fin]
    Xs = {"C": d203.design(Fa[fin], Ba[fin]), "U": d203.design(lab["F"][sub, :4], lab["B"][sub, :4])}
    bsub = list(d203._speaker_boot(gs, np.random.default_rng([5211, 3])))
    targets = d203.DECIDE
    lines += ["", f"Rule (3): share* = (2a - 2b*) on C - (2a - 2b*) on U ({int(fin.sum())} clips; 2b* the true acoustic "
              f"formants; [95 % bootstrap over speaker draws]); targets {', '.join(targets)}"]
    pstar = {t: {a: d203.oof(Xs[a], lab[t][sub].astype(float), gs) for a in ("C", "U")} for t in targets}
    verdict = {}
    for r in sorted({r for r, _ in feats}):
        row, n_pass = [], 0
        for t in targets:
            y = lab[t][sub].astype(float)
            pa = {a: d203.oof(feats[(r, a)]["h"][sub], y, gs) for a in ("C", "U")}

            def stat(ix):
                yy = y[ix]
                return ((d203._r2(yy, pa["C"][ix]) - d203._r2(yy, pstar[t]["C"][ix]))
                        - (d203._r2(yy, pa["U"][ix]) - d203._r2(yy, pstar[t]["U"][ix])))
            e = stat(np.arange(len(y)))
            lo, hi = np.percentile([stat(ix) for ix in bsub], [2.5, 97.5])
            res[f"rule3|{r}|{t}"] = [float(e), float(lo), float(hi), float(d203._r2(y, pa["C"])), float(d203._r2(y, pa["U"]))]
            n_pass += e >= BAR_SHARE and lo > 0
            row.append(f"{t} {e:+.3f} [{lo:+.3f}, {hi:+.3f}] (2a C {d203._r2(y, pa['C']):.3f} U {d203._r2(y, pa['U']):.3f})")
        verdict[r] = n_pass >= 2
        lines.append(f"   {r:18s} " + "  ".join(row))
    holds = all(verdict[RUNS["B+I"][s]] for s in (1, 2))
    res["rule3"] = {"per_run": verdict, "holds": holds}
    lines.append("   -> " + ("INTERACTION-BORNE TRACT INFORMATION (both B+I seeds)" if holds
                             else "no interaction-borne tract information by the rule"))
    return holds


def rule1(sw, arm, lines, res):
    """D-065's guard-rails, the women's F1 against whole-cycle LPC (`cycle`)."""
    dd = _mod("decide_d065")
    from vocal_analysis.eval.tiers import TIER_FILE  # tiers.json moved to the bench (D-164)
    tiers = json.load(open(TIER_FILE))["speakers"]
    d = dict(np.load(Path(sw) / "ptdb_egg_sub.npz", allow_pickle=True))
    dev = np.array([tiers.get(f"ptdb_tug:{s}") == "dev" for s in d["speaker"]])
    vj = json.load(open(REP / f"vtl_joint_{arm.replace('+', 'p')}.json"))

    def women(ref, *runs):
        return dev & (d["sex"] == "f") & np.isfinite(d[ref][:, 0]) & np.all([np.isfinite(d[r][:, 0]) for r in runs], 0)

    def err_women(run, base, ref):
        m = women(ref, run, base)
        return float(np.median(np.abs(d[run][m, 0] - d[ref][m, 0])) - np.median(np.abs(d[base][m, 0] - d[ref][m, 0])))

    def signed(run, ref):
        m = women(ref, run)
        return float(np.median(d[run][m, 0] - d[ref][m, 0]))

    per = []
    lines += ["", f"Rule (1), arm {arm} against 5b (D-065's guard-rails; women's F1 |error| against whole-cycle LPC)"]
    for s in (1, 2):
        ref, run = FIVEB[s], RUNS[arm][s]
        a, b = dd.last_eval(ref), dd.last_eval(run)
        f = {**{f"syn {k}": (b[k] - a[k]) / SE[k] for k in SE}, "syn RPA": b["RPA"] - a["RPA"],
             **{f"dev {k}": v for k, v in dd.paired(ref, run).items()}, "women F1": err_women(run, ref, "cycle")}
        r = vj[f"s{s}"]
        ci = r["reliability_ci"] if "reliability_ci" in r else r["reliability_ci_vs_A"]
        per.append((f, ci, r["w/m"], r["probe_excess"]))
        cp = err_women(run, ref, "cp")
        lines.append(f"   seed {s}: synthetic F1-F4 " + " ".join(f"{f[f'syn {k}']:+.1f}" for k in SE) + f" SE, RPA {f['syn RPA']:+.2f}"
                     f" | Hillenbrand F1/F2/F3 {f['dev F1']:+.1f}/{f['dev F2']:+.1f}/{f['dev F3']:+.1f} Hz, PTDB RPA {f['dev RPA']:+.1f}"
                     f" | women F1 |error| vs whole-cycle {f['women F1']:+.1f} Hz (reported: vs closed phase {cp:+.1f}; signed "
                     f"vs closed phase {signed(ref, 'cp'):+.1f} -> {signed(run, 'cp'):+.1f}, vs whole-cycle {signed(ref, 'cycle'):+.1f} -> "
                     f"{signed(run, 'cycle'):+.1f})"
                     f" | length [{ci[0]:+.3f}, {ci[1]:+.3f}], w/m {r['w/m']:.3f}, probe excess {r['probe_excess']:+.1f} c/oct")
        res[f"rule1|{arm}|s{s}"] = {**f, "women F1 cp": cp, "length_ci": list(ci), "w/m": r["w/m"], "probe_excess": r["probe_excess"]}

    def ok(f, ci, wm, ex):
        syn = all(f[f"syn {k}"] <= 2 for k in SE) and f["syn RPA"] >= -0.1
        form = syn and f["dev F1"] <= 4 and f["dev F2"] <= 9 and f["dev F3"] <= 20 and f["dev RPA"] >= -1.0 and f["women F1"] <= 5
        return (form, ci[0] > -0.02 and 0.85 <= wm <= 0.92, ex <= 10)

    seeds = [ok(*p) for p in per]
    fm = {k: float(np.mean([p[0][k] for p in per])) for k in per[0][0]}
    r = vj["pair"]
    ci = r["reliability_ci"] if "reliability_ci" in r else r["reliability_ci_vs_A"]
    mean = ok(fm, ci, r["w/m"], r["probe_excess"])
    robust = seeds[0] == seeds[1]
    res[f"rule1|{arm}"] = {"seed_means": fm, "criteria": mean, "per_seed": seeds, "robust": robust, "pass": all(mean)}
    lines.append(f"   seed means: formants {'yes' if mean[0] else 'NO'} (women F1 {fm['women F1']:+.1f} Hz), length "
                 f"{'yes' if mean[1] else 'NO'} [{ci[0]:+.3f}, {ci[1]:+.3f}] w/m {r['w/m']:.3f}, f0 guard {'yes' if mean[2] else 'NO'}"
                 f" -> {'PASSES' if all(mean) else 'FAILS'}" + ("" if robust else " (NOT ROBUST TO THE SEED)"))
    return all(mean)


def reported_val(lines, res):
    lines += ["", "Reported: synthetic validation (each set's first 512 held-out clips, clean), median F1 |error| (cents) on "
              "voiced sonorant frames: interactive-feedback clips against acoustic / closed labels; other clips"]
    for name in ("B", "BpI"):
        for s in (1, 2):
            row = []
            for r in (FIVEB[s], RUNS["B"][s], RUNS["B+I"][s]):
                p = CACHE / f"val_{r}.npz"
                if not p.exists():
                    continue
                X = np.load(p)[name]
                fc, fa, inter, fm = X[:, 0:4], X[:, 4:8], X[:, 9] > 0.5, X[:, 10:14]
                parts = []
                if inter.any():
                    parts.append(f"interactive {np.nanmedian(_cents(fm[inter, 0], fa[inter, 0])):.0f} / "
                                 f"{np.nanmedian(_cents(fm[inter, 0], fc[inter, 0])):.0f} ({int(inter.sum())} frames)")
                parts.append(f"other {np.nanmedian(_cents(fm[~inter, 0], fc[~inter, 0])):.0f}")
                row.append(f"{r}: " + ", ".join(parts))
                res[f"val|{name}|{r}"] = parts
            lines.append(f"   set {name.replace('p', '+')}, seed {s}: " + "; ".join(row))


def reported_labels(lines, res):
    """The acoustic-minus-closed F1 shift the B+I labels carry, by f0 band (voiced sonorant frames of interactive clips)."""
    flat = SETS["B+I"]
    if not flat.exists():
        return
    fc = np.load(flat / "label_formants.npy", mmap_mode="r")
    fa = np.load(flat / "label_formants_acoustic.npy", mmap_mode="r")
    f0 = np.load(flat / "label_f0.npy", mmap_mode="r")
    v = (np.load(flat / "label_voiced.npy", mmap_mode="r") > 0.5) & (np.load(flat / "label_sonorant.npy", mmap_mode="r") > 0.5)
    idx = np.arange(0, len(f0), 7)
    c, a, f, vv = np.asarray(fc[idx, 0]), np.asarray(fa[idx, 0]), np.asarray(f0[idx]), np.asarray(v[idx])
    m = vv & np.isfinite(a) & np.isfinite(c) & (a != c)
    sh = 1200 * np.log2(a[m] / c[m])
    lines += ["", f"Reported: B+I's label shift, acoustic - closed F1 on interactive voiced frames (every 7th frame): median "
              f"{np.median(sh):+.0f} c, {np.mean(m[vv]):.1%} of voiced sonorant frames interactive"]
    for lo_, hi_ in F0_BANDS:
        b = (f[m] >= lo_) & (f[m] < hi_)
        if b.any():
            hz = np.median(a[m][b] - c[m][b])
            lines.append(f"   f0 {lo_}-{hi_}: {np.median(sh[b]):+.0f} c ({hz:+.0f} Hz), {int(b.sum())} frames")
            res[f"labelshift|{lo_}"] = [float(np.median(sh[b])), float(hz)]


def reported_d160(lines, res):
    d160 = _mod("d160_score")
    d153 = _mod("d153_vocalset_arms")
    units = d153._units()
    lines += ["", "Reported: D-160's VocalSet measure (D-153's 188 files, mean failure share) and D-155's low-f0 B2 grid "
              "(failure at B2 250-400)"]
    d155 = _mod("d155_b2_grid")
    ks = d155._keys()
    for s in (1, 2):
        row = []
        for r in (FIVEB[s], RUNS["B"][s], RUNS["B+I"][s]):
            try:
                vs = float(d160._vs_shares(r, units).mean())
                sc = json.loads((ROOT / f"cache/d155/{r}.json").read_text(encoding="utf-8"))
                wide = float(np.mean([sc[d155._key(k)] for k in ks if k[1] <= 140 and k[3] >= 250 and d155._key(k) in sc]))
                row.append(f"{r} {vs:.3f} / {wide:.3f}")
                res[f"d160|{r}"] = [vs, wide]
            except (FileNotFoundError, KeyError) as e:
                row.append(f"{r} missing ({type(e).__name__})")
        lines.append(f"   seed {s}: " + "; ".join(row))


def cmd_report(sw):
    REP.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    lines = ["D-211: teacher v3.2. B (train_v3b: train_v2w with the source guards) and B+I (train_v3bi: half the tube "
             "clips interactive coupled, acoustic labels), from scratch on 5b's recipe, seeds 1 and 2, against 5b."]
    r1 = {arm: rule1(sw, arm, lines, res) for arm in ("B", "B+I")}
    runs = [*FIVEB.values(), *RUNS["B"].values(), *RUNS["B+I"].values()]
    d203, lab, keep, feats = _d203_set(runs)
    r2 = rule2(lab, keep, feats, np.random.default_rng([5211, 2]), lines, res)
    r3 = rule3(d203, lab, keep, feats, lines, res)
    if r1["B+I"] and r2:
        v32 = "B+I is teacher v3.2"
    elif r1["B"]:
        v32 = "B+I does not qualify; B passes (1): B or v3.1 is Hannah's call"
    else:
        v32 = "neither arm qualifies; v3.1 stays"
    res["v3.2"] = v32
    lines += ["", f"DECISION: {v32}. Rule (3), decided separately: " + ("holds" if r3 else "does not hold") + "."]
    for fn in (reported_val, reported_labels, reported_d160):
        try:
            fn(lines, res)
        except Exception as e:  # reported measures never block the decision
            lines.append(f"   ({fn.__name__} unavailable: {type(e).__name__}: {e})")
    (REP / "d211.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d211.json").write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                                   encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "features":
        cmd_features(sys.argv[2].split(","))
    elif cmd == "val":
        cmd_val(sys.argv[2].split(","))
    elif cmd == "report":
        cmd_report(sys.argv[2])
