"""D-163: M3's acceptance, teacher v3.1's seed mean against teacher v2's, on dev (deciding) and semi-private (one
logged use), with the hard-case suite, the probe tally and the dropped formant as a reported defect.

    python scripts/analysis/d163_accept.py gold TIER      -> cache/d163/ (Hillenbrand, PTDB-TUG, MIR-1K, MDB predictions; GPU)
    python scripts/analysis/d163_accept.py suite          -> cache/d163/suite_<model>.json (GPU)
    python scripts/analysis/d163_accept.py defect         -> cache/d153, cache/d155, cache/d163/grid.json (CPU)
    python scripts/analysis/d163_accept.py report TIER    -> reports/analysis/d163/gold_<tier>.{txt,json}
    python scripts/analysis/d163_accept.py reading        -> reports/analysis/d163/d163.{txt,json}

The closed-phase columns come from add_model.py on cache/m3w (PTDB-TUG's every-third-file subset, windowed), run by the
chain. TIER is dev or semi; semi is a logged use (D-024).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache/d163"
REP = ROOT / "reports/analysis/d163"
CP = ROOT / "cache/m3w/ptdb_egg_sub.npz"
V31 = ("d040_5b_s1_b20k", "d040_5b_s2_b20k")
V2_ALL = ("teacher_v2_d16k", "teacher_v2s1_d16k")
N_BOOT = 1000
GROUPS = ("men", "women", "boys", "girls")
F0_SETS = ("ptdb_tug", "mir1k", "mdb_stem_synth")
# D-163's tolerances
TOL_DR, TOL_RPA, TOL_CP, TOL_SUITE = 1.0, 0.5, 5.0, 1.0
# amendment 1: the probe tally's resolution floor per unit
FLOOR = {"slope": 0.02, "log2": 0.004, "cents": 5.0, "hz": 2.0}
OUTPUT_GROUP = {"F1": "F1", "F2": "F2", "F3": "F3", "F4": "F4", "B1": "bandwidths", "B2": "bandwidths",
                "B3": "bandwidths", "B4": "bandwidths", "f0": "f0"}


def _mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _ck(m: str) -> str:
    return str(ROOT / f"runs/{m}/ckpt_last.pt")


def v2_models() -> tuple[tuple[str, ...], bool]:
    """(v2's models, whether the single-seed fallback applies): the fallback when the replica check failed."""
    rep = (REP / "replica.txt").read_text(encoding="utf-8")
    if "REPRODUCES:" in rep and "DOES NOT" not in rep:
        if not (ROOT / "runs/teacher_v2s1_d16k/ckpt_last.pt").exists():
            raise SystemExit("replica reproduced but teacher_v2s1_d16k is missing")
        return V2_ALL, False
    return V2_ALL[:1], True


# ---------------------------------------------------------------------------------------------------------- inference
def cmd_gold(tier: str) -> None:
    from vocal_analysis.config import load_config
    from vocal_analysis.eval.report import run_f0_baseline, run_formant_baseline, run_frame_labels
    from vocal_analysis.eval.teacher_eval import teacher_baselines

    assert tier in ("dev", "semi")
    if tier == "semi":
        print("semi-private use: log it in docs/decisions.md (D-163)", flush=True)
    cfg = load_config(None, [])
    log = lambda m: print(m, flush=True)  # noqa: E731
    CACHE.mkdir(parents=True, exist_ok=True)
    for m in V31 + v2_models()[0]:
        fb, f0b = teacher_baselines(_ck(m), m)
        run_formant_baseline(fb, cfg, CACHE, False, log, tiers=(tier,))
        for c in F0_SETS:
            run_f0_baseline(f0b, c, cfg, CACHE, False, log, tiers=(tier,))
    run_frame_labels("ptdb_tug", cfg, CACHE, False, log, tiers=(tier,))


def cmd_suite() -> None:
    from vocal_analysis.eval.teacher_eval import suite_metrics

    CACHE.mkdir(parents=True, exist_ok=True)
    for m in V31 + v2_models()[0]:
        p = CACHE / f"suite_{m}.json"
        if not p.exists():
            p.write_text(json.dumps(suite_metrics(_ck(m), ROOT / "data/synth/suite_v1", print), indent=1), encoding="utf-8")


def cmd_defect() -> None:
    import torch

    from vocal_analysis.models.infer import load_teacher

    v2 = list(v2_models()[0])
    d153 = _mod("d153", ROOT / "scripts/analysis/d153_vocalset_arms.py")
    d153.cmd_run(v2)
    d155 = _mod("d155", ROOT / "scripts/analysis/d155_b2_grid.py")
    d155.cmd_run(v2)
    d147 = _mod("d147", ROOT / "scripts/analysis/d147_branch_spread.py")
    d143 = _mod("d143", ROOT / "scripts/analysis/d143_probe.py")
    sets = d147.clip_sets(d143)
    torch.set_num_threads(6)
    dev = torch.device("cpu")
    path = CACHE / "grid.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for m in v2:
        if m not in res:
            md = load_teacher(_ck(m), dev)[0]
            res[m] = {"grid": d147.fail_by_clip(md, dev, sets["grid"]), "grid_keys": [it[0] for it in sets["grid"]]}
            path.write_text(json.dumps(res), encoding="utf-8")
            print(m, flush=True)


# ------------------------------------------------------------------------------------------------------------ scoring
def _boot_idx(n: int, rng) -> np.ndarray:
    return rng.integers(0, n, (N_BOOT, n))


def _contrast(stat_by_model: dict[str, np.ndarray], v2: tuple[str, ...]) -> np.ndarray:
    """Seed mean of v3.1 minus seed mean of v2, element-wise over [point, resamples...]."""
    return np.mean([stat_by_model[m] for m in V31], 0) - np.mean([stat_by_model[m] for m in v2], 0)


def _summ(x: np.ndarray) -> dict:
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return {"point": float(x[0]), "low": float(lo), "high": float(hi)}


def _per_speaker(spk: np.ndarray, vals: dict[str, np.ndarray], mask: np.ndarray):
    """Speakers and per-speaker sums of each value (rows: speakers) for frames or tokens in mask."""
    sp = np.unique(spk[mask])
    idx = np.searchsorted(sp, spk[mask])
    return sp, {k: np.bincount(idx, weights=v[mask].astype(float), minlength=len(sp)) for k, v in vals.items()}


def _ratio_stat(sums_num: dict, sums_den: np.ndarray, boot: np.ndarray, scale: float = 1.0) -> dict[str, np.ndarray]:
    """[point, resamples] of sum(num) / sum(den) * scale per model."""
    out = {}
    for m, num in sums_num.items():
        pt = num.sum() / sums_den.sum()
        bs = num[boot].sum(1) / sums_den[boot].sum(1)
        out[m] = scale * np.r_[pt, bs]
    return out


def cmd_report(tier: str) -> dict:
    from vocal_analysis.eval import tiers as T
    from vocal_analysis.eval.metrics import cents_error
    from vocal_analysis.eval.report import FORMANT_CORPUS, _cache_path, _tier_tag

    v2, fallback = v2_models()
    models = V31 + v2
    rng = np.random.default_rng(163)
    res: dict = {"tier": tier, "v2": list(v2), "fallback": fallback}
    lines = [f"D-163, {tier}: teacher v3.1 seed mean ({' + '.join(V31)}) minus teacher v2 "
             f"({' + '.join(v2)}{', single-seed fallback' if fallback else ''}); paired bootstrap over speakers, "
             f"{N_BOOT} resamples, 95 %.", ""]

    def load(name, corpus):
        return dict(np.load(_cache_path(CACHE, name, corpus, (tier,)), allow_pickle=True))

    # Hillenbrand
    H = {m: load(m, FORMANT_CORPUS) for m in models}
    ref, spk, grp = H[models[0]]["ref"], H[models[0]]["speaker"].astype(str), H[models[0]]["group"].astype(str)
    for m in models:
        assert np.array_equal(H[m]["ref"], ref, equal_nan=True)
    hil = {}
    for k in range(4):
        ok = np.isfinite(ref[:, k])
        err = {m: np.abs(H[m]["est"][:, k] - ref[:, k]) for m in models}
        hit = {m: (err[m] <= 0.2 * ref[:, k]) & (err[m] <= 200) for m in models}
        sp, sums = _per_speaker(spk, {**{m: np.nan_to_num(err[m]) for m in models}, "n": np.ones(len(spk))}, ok)
        boot = _boot_idx(len(sp), rng)
        mae = _ratio_stat({m: sums[m] for m in models}, sums["n"], boot)
        c = _contrast(mae, v2)
        hil[f"F{k + 1} MAE"] = {**_summ(c), **{m: float(mae[m][0]) for m in models},
                                "spread_v31": float(abs(mae[V31[0]][0] - mae[V31[1]][0]))}
        if k < 3:
            for g in GROUPS:
                mk = ok & (grp == g)
                sp, sums = _per_speaker(spk, {**{m: hit[m] for m in models}, "n": np.ones(len(spk))}, mk)
                boot = _boot_idx(len(sp), rng)
                dr = _ratio_stat({m: sums[m] for m in models}, sums["n"], boot, 100.0)
                c = _contrast(dr, v2)
                hil[f"F{k + 1} DR {g}"] = {**_summ(c), **{m: float(dr[m][0]) for m in models},
                                           "spread_v31": float(abs(dr[V31[0]][0] - dr[V31[1]][0]))}
        if k == 0:  # reported: women's and children's F1 MAE
            for name, gs in (("women", ("women",)), ("children", ("boys", "girls"))):
                mk = ok & np.isin(grp, gs)
                sp, sums = _per_speaker(spk, {**{m: np.nan_to_num(err[m]) for m in models}, "n": np.ones(len(spk))}, mk)
                boot = _boot_idx(len(sp), rng)
                mae = _ratio_stat({m: sums[m] for m in models}, sums["n"], boot)
                hil[f"F1 MAE {name} (reported)"] = {**_summ(_contrast(mae, v2)), **{m: float(mae[m][0]) for m in models}}
    res["hillenbrand"] = hil

    # f0 sets: RPA on voiced reference frames (as m2_paired), voicing F1 on PTDB-TUG
    f0res = {}
    for c in F0_SETS:
        D = {m: load(m, c) for m in models}
        r, s = D[models[0]]["ref"], D[models[0]]["speaker"].astype(str)
        rv = np.isfinite(r) & (r > 0)
        hits = {}
        for m in models:
            e = D[m]["est"]
            ok = np.isfinite(e) & (e > 0) & rv
            h = np.zeros(len(r), bool)
            h[ok] = np.abs(cents_error(e[ok], r[ok])) <= 50
            hits[m] = h
        masks = [("all frames", rv)]
        if c == "ptdb_tug":
            lab = np.load(CACHE / f"labels__ptdb_tug{_tier_tag((tier,))}.npz", allow_pickle=True)["labels"]
            masks.append(("modal", rv & (lab == "modal")))
        for nm, mk in masks:
            sp, sums = _per_speaker(s, {**hits, "n": np.ones(len(r))}, mk)
            boot = _boot_idx(len(sp), rng)
            rpa = _ratio_stat({m: sums[m] for m in models}, sums["n"], boot, 100.0)
            f0res[f"{c} RPA {nm}"] = {**_summ(_contrast(rpa, v2)), **{m: float(rpa[m][0]) for m in models},
                                      "spread_v31": float(abs(rpa[V31[0]][0] - rpa[V31[1]][0]))}
        if c == "ptdb_tug":
            fin = np.isfinite(r)
            sp = np.unique(s[fin])
            idx = np.searchsorted(sp, s[fin])
            boot = _boot_idx(len(sp), rng)
            vf = {}
            for m in models:
                pv, tv = (D[m]["prob"] >= 0.5)[fin], (r > 0)[fin]
                tp, fp, fn = (np.bincount(idx, weights=(a & b).astype(float), minlength=len(sp)) for a, b in
                              ((pv, tv), (pv, ~tv), (~pv, tv)))
                f1 = lambda TP, FP, FN: 100 * 2 * TP / (2 * TP + FP + FN)  # noqa: E731
                vf[m] = np.r_[f1(tp.sum(), fp.sum(), fn.sum()), f1(tp[boot].sum(1), fp[boot].sum(1), fn[boot].sum(1))]
            f0res["ptdb_tug voicing F1"] = {**_summ(_contrast(vf, v2)), **{m: float(vf[m][0]) for m in models},
                                            "spread_v31": float(abs(vf[V31[0]][0] - vf[V31[1]][0]))}
    res["f0"] = f0res

    # closed-phase |F1 bias| on PTDB-TUG's subset (median over speakers of each speaker's median model - closed phase)
    d = dict(np.load(CP, allow_pickle=True))
    tmap = T.load()
    ctier = np.array([T.tier_of(str(x) if ":" in str(x) else f"ptdb_tug:{x}", tmap) for x in d["speaker"]])
    cpres = {}
    for sex, lab in (("f", "women"), ("m", "men")):
        mk = (ctier == tier) & (d["sex"] == sex) & np.isfinite(d["cp"][:, 0]) & np.all([np.isfinite(d[m][:, 0]) for m in models], 0)
        sp = np.unique(d["speaker"][mk])
        med = {m: np.array([np.median(d[m][mk & (d["speaker"] == x), 0] - d["cp"][mk & (d["speaker"] == x), 0]) for x in sp])
               for m in models}
        boot = _boot_idx(len(sp), rng)
        ab = {m: np.abs(np.r_[np.median(med[m]), np.median(med[m][boot], 1)]) for m in models}
        sb = {m: float(np.median(med[m])) for m in models}
        cpres[f"closed-phase |F1 bias| {lab}"] = {**_summ(_contrast(ab, v2)), **{m: float(ab[m][0]) for m in models},
                                                   "signed": sb, "n_speakers": int(len(sp)),
                                                   "spread_v31": float(abs(ab[V31[0]][0] - ab[V31[1]][0]))}
    res["closed_phase"] = cpres

    # the rule
    def beyond(x, lim):  # the fallback: a margin must also exceed v3.1's seed spread
        return max(lim, x.get("spread_v31", 0.0)) if fallback else lim

    imp = [k for k in ("F1 MAE", "F2 MAE", "F3 MAE") if hil[k]["high"] < 0 and (not fallback or -hil[k]["point"] > hil[k]["spread_v31"])]
    worse_formant = [k for k in ("F1 MAE", "F2 MAE", "F3 MAE", "F4 MAE") if hil[k]["low"] > 0]
    primary = len(imp) >= 2 and not worse_formant
    guards = []
    for k, v in hil.items():
        if " DR " in k and v["high"] < 0 and v["point"] < -beyond(v, TOL_DR):
            guards.append(k)
    for k, v in f0res.items():
        if v["high"] < 0 and v["point"] < -beyond(v, TOL_RPA):
            guards.append(k)
    for k, v in cpres.items():
        if v["low"] > 0 and v["point"] > beyond(v, TOL_CP):
            guards.append(k)
    res["primary"] = {"improved": imp, "worse": worse_formant, "pass": primary}
    res["guards_failed"] = guards
    res["pass"] = bool(primary and not guards)

    def row(k, v, unit):
        ms = "  ".join(f"{m} {v[m]:.2f}" for m in models)
        return f"  {k:34s} {v['point']:+7.2f} [{v['low']:+.2f}, {v['high']:+.2f}] {unit}   ({ms})"

    lines.append(f"Hillenbrand ({len(np.unique(spk))} speakers): MAE in Hz, DR in points")
    lines += [row(k, v, "Hz" if "MAE" in k else "pt") for k, v in hil.items()]
    lines += ["", "f0 and voicing (points)"] + [row(k, v, "pt") for k, v in f0res.items()]
    lines += ["", "PTDB-TUG closed phase (every third file), |median F1 bias| in Hz"]
    lines += [row(k, v, f"Hz, {v['n_speakers']} speakers") for k, v in cpres.items()]
    lines += ["", f"Primary: improved {imp or 'none'}; worse beyond noise {worse_formant or 'none'} -> {'PASS' if primary else 'FAIL'}",
              f"Guards failed: {guards or 'none'}", f"{tier}: {'PASSES' if res['pass'] else 'FAILS'}"]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / f"gold_{tier}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / f"gold_{tier}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(lines))
    return res


# ------------------------------------------------------------------------------------------------- suite, probes, defect
def _suite(v2) -> tuple[list[str], dict]:
    S = {m: json.loads((CACHE / f"suite_{m}.json").read_text(encoding="utf-8"))["cases"] for m in V31 + v2}
    lines, res, fails = ["Hard-case suite (suite_v1): F1-F3 DR change, v3.1 seed mean minus v2's (points); a case fails below -1"], {}, []
    for case in S[V31[0]]:
        cells = {}
        for k in (1, 2, 3):
            a = 100 * np.mean([S[m][case][f"F{k}_dr"] for m in V31])
            b = 100 * np.mean([S[m][case][f"F{k}_dr"] for m in v2])
            cells[f"F{k}"] = a - b
            if a - b < -TOL_SUITE:
                fails.append(f"{case} F{k}")
        res[case] = cells
        lines.append(f"  {case:14s} " + "  ".join(f"{k} {v:+5.1f}" for k, v in cells.items()))
    lines.append(f"  failing cells: {fails or 'none'}")
    return lines, {"cases": res, "failed": fails}


def _unit(probe: str, key: str) -> str:
    if probe == "channel":
        return "cents" if key.endswith("change_cents") else "hz"
    if probe == "reversal":
        return "cents"
    return "log2" if "/change/" in key else "slope"


def _output(probe: str, key: str) -> str:
    parts = key.split("/")
    return parts[1] if probe == "channel" else parts[0] if probe == "reversal" else parts[-1]


def _probes(v2) -> tuple[list[str], dict]:
    pt = _mod("probe_thresholds", ROOT / "scripts/analysis/probe_thresholds.py")
    th = json.loads((ROOT / "reports/probes/thresholds.json").read_text(encoding="utf-8"))["probes"]
    tally = {g: {"worse": 0, "better": 0, "n": 0} for g in ("F1", "F2", "F3", "F4", "bandwidths", "f0")}
    missing = []
    for probe, ms in th.items():
        pdir = ROOT / "reports/probes" / probe
        J = {}
        for m in V31 + v2:
            f = pdir / f"{m}.json"
            if not f.exists():
                missing.append(f"{probe}/{m}")
                continue
            J[m] = pt._measures(probe, json.loads(f.read_text(encoding="utf-8")))
        if len(J) < len(V31 + v2):
            continue
        for key, t in ms.items():
            g = OUTPUT_GROUP.get(_output(probe, key))
            if g is None or not all(key in J[m] for m in J):
                continue
            ideal = t["ideal"]
            dv31 = abs(np.mean([J[m][key]["point"] for m in V31]) - ideal)
            dv2 = abs(np.mean([J[m][key]["point"] for m in v2]) - ideal)
            thr = max(t["threshold"], FLOOR[_unit(probe, key)])
            tally[g]["n"] += 1
            tally[g]["worse"] += int(dv31 - dv2 > thr)
            tally[g]["better"] += int(dv2 - dv31 > thr)
    from math import comb

    for v in tally.values():  # amendment 2: one-sided sign test on the flagged measures
        k, n = v["worse"], v["worse"] + v["better"]
        v["p"] = float(sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0
    reg = [g for g, v in tally.items() if v["worse"] > v["better"] and v["p"] < 0.05]
    lines = ["Probe tally (D-126 thresholds, amendment 1 floors): measures where v3.1's seed mean is further from the ideal "
             "than v2's by more than the threshold (worse) or closer (better); a regression needs worse > better and a "
             "one-sided sign test p < 0.05 (amendment 2)"]
    lines += [f"  {g:10s} worse {v['worse']:3d}  better {v['better']:3d}  of {v['n']:3d}  sign test p {v['p']:.3f}" for g, v in tally.items()]
    lines.append(f"  regressions: {reg or 'none'}" + (f"   (missing scores: {missing})" if missing else ""))
    return lines, {"tally": tally, "regressions": reg, "missing": missing}


def _defect(v2) -> tuple[list[str], dict]:
    d153 = _mod("d153", ROOT / "scripts/analysis/d153_vocalset_arms.py")
    units = d153._units()

    def vs_share(m):  # as d153's report: 5b's readings are D-152's stored ones
        if m.startswith("d040_5b"):
            Fs = [u["ref"][m] for u in units]
        else:
            z = np.load(d153.CACHE / f"{m}.npz")
            Fs = [z[str(i)] for i in range(len(units))]
        return float(np.mean([d153._share(F, u["P"]) for F, u in zip(Fs, units)]))

    vs = {m: vs_share(m) for m in V31 + v2}
    nulls = {s: [vs_share(d153.run_name(a, s)) for a in d153.NULL] for s in (1, 2)}
    vs_spread = max(max(v) - min(v) for v in nulls.values())
    d147 = json.loads((ROOT / "reports/analysis/d147/d147.json").read_text(encoding="utf-8"))
    gp = CACHE / "grid.json"
    mine = json.loads(gp.read_text(encoding="utf-8")) if gp.exists() else {}

    def prim(r):
        keys, g = r["grid_keys"], r["grid"]
        cell = [str(j) for j, k in enumerate(keys) if float(k.split("|")[1][1:]) <= 140
                and 250 <= float(k.split("|")[2][1:]) <= 500 and str(j) in g]
        return float(np.mean([g[j] for j in cell]))

    gr = {m: prim(d147[m] if m in d147 else mine[m]) for m in V31 + v2}
    gnull = {s: [prim(d147[f"d040_5b_s{s}_b20k" if a == "d040_5b" else f"{a}_s{s}"]) for a in ("d040_5b", "d090_f5", "d090_f57")]
             for s in (1, 2)}
    g_spread = max(max(v) - min(v) for v in gnull.values())
    b2 = {}
    for m in V31 + v2:
        p = ROOT / f"cache/d155/{m}.json"
        if p.exists():
            z = json.loads(p.read_text(encoding="utf-8"))
            b2[m] = z
    dv = np.mean([vs[m] for m in V31]) - np.mean([vs[m] for m in v2])
    dg = np.mean([gr[m] for m in V31]) - np.mean([gr[m] for m in v2])
    regress = bool(dv > vs_spread and dg > g_spread)
    lines = ["Dropped formant (reported, a known defect; D-163): dropped-F2 share",
             f"  VocalSet (D-153's files): " + "  ".join(f"{m} {vs[m]:.3f}" for m in vs) +
             f"; v3.1 - v2 {dv:+.3f}, null-branch spread {vs_spread:.3f}",
             f"  tipping grid, primary cells (D-147): " + "  ".join(f"{m} {gr[m]:.3f}" for m in gr) +
             f"; v3.1 - v2 {dg:+.3f}, null-branch spread {g_spread:.3f}",
             f"  D-155's B2 steps: scored for {sorted(b2)} (cache/d155; read with d155_b2_grid.py's cells)",
             f"  -> {'a REGRESSION introduced during M3 (Hannah decides)' if regress else 'not a regression beyond the branch spread'}"]
    return lines, {"vocalset": vs, "vocalset_spread": vs_spread, "grid": gr, "grid_spread": g_spread,
                   "v31_minus_v2": {"vocalset": float(dv), "grid": float(dg)}, "regression": regress}


def cmd_reading() -> None:
    v2, fallback = v2_models()
    dev = json.loads((REP / "gold_dev.json").read_text(encoding="utf-8"))
    semi_p = REP / "gold_semi.json"
    semi = json.loads(semi_p.read_text(encoding="utf-8")) if semi_p.exists() else None
    sl, sres = _suite(v2)
    pl, pres = _probes(v2)
    dl, dres = _defect(v2)
    hard = not sres["failed"] and not pres["regressions"]
    if not dev["pass"] or not hard:
        reading = "NOT ACCEPTED"
    elif semi is None:
        reading = "INCOMPLETE (semi-private not scored)"
    else:
        reading = "ACCEPTED" if semi["pass"] else "DOES NOT REPLICATE"
    lines = [f"D-163: M3's acceptance. v3.1 = {' + '.join(V31)}; v2 = {' + '.join(v2)}" +
             (" (single-seed fallback)" if fallback else ""), "",
             f"dev: {'PASSES' if dev['pass'] else 'FAILS'} (gold_dev.txt); "
             f"semi-private: {'-' if semi is None else 'PASSES' if semi['pass'] else 'FAILS'} (gold_semi.txt)", ""]
    lines += sl + [""] + pl + [""] + dl + ["", f"Reading (registered): {reading}"]
    (REP / "d163.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d163.json").write_text(json.dumps({"reading": reading, "suite": sres, "probes": pres, "defect": dres,
                                               "dev_pass": dev["pass"], "semi_pass": None if semi is None else semi["pass"]},
                                              indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1]
    if cmd == "gold":
        cmd_gold(sys.argv[2])
    elif cmd == "suite":
        cmd_suite()
    elif cmd == "defect":
        cmd_defect()
    elif cmd == "report":
        cmd_report(sys.argv[2])
    elif cmd == "reading":
        cmd_reading()
    else:
        raise SystemExit(__doc__)
