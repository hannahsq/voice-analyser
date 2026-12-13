r"""D-252: does the round trip read real sustained vowels better through v3.1's frozen trunk than through B+I's?
See decisions.md D-252.

The adopted teacher v3.1 (runs/d040_5b_s{1,2}_b20k, keys v1 and v2) replaces D-211's B+I trunks under both heads:
D-249's tract head (L+F through D-249's frozen emulator, on D-249's close-prior clips) and D-247's KT pulse head (on
D-223's training clips with D-235's ALL inputs), then E1 (D-246) on the Saarbrücken dev recordings. Every step calls
the earlier scripts' functions with v3.1's trunk keys and this entry's caches (cache/d252, runs/d252); the earlier
caches are only read (clip audio is hard-linked, never re-rendered). D-249's trunk features for v1 and v2 are added
to cache/d249 beside bi1's and bi2's (new files keyed by trunk; nothing there is overwritten).

    python scripts/analysis/d252_v31_heads.py tract_features  (GPU: v1, v2 on D-249's clips; v2's D-203 evaluation
                                                               features linked from cache/d218's v31)
    python scripts/analysis/d252_v31_heads.py tract_heads     (GPU: L+F heads as D-249's)
    python scripts/analysis/d252_v31_heads.py tract_synth     (CPU: D-203's evaluation clips, R^2 and pole cents)
    python scripts/analysis/d252_v31_heads.py link            (hard-link D-223's and D-236's clips and the
                                                               trunk-independent pulse-stage files)
    python scripts/analysis/d252_v31_heads.py stage NAME      (D-248's stages: trunk_h inputs f0_stat pds prep
                                                               feats_stat f0_moving feats_moving truth)
    python scripts/analysis/d252_v31_heads.py pulse_head TK SEED   (GPU: D-247's KT recipe, 80 epochs)
    python scripts/analysis/d252_v31_heads.py pulse_score     (CPU: D-247's scoring on D-223's evaluation clips)
    python scripts/analysis/d252_v31_heads.py pulse_report
    python scripts/analysis/d252_v31_heads.py real_trunk      (GPU: D-238's trunk pass over the dev recordings)
    python scripts/analysis/d252_v31_heads.py real_feats      (CPU: D-238's feature pass, inverted and as recorded)
    (E1 itself is D-246's score and report, run by the chain with D246_* pointing here.)
    python scripts/analysis/d252_v31_heads.py report          (the rule: v3.1 against D-249's B+I, paired)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
C = Path(os.environ.get("D252_CACHE", ROOT / "cache/d252"))
REP = Path(os.environ.get("D252_REP", ROOT / "reports/analysis/d252"))
RUNS = Path(os.environ.get("D252_RUNS", ROOT / "runs/d252"))
SMOKE_N = int(os.environ["D252_SMOKE_N"]) if os.environ.get("D252_SMOKE_N") else None
TK = ("v1", "v2")
RUN = {"v1": "d040_5b_s1_b20k", "v2": "d040_5b_s2_b20k"}
CKPT = {k: ROOT / "runs" / r / "ckpt_020000.pt" for k, r in RUN.items()}
SEEDS = (243, 244)
THRESH = 0.3  # dB, D-246's
BAR = 3.87
N_BOOT = 2000
STAGE_DIRS = ("d223", "d224", "d225", "d233", "d234", "d235", "d236", "d243")

os.environ.setdefault("D222_CACHE", str(C / "d222"))
for _d in STAGE_DIRS:
    os.environ.setdefault(f"{_d.upper()}_CACHE", str(C / _d))
os.environ.setdefault("D247_CKPT", str(RUNS / "ckpt"))
os.environ.setdefault("D247_REP", str(REP / "pulse"))
sys.path.insert(0, str(ROOT / "scripts/analysis"))


def _link(src: Path, dst: Path):
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dst)


# ---------------------------------------------------------------- tract head

def _tract_mods():
    import d249_close_prior as d249  # sets D218_CACHE and D220_CACHE to cache/d249 (setdefault)
    d218, d220 = d249.d218, d249.d220
    d218.TRUNKS = dict(RUN)
    d218.CKPT = dict(CKPT)
    d220.TRUNKS = dict(RUN)
    return d249, d218, d220


def tract_features():
    _, d218, _ = _tract_mods()
    for a in ("C", "U"):
        _link(ROOT / f"cache/d218/feat_eval_v31_{a}.npz", d218._featfile("eval", "v2", a))  # same run, 5b_s2
    d218.features()


def tract_heads():
    import torch
    d249, d218, d220 = _tract_mods()
    dev = d220._dev()
    out = Path(os.environ["D222_CACHE"])
    out.mkdir(parents=True, exist_ok=True)
    lab = d220._ext(d218._labels(d218.TRAIN, d218.N_TRAIN), dict(np.load(d220.CACHE / "labels_train.npz")))
    tr_c, va_c = d218._split(lab)
    emu = d220.Emu(dev)
    for tk in TK:
        p = out / f"head_{tk}_LF.pt"
        if p.exists():
            continue
        Xtr, Ytr, Ftr, _ = d220._frames(d218, "train", tk, tr_c, lab)
        Xva, Yva, Fva, _ = d220._frames(d218, "train", tk, va_c, lab)
        net, mx, sx, my, sy, log = d220._fit(dev, Xtr, Ytr, Ftr, Xva, Yva, Fva, 1.0, emu)
        torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "mx": mx, "sx": sx, "my": my,
                    "sy": sy, "epochs": len(log)}, p)
        print(f"head {tk} LF: {len(log)} epochs, best val loss {min(log):.4f}", flush=True)
        del net, Xtr, Ytr, Ftr, Xva, Yva, Fva
        torch.cuda.empty_cache()


def tract_synth():
    """D-249's synthetic check for v3.1's heads (D-203's evaluation clips, box prior, arm C); reported."""
    from concurrent.futures import ProcessPoolExecutor
    d249, d218, d220 = _tract_mods()
    import d222_cascade_derived as Kd
    lab_e = d220._ext(d218._labels(d218.D203, d218.N_EVAL), dict(np.load(ROOT / "cache/d220/labels_eval.npz")))
    Ftrue = d218._labels(d218.D203, d218.N_EVAL)["F"][:, :4].astype(float)
    ix = {t: i for i, t in enumerate(d220.OUT_T)}
    out = {}
    for tk in TK:
        z = np.load(d218._featfile("eval", tk, "C"))
        Cc = np.repeat(np.arange(len(z["off"]) - 1), np.diff(z["off"]))
        raw = Kd._apply(*Kd._load_head(tk, "LF", "cpu"), z["h"].astype(np.float32), "cpu")
        ids = np.arange(len(lab_e["q1"]))
        M = np.stack([raw[Cc == j].mean(0) if np.any(Cc == j) else np.full(raw.shape[1], np.nan) for j in ids])
        r = {t: d220._r2(lab_e[t].astype(float), M[:, ix[t]]) for t in ("q1", "q2", "phar")}
        ok = np.all(np.isfinite(M), 1)
        with ProcessPoolExecutor(d220.WORKERS) as ex:
            Pp = np.array(list(ex.map(d249._poles_row, d220._params(M[ok]), chunksize=50)))
        e = np.abs(1200 * np.log2(Pp / Ftrue[ok]))
        r.update({f"F{i + 1}_cents": float(np.nanmedian(e[:, i])) for i in range(4)})
        out[tk] = r
        print(f"D-252 {tk}: " + ", ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "tract_synth.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- pulse head

def link():
    """Clip audio and the stages' trunk-independent files, hard-linked from the earlier caches."""
    src = ROOT / "cache"
    for which in ("train", "eval"):
        for f in sorted((src / "d223" / which).glob("*.npz")):
            _link(f, C / "d223" / which / f.name)
        _link(src / "d223" / f"meta_{which}.npz", C / "d223" / f"meta_{which}.npz")
        _link(src / "d224" / f"inputs_{which}.npz", C / "d224" / f"inputs_{which}.npz")
        _link(src / "d225" / f"prep_{which}.npz", C / "d225" / f"prep_{which}.npz")
        _link(src / "d243" / f"truth_{which}.npz", C / "d243" / f"truth_{which}.npz")
    _link(src / "d224" / "null_pulse.npy", C / "d224" / "null_pulse.npy")
    for kind in ("vibrato", "drift", "fast"):
        for f in sorted((src / "d236" / "clips" / kind).glob("*.npz")):
            _link(f, C / "d236" / "clips" / kind / f.name)
    print(f"linked into {C}", flush=True)


def _pulse_mods():
    import d223_area_pulse_probe as P
    import d224_pulse_sources as Q
    import d233_estimated_f0 as D33
    import d234_short_frames as D34
    import d235_all_short_frames as D35
    import d236_moving_f0 as D36
    import d243_a3_pulse_head as H
    import d247_norm_tv as D47
    P.TRUNKS.update(RUN)
    P.CKPT.update(CKPT)
    Q.H_TRUNKS = TK
    for m in (D33, D34, D35, D36, H, D47):
        m.TRUNKS = TK
    D47.ARMS = {"KT": D47.ARMS["KT"]}
    return P, Q, D33, D34, D35, D36, H, D47


def stage(name):
    """D-248's stage list (its `_stage`, which only runs inside its own chain)."""
    P, Q, D33, D34, D35, D36, H, D47 = _pulse_mods()
    import d225_hb_pulse_head as R
    {"trunk_h": Q.features, "inputs": Q.inputs, "f0_stat": D33.f0_pass, "pds": D34.feats, "prep": R.prep,
     "feats_stat": D35.feats, "f0_moving": D36.f0_pass, "feats_moving": D36.feats, "truth": H.truth}[name]()


def pulse_head(tk, seed):
    *_, D47 = _pulse_mods()
    D47.heads("KT", tk, int(seed))


def pulse_score():
    *_, D47 = _pulse_mods()
    D47.score()


def pulse_report():
    """D-247's per-head rows and seed means for KT on v3.1, and A3's bars (moving-f0 mean at most D-247's BAR on every
    kind, OQ R^2 at least BAR_OQ), per trunk."""
    *_, H, D47 = _pulse_mods()
    try:
        D47.report()
    except Exception as e:  # noqa: BLE001 - D-247's readings compare arms this entry doesn't train
        print(f"(D-247's readings section skipped: {e!r})", flush=True)
    J = {}
    rng = np.random.default_rng(H.SEED)
    Te = H._T("eval")
    ids = [i for i in H._ids("eval") if np.isfinite(Te["peak"][i])]
    S = [json.loads((D47.CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids]
    tru = H.D8._shape(Te["area"][ids])
    oq_t = H.R.oq128(tru)
    L = [f"D-252 pulse heads (KT, 80 epochs) on v3.1's trunks: {len(S)} evaluation clips; seed means of the median "
         "re-render misfit (dB), stationary / vibrato / drift / fast; OQ R^2."]
    for tk in TK:
        rows = []
        for s in SEEDS:
            n = D47._name("KT", tk, s)
            z = np.load(D47.CACHE / f"head_{n}.npz")
            r = {v: float(np.nanmedian([x[v].get(n) if x[v].get(n) is not None else np.nan for x in S])) for v in H.VERSIONS}
            r["oq_r2"] = H._r2(oq_t, H.R.oq128(H.D8._shape(z["est_stationary"][ids])))
            r["final_held"] = float(z["final_held"])
            rows.append(r)
        g = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        g["moving_max"] = max(g[v] for v in H.D36.KINDS)
        g["passes"] = bool(all(g[v] <= D47.BAR for v in H.D36.KINDS) and g["oq_r2"] >= D47.BAR_OQ)
        J[tk] = {"seeds": rows, "mean": g}
        L.append(f"  {tk}: " + " / ".join(f"{g[v]:.2f}" for v in H.VERSIONS) + f"; OQ R^2 {g['oq_r2']:.2f}; held "
                 f"{g['final_held']:.4f}; A3's bars (each moving kind <= {D47.BAR}, OQ R^2 >= {D47.BAR_OQ}): {g['passes']}")
    del rng
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "pulse.json").write_text(json.dumps(J, indent=1))
    (REP / "pulse.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---------------------------------------------------------------- real voices

def _s8():
    import d223_area_pulse_probe as P
    import d238_prereg as S8
    P.TRUNKS.update(RUN)
    P.CKPT.update(CKPT)
    S8.TRUNKS = TK
    recs = S8.recordings()
    if SMOKE_N:
        recs = S8.pilot_set()[:SMOKE_N]
    return S8, S8._files(recs)


def real_trunk():
    S8, files = _s8()
    (C / "d238").mkdir(parents=True, exist_ok=True)
    S8.trunk_pass(files, C / "d238" / "trunk.npz")


def real_feats():
    """As D-238/D-239: features on the inverted clips (feats_flip, what E1's pulse heads read) and as recorded."""
    S8, files = _s8()
    for pol, name in ((-1.0, "feats_flip.npz"), (1.0, "feats.npz")):
        S8.POLARITY = pol
        S8.feature_pass(files, C / "d238" / "trunk.npz", C / "d238" / name)


# ---------------------------------------------------------------- report

def _boot_med(d, person, rng):
    ok = np.isfinite(d)
    d, person = d[ok], person[ok]
    up = np.unique(person)
    idx = {p: np.flatnonzero(person == p) for p in up}
    bs = [np.median(d[np.concatenate([idx[p] for p in rng.choice(up, len(up))])]) for _ in range(N_BOOT)]
    return [float(np.median(d)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def _load(d: Path, trunks):
    S = {}
    for f in sorted((d / "score").glob("*.json")):
        s = json.loads(f.read_text())
        if "error" not in s:
            S[int(f.stem)] = s
    out = {}
    for j, s in S.items():
        pp = [np.nanmean([s[f"{tk}_s{sd}_PP"]["lo"] if isinstance(s.get(f"{tk}_s{sd}_PP"), dict) else np.nan for sd in SEEDS])
              for tk in trunks]
        fl = s["floor"]["lo"] if isinstance(s.get("floor"), dict) and s["floor"].get("lo") is not None else np.nan
        out[j] = {"rec": s["rec"], "sex": s["sex"], "vowel": s["vowel"], "pitch": s["pitch"], "floor": fl,
                  **{tk: x for tk, x in zip(trunks, pp)}}
    return out


def report():
    rng = np.random.default_rng(252)
    new = _load(C / "d246", TK)
    old = _load(ROOT / "cache/d249/d246", ("bi1", "bi2"))
    js = sorted(set(new) & set(old))
    g = lambda D, k: np.array([D[j][k] for j in js], float)  # noqa: E731
    person = np.array([new[j]["rec"] for j in js])
    sex, vow = (np.array([new[j][k] for j in js]) for k in ("sex", "vowel"))
    floor = g(new, "floor")
    v = np.nanmean(np.vstack([g(new, tk) for tk in TK]), 0)
    b = np.nanmean(np.vstack([g(old, tk) for tk in ("bi1", "bi2")]), 0)
    ex = lambda x: np.sqrt(np.maximum(x ** 2 - floor ** 2, 0.0))  # noqa: E731
    J = {"n": len(js), "paired": _boot_med(v - b, person, rng), "excess": {}, "by": {}}
    for tk in TK:
        J["excess"][tk] = _boot_med(ex(g(new, tk)), person, rng)
    for tk in ("bi1", "bi2"):
        J["excess"][tk] = _boot_med(ex(g(old, tk)), person, rng)
    L = [f"D-252: v3.1's frozen trunk under both heads against D-249's B+I, E1 (D-246) on {len(js)} recordings "
         f"({len(np.unique(person))} speakers) scored by both; PP seed and trunk means per recording (dB).",
         f"PP beyond the floor (median, 95 % over speakers): " + "; ".join(
             f"{tk} {J['excess'][tk][0]:.2f} [{J['excess'][tk][1]:.2f}, {J['excess'][tk][2]:.2f}]" for tk in (*TK, "bi1", "bi2")),
         f"Paired v3.1 - B+I (trunk means): {J['paired'][0]:+.2f} [{J['paired'][1]:+.2f}, {J['paired'][2]:+.2f}]", "",
         "By recorded sex and vowel (median paired v3.1 - B+I; median beyond the floor v3.1 / B+I):"]
    for s_ in np.unique(sex):
        for vw in np.unique(vow):
            m = (sex == s_) & (vow == vw)
            d = _boot_med((v - b)[m], person[m], rng)
            J["by"][f"{s_}_{vw}"] = {"paired": d, "excess_v31": float(np.nanmedian(ex(v)[m])),
                                     "excess_bi": float(np.nanmedian(ex(b)[m])), "n": int(m.sum())}
            L.append(f"  {s_} /{vw}/ (n {m.sum()}): {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]; "
                     f"{J['by'][f'{s_}_{vw}']['excess_v31']:.2f} / {J['by'][f'{s_}_{vw}']['excess_bi']:.2f}")
    p = REP / "pulse.json"
    pulse_ok = all(json.loads(p.read_text())[tk]["mean"]["passes"] for tk in TK) if p.exists() else None
    better = J["paired"][0] <= -THRESH and J["paired"][2] < 0
    worse = J["paired"][0] >= THRESH and J["paired"][1] > 0
    within = all(J["excess"][tk][0] <= BAR for tk in TK)
    verdict = "better" if better else "worse" if worse else "no clear difference"
    J["readings"] = {"pulse_bars": pulse_ok, "verdict": verdict, "e1_within_bar": within}
    L += ["", "Readings:",
          f"0. v3.1's KT pulse heads pass A3's bars on D-223's evaluation clips: {pulse_ok}",
          f"1. v3.1 against B+I (paired median <= -{THRESH} dB and interval below zero = better; >= +{THRESH} and above = worse): {verdict}",
          f"2. E1 on v3.1: PP beyond the floor at most {BAR} dB on both trunks: {within}"]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "d252.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    (REP / "d252.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"tract_features": tract_features, "tract_heads": tract_heads, "tract_synth": tract_synth, "link": link,
     "stage": stage, "pulse_head": pulse_head, "pulse_score": pulse_score, "pulse_report": pulse_report,
     "real_trunk": real_trunk, "real_feats": real_feats, "report": report}[cmd](*args)
