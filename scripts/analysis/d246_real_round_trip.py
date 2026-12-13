r"""D-246: does the area-function round trip re-render real sustained vowels? (E1's real-voice leg, dry run.)

Saarbrücken healthy-stratum dev speakers (D-238's clips and cached trunk and feature passes, D-239's polarity flip for
the pulse input). Tract: D-222's L+F head on the clip-mean trunk state. Pulse: D-247's chosen arm (its 80-epoch
checkpoints) if it chose one, else D-244 amendment 2's W1L, seeds 243 and 244, same trunk as the tract. f0: the trunk's
own track, refined every 50 ms (the scale in [0.98, 1.02] that maximises the recording's harmonic energy over 150 ms there),
used for the re-render and the scoring alike. Glottis: the nominal glottis for the predicted length. Misfit along the f0
phase over P.MEAS (D-241); the decision uses harmonics below 2.5 kHz (gain-matched over those), 2.5-5 kHz reported.

Arms per recording: PP (the measure); MP (training-mean pulse, predicted tract); PN (predicted pulse, neutral tract at
the predicted length); null (another speaker's estimates, same vowel and pitch level); PP_unflip (pulse from the
unflipped features); PP_eggf0 (f0 held at the EGG's mean); floor (the recording's first half against its second, on
the same scale). Open-quotient fit of the pulse against the EGG reported.

Commands: feas | score | report
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d220_tract_emulator as E  # noqa: E402
import d222_cascade_derived as Kd  # noqa: E402
import d223_area_pulse_probe as P  # noqa: E402
import d228_unnormalised_head as D8  # noqa: E402
import d238_prereg as S8  # noqa: E402
import d241_moving_tract as D41  # noqa: E402

CACHE = Path(os.environ.get("D246_CACHE", ROOT / "cache/d246"))
REP = Path(os.environ.get("D246_REP", ROOT / "reports/analysis/d246"))
SMOKE_N = int(os.environ["D246_SMOKE_N"]) if os.environ.get("D246_SMOKE_N") else None
WORKERS = int(os.environ.get("D246_WORKERS", 16))
TRUNKS = tuple(os.environ.get("D246_TRUNKS", "bi1,bi2").split(","))  # D-253 sets v3.1's
D238 = Path(os.environ.get("D246_D238", ROOT / "cache/d238"))  # the trunk and feature passes read
SEEDS = (243, 244)
NP = 256
BAR = 3.87
LO = 2500.0
HOP = 0.05
WIN = 0.15
SCALES = np.linspace(0.98, 1.02, 81)
THRESH = 0.3
N_BOOT = 2000
D247_REP = ROOT / "reports/analysis/d247/d247.json"


def _pulse_source():
    """D-247's choice if it made one, else W1L: (label, path pattern with {tk} and {seed})."""
    if os.environ.get("D246_PULSE"):  # D-253: an explicit checkpoint pattern
        return os.environ.get("D246_PULSE_LABEL", "D246_PULSE"), os.environ["D246_PULSE"]
    if D247_REP.exists():
        ch = json.loads(D247_REP.read_text())["readings"].get("choice")
        if ch:
            return f"D-247 {ch}", str(ROOT / "runs/d247/ckpt" / f"{{tk}}_{ch}_s{{seed}}_e080.pt")
    return "W1L", str(ROOT / "cache/d244/long_w1l" / "head_{tk}_W1L_LS1_s{seed}.pt")


def _rows():
    """D-238's file list, the rows kept (clip cut, trunk pass, all inputs finite)."""
    files = S8._files(S8.recordings())
    z = np.load(D238 / "trunk.npz")
    F = np.load(D238 / "feats_flip.npz")
    ok = z["keep"].copy()
    for tk in TRUNKS:
        ok &= np.all(np.isfinite(z[f"h_{tk}"]), 1)
        for k in ("rps", "pd", "st", "cc"):
            ok &= np.all(np.isfinite(F[f"{k}_{tk}"]), 1)
    rows = [int(j) for j in np.flatnonzero(ok)]
    return files, (rows[:SMOKE_N] if SMOKE_N else rows)


def _X(H, F, tk):
    return np.c_[H, F[f"rps_{tk}"], F[f"pd_{tk}"], F[f"st_{tk}"], F[f"cc_{tk}"]]


def _pulses(feats_path):
    """Per (tk, seed): 256-point cycles for every file row, from the chosen heads' saved weights."""
    import torch
    z = np.load(D238 / "trunk.npz")
    F = np.load(feats_path)
    _, pat = _pulse_source()
    out = {}
    for tk in TRUNKS:
        X = _X(z[f"h_{tk}"].astype(np.float64), F, tk)
        for s in SEEDS:
            ck = torch.load(pat.format(tk=tk, seed=s), weights_only=False)
            net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                      torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                      torch.nn.Linear(256, NP)).double()
            net.load_state_dict(ck["state"])
            net.eval()
            ok = np.all(np.isfinite(X), 1)
            with torch.no_grad():
                e = torch.nn.functional.softplus(net(torch.from_numpy(np.nan_to_num((np.where(ok[:, None], X, 0) - ck["mx"]) / ck["sx"])))).numpy()
            e[~ok] = np.nan
            out[(tk, s)] = D8._shape(e)
    return out


def _tracts():
    z = np.load(D238 / "trunk.npz")
    out = {}
    for tk in TRUNKS:
        hd = Kd._load_head(tk, "LF", "cpu")
        H = z[f"h_{tk}"].astype(np.float32)
        ok = np.all(np.isfinite(H), 1)
        rows = [None] * len(H)
        for j, p in zip(np.flatnonzero(ok), E._params(Kd._apply(*hd, H[ok], "cpu"))):
            rows[j] = p
        out[tk] = rows
    return out


def _f0_track(fr, n):
    fr = np.asarray(fr, float)
    good = np.isfinite(fr) & (fr > 0)
    fr = np.where(good, fr, np.nanmedian(fr[good]))
    t = (np.arange(len(fr)) + 0.5) * 0.01
    return np.interp(np.arange(n) / P.FS, t, fr)


def refine_f0(y, f0s):
    """The trunk's track scaled every HOP by the factor in SCALES that maximises the summed harmonic energy (harmonics
    below 5 kHz) over a WIN-long window centred there; factors interpolated between window centres. Chosen among
    hop/window variants on 120 recordings' floors before registration (scratchpad check; 50/150 ms was lowest)."""
    n = len(f0s)
    cen, fac = [], []
    for c in np.arange(WIN / 2, n / P.FS - WIN / 2 + 1e-9, HOP):
        t0, t1 = c - WIN / 2, c + WIN / 2
        e = [np.sum(10 ** (D41.harm_track(y, f0s * s, t0, t1)[0] / 10)) for s in SCALES]
        cen.append((t0 + t1) / 2)
        fac.append(SCALES[int(np.argmax(e))])
    if not cen:
        return f0s
    return f0s * np.interp(np.arange(n) / P.FS, cen, fac)


def _dmis(a, b, hs):
    """Gain-matched RMS dB over all harmonics, over those below LO (gain-matched there), and per band."""
    d = a - b
    out = {"all": float(np.sqrt(np.mean((d - d.mean()) ** 2)))}
    m = hs < LO
    dl = d[m] - d[m].mean()
    out["lo"] = float(np.sqrt(np.mean(dl ** 2))) if m.sum() >= 3 else np.nan
    dd = d - d.mean()
    for i, (lo, hi) in enumerate(P.BANDS):
        mm = (hs >= lo) & (hs < hi)
        out[f"b{i}"] = float(np.sqrt(np.mean(dd[mm] ** 2))) if mm.any() else np.nan
    return out


def misfit(y, yh, f0s):
    if not np.all(np.isfinite(yh)):
        return None
    a, hs = D41.harm_track(yh, f0s)
    b, _ = D41.harm_track(y, f0s)
    return _dmis(a, b, hs)


def floor_misfit(y, f0s):
    """The recording's first half of P.MEAS against its second half (harmonics 1..K in both, K the smaller count)."""
    mid = float(np.mean(P.MEAS))
    a, hs = D41.harm_track(y, f0s, P.MEAS[0], mid)
    b, _ = D41.harm_track(y, f0s, mid, P.MEAS[1])
    k = min(len(a), len(b))
    return _dmis(a[:k], b[:k], hs[:k])


def _one(args):
    j, f, null_j, tr, tr_null, pul, pul_unflip, pul_null, mean_cyc, f0fr, f0egg = args
    out = CACHE / "score" / f"{j:04d}.json"
    if out.exists():
        return
    from d202_resynth_source import nominal_glottis
    from voice_analyser_synth.synth import interactive as isrc
    a, person, sex, v, p = f
    c = S8.cut(a, v, p)
    n = int(P.FS)
    res = {"rec": a, "sex": sex, "vowel": v, "pitch": p}
    if c is None:
        res["error"] = "cut"
        out.write_text(json.dumps(res))
        return
    y = np.asarray(c[0], float)[:n]

    def mf(cyc, prm, f0s, neutral=False):
        try:
            g = nominal_glottis(float(prm["Ln"]))
            sh = D41._neutral(prm["Ln"]) if neutral else E._shape(prm)
            r = isrc.tract_responses(sh, P.FS, sub_scale=g.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
            area = (lambda ph: np.interp(ph * len(cyc), np.arange(len(cyc) + 1), np.r_[cyc, cyc[0]]))((np.cumsum(f0s) / P.FS) % 1.0)
            area = np.maximum(area, 0) / max(cyc.max(), 1e-12) * g.peak_area_cm2
            return misfit(y, P.rerender(area, r, g, n), f0s)
        except Exception:  # noqa: BLE001 - recorded as missing
            return None
    for tk in TRUNKS:
        f0s = refine_f0(y, _f0_track(f0fr[tk], n))
        if tk == TRUNKS[0]:
            res["floor"] = floor_misfit(y, f0s)
            res["f0_trunk"] = float(np.median(f0s))
        prm, prm_n = tr[tk], tr_null[tk]
        if prm is None:
            continue
        res[f"{tk}_MP"] = mf(mean_cyc, prm, f0s)
        for s in SEEDS:
            h = f"{tk}_s{s}"
            cyc = pul[(tk, s)]
            if cyc is None or not np.all(np.isfinite(cyc)):
                continue
            res[f"{h}_PP"] = mf(cyc, prm, f0s)
            res[f"{h}_PN"] = mf(cyc, prm, f0s, neutral=True)
            if pul_unflip[(tk, s)] is not None and np.all(np.isfinite(pul_unflip[(tk, s)])):
                res[f"{h}_PP_unflip"] = mf(pul_unflip[(tk, s)], prm, f0s)
            if np.isfinite(f0egg) and f0egg > 0:
                res[f"{h}_PP_eggf0"] = mf(cyc, prm, refine_f0(y, np.full(n, f0egg)))
            if prm_n is not None and pul_null[(tk, s)] is not None and np.all(np.isfinite(pul_null[(tk, s)])):
                res[f"{h}_null"] = mf(pul_null[(tk, s)], prm_n, f0s)
    out.write_text(json.dumps(res))


def _null_rows(files, rows):
    """Another speaker's row with the same vowel and pitch: the next kept speaker in order (cyclic)."""
    by = {}
    for j in rows:
        by.setdefault((files[j][3], files[j][4]), []).append(j)
    nul = {}
    for key, js in by.items():
        for k, j in enumerate(js):
            nul[j] = js[(k + 1) % len(js)] if len(js) > 1 else None
    return nul


def score():
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    files, rows = _rows()
    nul = _null_rows(files, rows)
    tr = _tracts()
    pul = _pulses(D238 / "feats_flip.npz")
    pun = _pulses(D238 / "feats.npz")
    z = np.load(D238 / "trunk.npz")
    Ff = np.load(D238 / "feats_flip.npz")
    Tt = dict(np.load(ROOT / "cache/d244/truth_train.npz"))
    mean_cyc = D8._shape(Tt["area"][np.all(np.isfinite(Tt["area"]), 1)].mean(0, keepdims=True))[0]
    keys = [(tk, s) for tk in TRUNKS for s in SEEDS]
    jobs = []
    for j in rows:
        if (CACHE / "score" / f"{j:04d}.json").exists():
            continue
        jn = nul.get(j)
        jobs.append((j, files[j], jn, {tk: tr[tk][j] for tk in TRUNKS}, {tk: (tr[tk][jn] if jn is not None else None) for tk in TRUNKS},
                     {k: pul[k][j] for k in keys}, {k: pun[k][j] for k in keys}, {k: (pul[k][jn] if jn is not None else None) for k in keys},
                     mean_cyc, {tk: z[f"f0_{tk}"][j] for tk in TRUNKS}, float(Ff["f0_egg"][j])))
    with ProcessPoolExecutor(WORKERS) as ex:
        list(ex.map(_one, jobs, chunksize=2))
    src, _ = _pulse_source()
    (CACHE / "pulse_source.txt").write_text(src)
    print(f"score: {len(jobs)} recordings; pulse heads {src}", flush=True)


def feas():
    """Before registration: (a) the floor on every kept recording (bi1's f0 track); (b) PP renders on 10 recordings
    are finite (values not printed); (c) the saved heads reproduce their cached synthetic estimates."""
    import torch
    import d243_a3_pulse_head as H
    files, rows = _rows()
    label, pat = _pulse_source()
    z = np.load(D238 / "trunk.npz")
    with ProcessPoolExecutor(WORKERS) as ex:
        R = [r for r in ex.map(_floor_one, [(files[j], z["f0_bi1"][j]) for j in rows], chunksize=4) if r is not None]
    for key in ("lo", "all", "b0", "b1", "b2"):
        fl = np.array([r[key] for r in R], float)
        print(f"(a) floor [{key}] over {np.isfinite(fl).sum()} recordings: median {np.nanmedian(fl):.2f}, q25 {np.nanquantile(fl, .25):.2f}, "
              f"q75 {np.nanquantile(fl, .75):.2f}, q90 {np.nanquantile(fl, .9):.2f} dB")
    global CACHE
    CACHE = ROOT / "scratchpad/d246_feas"
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    tr = _tracts()
    pul = _pulses(D238 / "feats_flip.npz")
    Tt = dict(np.load(ROOT / "cache/d244/truth_train.npz"))
    mean_cyc = D8._shape(Tt["area"][np.all(np.isfinite(Tt["area"]), 1)].mean(0, keepdims=True))[0]
    fin = 0
    for j in rows[:10]:
        _one((j, files[j], None, {tk: tr[tk][j] for tk in TRUNKS}, {tk: None for tk in TRUNKS},
              {k: pul[k][j] for k in pul}, {k: None for k in pul}, {k: None for k in pul}, mean_cyc,
              {tk: z[f"f0_{tk}"][j] for tk in TRUNKS}, np.nan))
        r = json.loads((CACHE / "score" / f"{j:04d}.json").read_text())
        fin += sum(1 for k, x in r.items() if k.endswith("_PP") and x is not None and np.isfinite(x["lo"]))
    print(f"(b) PP finite on {fin} of {10 * len(pul)} (recording, head) pairs; values not printed")
    worst = 0.0
    for tk in TRUNKS:
        for s in SEEDS:
            ck = torch.load(pat.format(tk=tk, seed=s), weights_only=False)
            net = torch.nn.Sequential(torch.nn.Linear(len(ck["mx"]), 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                      torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                      torch.nn.Linear(256, NP)).double()
            net.load_state_dict(ck["state"])
            net.eval()
            Xe = H._inputs(tk, "vibrato")
            okr = np.isfinite(Xe[:, 0])
            with torch.no_grad():
                e = torch.nn.functional.softplus(net(torch.from_numpy(np.nan_to_num((np.where(okr[:, None], Xe, 0) - ck["mx"]) / ck["sx"])))).numpy()
            cache_npz = Path(pat.format(tk=tk, seed=s)).with_suffix(".npz") if "cache/d244" in pat else None
            if cache_npz and cache_npz.exists():
                ref = np.load(cache_npz)["est_vibrato"]
                worst = max(worst, float(np.nanmax(np.abs(e[okr] - ref[okr]))))
    print(f"(c) heads {label}: reloaded weights vs cached synthetic estimates, max |diff| {worst:.2e}")


def _floor_one(args):
    f, fr = args
    c = S8.cut(f[0], f[3], f[4])
    if c is None:
        return None
    y = np.asarray(c[0], float)[:int(P.FS)]
    return floor_misfit(y, refine_f0(y, _f0_track(fr, int(P.FS))))


def _boot_med(d, persons, rng):
    up = np.unique(persons)
    idx = {p: np.flatnonzero(persons == p) for p in up}
    bs = []
    for _ in range(N_BOOT):
        pick = rng.choice(up, len(up))
        bs.append(np.nanmedian(np.concatenate([d[idx[p]] for p in pick])))
    return float(np.nanmedian(d)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def report():
    REP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(246)
    files, rows = _rows()
    S = [json.loads((CACHE / "score" / f"{j:04d}.json").read_text()) for j in rows]
    S = [s for s in S if "error" not in s]
    src = (CACHE / "pulse_source.txt").read_text() if (CACHE / "pulse_source.txt").exists() else "?"
    person = np.array([s["rec"] for s in S])  # one recording session per person (D-238's list)
    sex, vow, pit = (np.array([s[k] for s in S]) for k in ("sex", "vowel", "pitch"))

    def col(k, sub="lo"):
        return np.array([s[k][sub] if isinstance(s.get(k), dict) and s[k].get(sub) is not None else np.nan for s in S], float)
    floor = col("floor")
    floor_all = col("floor", "all")
    J = {"n": len(S), "pulse_heads": src, "groups": {}, "readings": {}}
    L = [f"D-246: E1's real-voice leg (dry run) - Saarbrücken healthy dev sustained vowels, {len(S)} recordings, "
         f"{len(np.unique(person))} speakers; pulse heads: {src}; median misfit (dB) along the refined f0 phase over P.MEAS, "
         f"harmonics below {LO / 1000:.1f} kHz (gain-matched there) unless marked.",
         f"Repeatability floor (first half against second half): median {np.nanmedian(floor):.2f} (q25 {np.nanquantile(floor, .25):.2f}, "
         f"q75 {np.nanquantile(floor, .75):.2f}); all harmonics below 5 kHz {np.nanmedian(floor_all):.2f}", ""]
    for tk in TRUNKS:
        g = {}
        for arm in ("PP", "PN", "null", "PP_unflip", "PP_eggf0"):
            g[arm] = np.nanmean(np.vstack([col(f"{tk}_s{s}_{arm}") for s in SEEDS]), 0)
        g["MP"] = col(f"{tk}_MP")
        G = {k: float(np.nanmedian(x)) for k, x in g.items()}
        d_mp = _boot_med(g["PP"] - g["MP"], person, rng)
        d_pn = _boot_med(g["PP"] - g["PN"], person, rng)
        ex = np.sqrt(np.maximum(g["PP"] ** 2 - floor ** 2, 0.0))
        d_fl = _boot_med(ex, person, rng)
        pp_all = np.nanmean(np.vstack([col(f"{tk}_s{s}_PP", "all") for s in SEEDS]), 0)
        pp_b = {b: float(np.nanmedian(np.nanmean(np.vstack([col(f"{tk}_s{s}_PP", b) for s in SEEDS]), 0))) for b in ("b0", "b1", "b2")}
        G.update({"PP-MP": d_mp, "PP-PN": d_pn, "PP_excess_over_floor": d_fl, "PP_all": float(np.nanmedian(pp_all)), "PP_bands": pp_b,
                  "MP_all": float(np.nanmedian(col(f"{tk}_MP", "all")))})
        br = {}
        for lab, arr in (("vowel", vow), ("pitch", pit), ("sex", sex)):
            br[lab] = {str(u): float(np.nanmedian(g["PP"][arr == u])) for u in np.unique(arr)}
        G["breakdown"] = br
        J["groups"][tk] = G
        L.append(f"{tk} (seed means per recording): PP {G['PP']:.2f}; MP {G['MP']:.2f}; PN {G['PN']:.2f}; null {G['null']:.2f}; "
                 f"PP unflipped {G['PP_unflip']:.2f}; PP at the EGG's mean f0 {G['PP_eggf0']:.2f}")
        L.append(f"   PP - MP {d_mp[0]:+.2f} [{d_mp[1]:+.2f}, {d_mp[2]:+.2f}]; PP - PN {d_pn[0]:+.2f} [{d_pn[1]:+.2f}, {d_pn[2]:+.2f}] "
                 f"(paired by recording, 95 % over speakers); PP beyond the floor, sqrt(PP^2 - floor^2), {d_fl[0]:.2f} [{d_fl[1]:.2f}, {d_fl[2]:.2f}]")
        L.append(f"   all harmonics below 5 kHz: PP {G['PP_all']:.2f}, MP {G['MP_all']:.2f}; PP by band 0-1 / 1-2.5 / 2.5-5 kHz "
                 + " / ".join(f"{pp_b[b]:.2f}" for b in ("b0", "b1", "b2")))
        L.append("   PP by vowel " + ", ".join(f"{k} {x:.2f}" for k, x in br["vowel"].items()) + "; by pitch "
                 + ", ".join(f"{k} {x:.2f}" for k, x in br["pitch"].items()) + "; by recorded sex "
                 + ", ".join(f"{k} {x:.2f}" for k, x in br["sex"].items()))
    # open quotient against the EGG (reported)
    try:
        import d225_hb_pulse_head as R
        F = np.load(D238 / "feats_flip.npz")
        pul = _pulses(D238 / "feats_flip.npz")
        oq_egg = F["oq_egg"][rows]
        L.append("")
        for tk in TRUNKS:
            oq = np.nanmean(np.vstack([R.oq128(pul[(tk, s)][rows]) for s in SEEDS]), 0)
            m = np.isfinite(oq) & np.isfinite(oq_egg)
            from scipy.stats import spearmanr
            r = float(spearmanr(oq[m], oq_egg[m]).statistic)
            J["groups"][tk]["oq_rho_egg"] = r
            L.append(f"{tk}: pulse open quotient against the EGG's, Spearman {r:.2f} (n {m.sum()}; reported)")
    except Exception as e:  # noqa: BLE001
        L.append(f"open quotient against the EGG: not computed ({e!r})")
    L += ["", "Readings (both trunks):"]
    beats = all(J["groups"][tk]["PP-MP"][0] <= -THRESH and J["groups"][tk]["PP-MP"][2] < 0 and J["groups"][tk]["PP-PN"][0] <= -THRESH
                and J["groups"][tk]["PP-PN"][2] < 0 for tk in TRUNKS)
    close = all(J["groups"][tk]["PP_excess_over_floor"][0] <= BAR for tk in TRUNKS)
    J["readings"] = {"explains": beats, "within_bar_of_floor": close,
                     "verdict": "works on real sustained vowels" if beats and close else "transfers partly" if beats else "does not transfer yet"}
    L.append(f"1. The estimates explain the voice (PP beats MP and PN by >= {THRESH} dB, intervals excluding zero): {beats}")
    L.append(f"2. PP beyond the repeatability floor (in quadrature, median) at most {BAR} dB: {close}")
    L.append(f"Verdict: the round trip {J['readings']['verdict']}")
    (REP / "d246.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "d246.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    {"feas": feas, "score": score, "report": report}[sys.argv[1]]()
