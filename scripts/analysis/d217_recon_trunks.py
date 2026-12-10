"""D-217: would M4's reconstruction loss work better on B's trunk (D-211) than on 5b's?

Part A (the cost): D-123's check, base candidate only (D-109's loss), at the branch points d040_5b_s{1,2}/ckpt_016000.pt
and d211_b_s{1,2}/ckpt_016000.pt, packed together (same crops, targets and frames); D-123's functions unchanged.
Part B (the benefit): on D-152's VocalSet frames, D-109's loss along the path from each trunk's reading to Praat's F1-F4 /
B1-B4 (F only, own bandwidths held; and F and B together), at d040_5b_s{1,2}_b20k and d211_b_s{1,2}_b20k.

    VA_DEVICE=cuda python scripts/analysis/d217_recon_trunks.py checks   -> stdout (mechanics: D-123's code checks with each trunk)
    VA_DEVICE=cuda python scripts/analysis/d217_recon_trunks.py scan     -> cache/d217/scan.npz, scan_checks.json
    python scripts/analysis/d217_recon_trunks.py path_check              -> stdout (mechanics: path code and Praat F4 / B2-B4, one file)
    python scripts/analysis/d217_recon_trunks.py path                    -> cache/d217/path_<model>.npz
    python scripts/analysis/d217_recon_trunks.py report                  -> reports/analysis/d217/d217.{txt,json}
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from math import gcd
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache/d217"
REP = ROOT / "reports/analysis/d217"
FAM = {"5b": {1: "d040_5b_s1", 2: "d040_5b_s2"}, "B": {1: "d211_b_s1", 2: "d211_b_s2"}}
KEY = {"5b": {1: 1, 2: 2}, "B": {1: 11, 2: 12}}  # pack keys (D-123's functions take a seed key)
FINAL = {"5b": {1: "d040_5b_s1_b20k", 2: "d040_5b_s2_b20k"}, "B": {1: "d211_b_s1_b20k", 2: "d211_b_s2_b20k"}}
T_PATH = np.linspace(0.0, 1.0, 11)
DROP_DB, BARRIER_DB = 1.0, 0.5
MIN_JOINT = 200
N_BOOT_FILES, PT_BOOT = 1000, 2000
FS = 16000


def _mod(name, path):
    sys.path.insert(0, str(ROOT / "scripts/analysis"))
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m  # so process-pool workers can unpickle its functions
    spec.loader.exec_module(m)
    return m


def d123():
    m = _mod("d123_check", "scripts/analysis/d123_check.py")
    m.CANDS = ("base",)
    return m


def _view(P, key):
    """a pack whose seed 1 is the given key (for D-123's code checks, which read seed 1)"""
    v = dict(P)
    v["F"], v["B"] = {1: P["F"][key]}, {1: P["B"][key]}
    return v


def _setup():
    import torch

    from vocal_analysis.features.vqt import TorchVQT
    from vocal_analysis.models.infer import load_teacher
    from vocal_analysis.train import reconstruction as R

    D = d123()
    dev = torch.device(os.environ.get("VA_DEVICE", "cpu"))
    vq = TorchVQT(dev)
    lf = R.lf_source_db(torch.tensor(R.RD_SEARCH, dtype=torch.float32, device=dev), D.K)
    models = {KEY[f][s]: load_teacher(str(ROOT / f"runs/{FAM[f][s]}/ckpt_016000.pt"), dev)[0].eval() for f in FAM for s in (1, 2)}
    return D, R, dev, vq, lf, models


def cmd_checks() -> None:
    D, R, dev, vq, lf, models = _setup()
    P = D.store_pack("cache/recon/vocalset", models, vq, dev)
    for f in FAM:
        out = {}
        D.code_checks(R, lf, _view(P, KEY[f][1]), dev, out)
        for k, (v, ok) in out.items():
            print(f"{f}: {k}: {v:.3g} -> {'ok' if ok else 'FAILS'}", flush=True)


def cmd_scan() -> None:
    D, R, dev, vq, lf, models = _setup()
    log = lambda *a: print(*a, file=sys.stderr, flush=True)  # noqa: E731
    PACKS = {"VocalSet": D.store_pack("cache/recon/vocalset", models, vq, dev)}
    checks = {}
    for f in FAM:
        out = {}
        D.code_checks(R, lf, _view(PACKS["VocalSet"], KEY[f][1]), dev, out)
        checks[f] = {k: [float(v), bool(ok)] for k, (v, ok) in out.items()}
    log("code checks", checks)
    PACKS["Zeroth-Korean"] = D.store_pack("cache/recon/zeroth", models, vq, dev)
    PACKS[D.SYNTH] = D.synth_pack(models, vq, dev)
    PACKS[D.PTDB] = D.ptdb_pack(models, vq, dev)
    log("packs ready")
    del models
    arrays = {}
    for name, P in PACKS.items():
        n_cells = 2 * D.N_CELL if name == D.PTDB else D.N_CELL
        for f in FAM:
            for s in (1, 2):
                k = KEY[f][s]
                S, cnt = D.scan_pack(R, lf, P, k, dev, ("base",), n_cells)
                arrays[f"{name}|{f}|{s}|S"], arrays[f"{name}|{f}|{s}|cnt"] = S["base"], cnt["base"]
                arrays[f"{name}|{f}|{s}|cells"] = D.frame_cells(P, k)
                log(f"{name} {f} seed {s} scanned")
        arrays[f"{name}|rec_spk"] = np.array([str(x) for x in P["rec_spk"]])
        arrays[f"{name}|n_rec"] = np.array(P["n_rec"])
    P = PACKS[D.PTDB]
    for f in FAM:
        for s in (1, 2):
            arrays[f"ptdb|{f}|{s}|F1"] = P["F"][KEY[f][s]][:, 0]
    for k in ("cp", "sex", "spk", "score", "f0", "rec"):
        arrays[f"ptdb|{k}"] = np.asarray(P[k]).astype(str) if k in ("sex", "spk") else np.asarray(P[k])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / "scan.npz", c_grid=D.C_GRID, **arrays)
    (CACHE / "scan_checks.json").write_text(json.dumps(checks, indent=1))
    log("saved")


# ------------------------------------------------------------------------------------------------------- Part B
def _units():
    """D-153's units (D-152's primary block), with each unit's frame f0 from D-152's cache"""
    d153 = _mod("d153_vocalset_arms", "scripts/analysis/d153_vocalset_arms.py")
    units = d153._units()
    f0s = {}
    for p in sorted(d153.D152.glob("male*.npz")):
        z = np.load(p)
        fid, f0 = z["fid"], z["f0"]
        for u in range(len(json.loads(str(z["meta"])))):
            f0s[(p.stem, u)] = f0[fid == u]
    # D-153's units carry the singer and meta; recover each unit's file index by its order within the singer
    for u in units:
        metas = json.loads(str(np.load(d153.D152 / f"{u['singer']}.npz")["meta"]))
        j = metas.index(u["meta"])
        u["f0_file"] = f0s[(u["singer"], j)]
    return units


def _audio(u):
    import soundfile as sf
    from scipy.signal import resample_poly

    y, sr = sf.read(ROOT / "data/vocalset" / u["meta"]["path"], dtype="float64", always_2d=True)
    g = gcd(sr, FS)
    return resample_poly(y.mean(1), FS // g, sr // g)


def _praat4(y, n):
    import parselmouth

    fm = parselmouth.Sound(y.astype(np.float64), FS).to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5000.0)
    ts = np.arange(n) * 0.01
    F = np.array([[fm.get_value_at_time(k, t) for k in (1, 2, 3, 4)] for t in ts], float)
    B = np.array([[fm.get_bandwidth_at_time(k, t) for k in (1, 2, 3, 4)] for t in ts], float)
    return F, B


def _targets(y, f0_file, idx):
    from vocal_analysis.train.reconstruction import harmonic_targets

    n = len(f0_file)
    sel = np.zeros(n, bool)
    sel[idx] = np.isfinite(f0_file[idx]) & (f0_file[idx] > 0)
    amp, ok = harmonic_targets(y, np.where(sel, f0_file, np.nan), sel, snr_min_db=10.0)
    return amp[idx], ok[idx], np.where(sel, f0_file, 100.0)[idx], sel[idx]


def _losses(R, F_path, B_path, db, ok, f0, mask):
    """F_path, B_path (n_t, T, 4) -> per-frame D-109 loss (n_t, T)"""
    import torch

    nt = F_path.shape[0]
    t = lambda a, dt=torch.float32: torch.from_numpy(np.ascontiguousarray(a)).to(dt)  # noqa: E731
    lab = {"db": t(np.broadcast_to(db, (nt, *db.shape))), "ok": t(np.broadcast_to(ok, (nt, *ok.shape)), torch.bool),
           "f0": t(np.broadcast_to(f0, (nt, *f0.shape))), "mask": t(np.broadcast_to(mask, (nt, *mask.shape)), torch.bool)}
    with torch.no_grad():
        return R.recon_loss_fb(t(F_path), t(B_path), lab, fmax=4000.0, hpc=True, per_frame=True).numpy()


def _path(Fr, Br, Fp, Bp, move_b):
    lt = T_PATH[:, None, None]
    F = np.exp((1 - lt) * np.log(Fr)[None] + lt * np.log(Fp)[None])
    B = np.exp((1 - lt) * np.log(Br)[None] + lt * np.log(Bp)[None]) if move_b else np.broadcast_to(Br, F.shape).copy()
    return F, B


def _frame_stats(L):
    """L (n_t, T) -> (start, end, barrier = max over t of L(t) - L(0), has_path)"""
    start, end = L[0], L[-1]
    barrier = np.nanmax(L - start[None], 0)
    return start, end, barrier, (end <= start - DROP_DB) & (barrier <= BARRIER_DB)


def cmd_path_check() -> None:
    """mechanics: Praat F4 / B2-B4 finite on the first unit; a target rendered from Praat's own F and B puts the path's
    minimum at t = 1 (F and B moving)."""
    import torch

    from vocal_analysis.train import reconstruction as R

    u = _units()[0]
    y = _audio(u)
    n = len(u["f0_file"])
    Fp, Bp = _praat4(y, n)
    Fp, Bp = Fp[u["idx"]], Bp[u["idx"]]
    print(f"Praat on unit 0 ({len(u['idx'])} frames): finite F1-F4 {np.mean(np.isfinite(Fp), 0).round(2)}, B1-B4 {np.mean(np.isfinite(Bp), 0).round(2)}")
    db, ok, f0, mask = _targets(y, u["f0_file"], u["idx"])
    good = mask & np.all(np.isfinite(Fp), 1) & np.all(np.isfinite(Bp), 1)
    Fp, Bp, db, ok, f0, mask = Fp[good], Bp[good], db[good], ok[good], f0[good], mask[good]
    K = db.shape[1]
    tf = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float()  # noqa: E731
    f = tf(f0)[:, None] * torch.arange(1, K + 1).float()
    okk = tf(ok).bool() & (f <= 4000.0)
    uf, ub = R.upper_poles(tf(Fp[:, 3]), tf(f0))
    with torch.no_grad():
        rend = R.render_db(torch.where(okk, f, torch.full_like(f, 1000.0)), torch.cat([tf(Fp), uf], -1), torch.cat([tf(Bp), ub], -1), None, None, False)
        tgt = (rend + R.lf_source_db(torch.full_like(tf(f0), 1.0), K)).numpy()
    tgt = np.where(okk.numpy(), tgt, 0.0)
    Fr, Br = Fp * 1.25, Bp * 0.6  # a made-up reading away from the reference
    F, B = _path(Fr, Br, Fp, Bp, True)
    L = _losses(R, F, B, tgt, okk.numpy(), f0, mask)
    k = np.all(np.isfinite(L), 0)
    argmin = np.argmin(L[:, k], 0)
    print(f"self-rendered target, {k.sum()} frames: median loss at t=0 {np.median(L[0, k]):.2f}, at t=1 {np.median(L[-1, k]):.3f}; "
          f"share of frames whose minimum is at t=1: {np.mean(argmin == len(T_PATH) - 1):.2f} -> {'ok' if np.mean(argmin == len(T_PATH) - 1) >= 0.95 else 'FAILS'}")


def cmd_path() -> None:
    import torch

    from vocal_analysis.models.infer import analyse, load_teacher
    from vocal_analysis.synth import tract
    from vocal_analysis.train import reconstruction as R

    torch.set_num_threads(6)
    dev = torch.device("cpu")
    units = _units()
    CACHE.mkdir(parents=True, exist_ok=True)
    pr = CACHE / "praat4.npz"
    if not pr.exists():
        acc = {}
        for i, u in enumerate(units):
            Fp, Bp = _praat4(_audio(u), len(u["f0_file"]))
            acc[f"{i}|F"], acc[f"{i}|B"] = Fp[u["idx"]], Bp[u["idx"]]
        np.savez_compressed(pr, **acc)
        print("praat done", flush=True)
    PR = np.load(pr)
    for f in FINAL:
        for s in (1, 2):
            m = FINAL[f][s]
            out = CACHE / f"path_{m}.npz"
            if out.exists():
                continue
            md = load_teacher(str(ROOT / f"runs/{m}/ckpt_last.pt"), dev)[0]
            rows = {k: [] for k in ("file_idx", "fail", "start", "end_f", "bar_f", "path_f", "end_full", "bar_full", "path_full", "praat", "praat_hm")}
            for i, u in enumerate(units):
                y = _audio(u)
                r = analyse(md, y.astype(np.float32), dev)
                Fr, Br = r["formants"][u["idx"], :4].astype(float), r["bandwidths"][u["idx"], :4].astype(float)
                Fp, Bp = PR[f"{i}|F"], PR[f"{i}|B"]
                db, ok, f0, mask = _targets(y, u["f0_file"], u["idx"])
                good = mask & np.all(np.isfinite(np.c_[Fr, Br, Fp, Bp]), 1) & np.all(np.c_[Fr, Br, Fp, Bp] > 0, 1)
                if not good.any():
                    continue
                Fr, Br, Fp, Bp, db, ok, f0, mask = (a[good] for a in (Fr, Br, Fp, Bp, db, ok, f0, mask))
                with np.errstate(invalid="ignore", divide="ignore"):
                    P3 = u["P"][good]  # D-152's Praat F1-F3: the failure definition, as D-153
                    fail = np.abs(np.log(Fr[:, 1] / P3[:, 2])) < np.abs(np.log(Fr[:, 1] / P3[:, 1]))
                Lf = _losses(R, *_path(Fr, Br, Fp, Bp, False), db, ok, f0, mask)
                Lb = _losses(R, *_path(Fr, Br, Fp, Bp, True), db, ok, f0, mask)
                hm = np.stack([tract.bandwidth_prior(Fp[:, k], f0) for k in range(4)], 1)
                Lhm = _losses(R, Fp[None], hm[None], db, ok, f0, mask)[0]
                st, ef, bf, pf = _frame_stats(Lf)
                _, eb, bb, pb = _frame_stats(Lb)
                keep = np.isfinite(st) & np.all(np.isfinite(Lf), 0) & np.all(np.isfinite(Lb), 0) & np.isfinite(Lhm)
                for k, v in (("file_idx", np.full(len(st), i)), ("fail", fail), ("start", st), ("end_f", ef), ("bar_f", bf), ("path_f", pf),
                             ("end_full", eb), ("bar_full", bb), ("path_full", pb), ("praat", eb), ("praat_hm", Lhm)):
                    rows[k].append(v[keep])
            np.savez_compressed(out, **{k: np.concatenate(v) for k, v in rows.items()})
            print(m, "done", flush=True)


# ------------------------------------------------------------------------------------------------------- report
def _scan_report(lines, js):
    D = d123()
    z = np.load(CACHE / "scan.npz")
    rng = np.random.default_rng(5217)
    names = ("VocalSet", "Zeroth-Korean", D.SYNTH, D.PTDB)

    def RES(name, f):
        return {s: ({"base": z[f"{name}|{f}|{s}|S"]}, {"base": z[f"{name}|{f}|{s}|cnt"]}) for s in (1, 2)}

    def picks(name, n):
        nrec = int(z[f"{name}|n_rec"])
        if name != D.PTDB:
            return [rng.integers(0, nrec, nrec) for _ in range(n)]
        rs = z[f"{name}|rec_spk"]
        spks = sorted(set(rs))
        by = {s: np.nonzero(rs == s)[0] for s in spks}
        return [np.concatenate([by[spks[i]] for i in rng.integers(0, len(spks), len(spks))]) for _ in range(n)]

    def cell_name(X):
        sx = "" if X < D.N_CELL else "men, "
        X = X % D.N_CELL
        return f"{sx}{D.F1_NAMES[X // len(D.H_NAMES)]}, F1/f0 {D.H_NAMES[X % len(D.H_NAMES)]}"

    TAB = {}
    lines.append("PART A: D-123's base scan (D-109's loss), branch points (step 16000); c = the preferred F1 shift (cents), seed means")
    for name in names:
        n_cells = 2 * D.N_CELL if name == D.PTDB else D.N_CELL
        pk = picks(name, 2000 if name == D.PTDB else 500)
        lines.append(f"== {name}")
        for f in FAM:
            res = RES(name, f)
            TAB[name, f] = {}
            for X in range(n_cells):
                c, cv, nn = D.cell_stats(res, "base", X)
                if min(nn) <= 0:
                    continue
                floor = D.PT_MIN_FRAMES if name == D.PTDB else D.MIN_FRAMES
                rd = min(nn) >= floor
                if rd and name == D.PTDB:
                    rs = z[f"{name}|rec_spk"]
                    rd = len({rs[r] for r in range(len(rs)) if any(res[s][1]["base"][X][r] > 0 for s in (1, 2))}) >= D.PT_MIN_SPK
                bs = [D.cell_stats(res, "base", X, p)[0] for p in pk] if rd else []
                lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
                TAB[name, f][X] = dict(c=c, lo=lo, hi=hi, n=float(np.mean(nn)), readable=rd)
            tot = D.cell_stats(res, "base", n_cells)
            TAB[name, f]["all"] = dict(c=tot[0])
        cells = sorted({X for f in FAM for X in TAB[name, f] if X != "all"})
        for X in cells:
            row = f"  {cell_name(X):34s}"
            for f in FAM:
                t = TAB[name, f].get(X)
                row += f"  {f:2s} " + (f"{t['c']:+5.0f} [{t['lo']:+5.0f}, {t['hi']:+5.0f}]{'*' if t['readable'] else ' '} n {int(t['n']):5d}" if t else f"{'-':>30s}")
            lines.append(row)
        lines.append("  all cell frames shifted together: " + "; ".join(f"{f} c {TAB[name, f]['all']['c']:+.0f}" for f in FAM))
        lines.append("")
    js["scan"] = {f"{n}|{f}": {str(k): v for k, v in TAB[n, f].items()} for (n, f) in TAB}
    # A3: criterion 1's jump
    lines.append("A3, D-123's criterion 1 on the stores: J = c(2-2.5) - c(1.5-2) per F1 band (both cells readable)")
    for f in FAM:
        parts = []
        for name in ("VocalSet", "Zeroth-Korean"):
            for fb in range(len(D.F1_NAMES)):
                a, b = TAB[name, f].get(fb * 5 + 1), TAB[name, f].get(fb * 5 + 2)
                if a and b and a["readable"] and b["readable"]:
                    parts.append(f"{name} {D.F1_NAMES[fb]} {b['c'] - a['c']:+.0f}")
        lines.append(f"  {f}: " + "; ".join(parts))
    lines.append("")
    # A2 and A1 on PTDB-TUG women
    cp, sex, spk, score = z["ptdb|cp"], z["ptdb|sex"], z["ptdb|spk"], z["ptdb|score"].astype(bool)
    women = sex == "F"
    spks = sorted(set(spk[women & score]))
    lines.append("A2, D-123's criterion 3 on PTDB-TUG dev women: E = the trunk's F1 minus the closed phase (cents; median, seed mean) "
                 "[speaker bootstrap]; ok where c is opposite in sign to E when E's interval excludes 0, else |c| <= 25 c")
    A2 = {}
    for f in FAM:
        cells = {s: z[f"{D.PTDB}|{f}|{s}|cells"] for s in (1, 2)}
        F1 = {s: z[f"ptdb|{f}|{s}|F1"] for s in (1, 2)}
        parts, n_ok, n_read = [], 0, 0
        for X in range(D.N_CELL):
            t = TAB[D.PTDB, f].get(X)
            if not t or not t["readable"]:
                continue

            # each speaker's errors in this cell, gathered once (a draw selects speakers as a set, as np.isin did)
            per = {s: _by_speaker(spk, women & (cells[s] == X) & np.isfinite(cp), 1200 * np.log2(F1[s] / cp)) for s in (1, 2)}

            def e_of(draw, per=per):
                v = []
                for s in (1, 2):
                    x = _gather(per[s], draw)
                    if not len(x):
                        return np.nan
                    v.append(np.median(x))
                return float(np.mean(v))
            e = e_of(spks)
            if not np.isfinite(e):
                continue
            bs = [e_of([spks[i] for i in rng.integers(0, len(spks), len(spks))]) for _ in range(PT_BOOT)]
            elo, ehi = np.nanpercentile(bs, [2.5, 97.5])
            ok = (np.sign(t["c"]) == -np.sign(e) and t["c"] != 0) if (elo > 0 or ehi < 0) else abs(t["c"]) <= 25.0
            n_read += 1
            n_ok += ok
            parts.append(f"{cell_name(X)}: E {e:+.0f} [{elo:+.0f}, {ehi:+.0f}], c {t['c']:+.0f} {'ok' if ok else 'no'}")
        A2[f] = (n_ok, n_read)
        lines.append(f"  {f} ({n_ok} of {n_read} readable cells ok): " + "; ".join(parts))
    lines.append("")
    # A1: the women's common shift
    rs = z[f"{D.PTDB}|rec_spk"]
    wrec = np.array([r[0] == "F" for r in rs])

    # per recording, the women's cells summed once; a draw's total is then a sum over its recordings (repeats counted)
    S_rec = {(f, s): z[f"{D.PTDB}|{f}|{s}|S"][:D.N_CELL].sum(0) for f in FAM for s in (1, 2)}
    n_rec = {(f, s): z[f"{D.PTDB}|{f}|{s}|cnt"][:D.N_CELL].sum(0) for f in FAM for s in (1, 2)}

    def cw(f, s, recs):
        return D.cstar_curv(S_rec[f, s][recs].sum(0), n_rec[f, s][recs].sum())[0]

    E_spk = {}
    for f in FAM:
        for s in (1, 2):
            cells = z[f"{D.PTDB}|{f}|{s}|cells"]
            E_spk[f, s] = _by_speaker(spk, women & (cells >= 0) & (cells < D.N_CELL) & np.isfinite(cp),
                                      1200 * np.log2(z[f"ptdb|{f}|{s}|F1"] / cp))

    def ew(f, s, draw):
        return float(np.median(_gather(E_spk[f, s], draw)))

    wr = np.nonzero(wrec)[0]
    wspk = sorted(set(rs[wr]))
    by = {s_: np.nonzero(rs == s_)[0] for s_ in wspk}
    draws = [[wspk[i] for i in rng.integers(0, len(wspk), len(wspk))] for _ in range(PT_BOOT)]
    A1 = {}
    for f in FAM:
        each = [cw(f, s, wr) for s in (1, 2)]
        A1[f] = dict(c=float(np.mean(each)), each=each, E=float(np.mean([ew(f, s, wspk) for s in (1, 2)])),
                     E_each=[ew(f, s, wspk) for s in (1, 2)],
                     boot=[float(np.mean([cw(f, s, np.concatenate([by[d] for d in dr])) for s in (1, 2)])) for dr in draws])
    diff = np.array(A1["B"]["boot"]) - np.array(A1["5b"]["boot"])
    lo, hi = np.percentile(diff, [2.5, 97.5])
    d = A1["B"]["c"] - A1["5b"]["c"]
    beyond = min(A1["B"]["each"]) > max(A1["5b"]["each"]) if d > 0 else max(A1["B"]["each"]) < min(A1["5b"]["each"])
    readA = "PUSHES MORE ON B" if (d > 0 and lo > 0 and beyond) else "PUSHES LESS ON B" if (d < 0 and hi < 0 and beyond) else "ALIKE"
    lines.append(f"A1 (primary), PTDB-TUG dev women ({len(wspk)} speakers): the loss's preferred common F1 shift c_w (cents) and the "
                 "trunk's own signed error E_w against the closed phase (cents)")
    for f in FAM:
        lo_, hi_ = np.percentile(A1[f]["boot"], [2.5, 97.5])
        lines.append(f"  {f:2s} c_w {A1[f]['c']:+6.1f} [{lo_:+.1f}, {hi_:+.1f}] (seeds {A1[f]['each'][0]:+.1f}, {A1[f]['each'][1]:+.1f}); "
                     f"E_w {A1[f]['E']:+.1f} (seeds {A1[f]['E_each'][0]:+.1f}, {A1[f]['E_each'][1]:+.1f})")
    lines.append(f"  B minus 5b: c_w {d:+.1f} [{lo:+.1f}, {hi:+.1f}]; seeds beyond: {beyond} -> Reading A: {readA}")
    lines.append("")
    js["A1"] = {f: {k: v for k, v in A1[f].items() if k != "boot"} for f in FAM}
    js["A1"]["diff"] = dict(d=d, ci=[float(lo), float(hi)], beyond=bool(beyond), reading=readA)
    js["A2"] = {f: list(map(int, A2[f])) for f in FAM}
    return readA


def _path_report(lines, js):
    rng = np.random.default_rng(5218)
    lines.append("PART B: D-109's loss along the path from each trunk's reading to Praat (F1-F4, B1-B4) on D-152's VocalSet frames "
                 f"(final checkpoints); a frame has a path if the end is >= {DROP_DB:g} dB below the start and the path never rises "
                 f"> {BARRIER_DB:g} dB above it")
    Z = {f: {s: dict(np.load(CACHE / f"path_{FINAL[f][s]}.npz")) for s in (1, 2)} for f in FINAL}
    verdict = {}
    for s in (1, 2):
        a, b = Z["5b"][s], Z["B"][s]
        # frames are the same per file only if both trunks kept them: align by (file, order within file) via start of the shared set
        lines.append(f" seed {s}: failing frames 5b {int(a['fail'].sum())} of {len(a['fail'])}, B {int(b['fail'].sum())} of {len(b['fail'])}")
        files = np.union1d(np.unique(a["file_idx"]), np.unique(b["file_idx"]))
        joint = _joint(a, b)
        unpaired = joint is None or joint[0].sum() < MIN_JOINT
        if unpaired:
            lines.append(f"  fewer than {MIN_JOINT} frames fail on both trunks: read on each trunk's own failing frames (unpaired)")
        res = {}
        for f, z in (("5b", a), ("B", b)):
            sel = z["fail"] if unpaired else joint[0 if f == "5b" else 1]
            fl = z["file_idx"][sel]

            def share(key, draw, z=z, sel=sel, fl=fl):
                m = np.isin(fl, draw)
                return float(np.mean(z[key][sel][m])) if m.any() else np.nan
            res[f] = {k: share(k, files) for k in ("path_f", "path_full")}
            res[f]["n"] = int(sel.sum())
            ex = z["start"][sel] - z["praat"][sel]
            exh = z["start"][sel] - z["praat_hm"][sel]
            res[f]["excess_praat"] = _file_mean_median(ex, fl)
            res[f]["excess_hm"] = _file_mean_median(exh, fl)
            res[f]["praat_lower"] = float(np.mean(z["praat"][sel] < z["start"][sel]))
            res[f]["hm_lower"] = float(np.mean(z["praat_hm"][sel] < z["start"][sel]))
            okf = ~z["fail"]
            res[f]["ok_excess_praat"] = _file_mean_median(z["start"][okf] - z["praat"][okf], z["file_idx"][okf])
        # per file, the failing frames' path count and frame count, once; a draw's share is then total paths / total frames
        tot = {}
        for f, z in (("5b", a), ("B", b)):
            sel = z["fail"] if unpaired else joint[0 if f == "5b" else 1]
            fl = z["file_idx"][sel]
            pos = np.searchsorted(files, fl)
            tot[f] = (np.bincount(pos, z["path_f"][sel].astype(float), len(files)), np.bincount(pos, None, len(files)).astype(float))
        boots = []
        for _ in range(N_BOOT_FILES):
            ix = rng.integers(0, len(files), len(files))
            vals = []
            for f in ("5b", "B"):
                k, n = tot[f][0][ix].sum(), tot[f][1][ix].sum()
                vals.append(float(k / n) if n else np.nan)
            boots.append(vals[1] - vals[0])
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        diff = res["B"]["path_f"] - res["5b"]["path_f"]
        verdict[s] = dict(diff=diff, ci=[float(lo), float(hi)], b=res["B"]["path_f"], fb=res["5b"]["path_f"], unpaired=unpaired)
        for f in ("5b", "B"):
            r = res[f]
            lines.append(f"  {f:2s} ({r['n']} frames): F-only path {r['path_f']:.2f}, full path {r['path_full']:.2f}; excess over Praat "
                         f"{r['excess_praat']:+.2f} dB (Praat lower on {r['praat_lower']:.0%}), over Praat F + HM {r['excess_hm']:+.2f} "
                         f"(lower on {r['hm_lower']:.0%}); correct frames' excess over Praat {r['ok_excess_praat']:+.2f}")
        lines.append(f"  F-only share, B minus 5b: {diff:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        js[f"B_seed{s}"] = res
    if all(v["diff"] >= 0.2 and v["ci"][0] > 0 for v in verdict.values()):
        readB = "A PATH ON B'S TRUNK THAT 5B'S LACKS"
    elif all(v["b"] < 0.2 and v["fb"] < 0.2 for v in verdict.values()):
        readB = "NO PATH ON EITHER"
    else:
        readB = "PARTIAL"
    lines.append(f" -> Reading B: {readB}")
    lines.append("")
    js["B_verdict"] = {str(k): v for k, v in verdict.items()}
    js["B_reading"] = readB
    return readB


def _joint(a, b):
    """masks over a's and b's frames for frames both trunks fail: frames are matched by (file, start index within the file's
    kept frames) only when both trunks kept the same frames of that file"""
    ma, mb = np.zeros(len(a["fail"]), bool), np.zeros(len(b["fail"]), bool)
    for x in np.intersect1d(a["file_idx"], b["file_idx"]):
        ia, ib = np.nonzero(a["file_idx"] == x)[0], np.nonzero(b["file_idx"] == x)[0]
        if len(ia) != len(ib):
            continue  # the trunks kept different frames of this file; left out of the paired set
        both = a["fail"][ia] & b["fail"][ib]
        ma[ia[both]], mb[ib[both]] = True, True
    return ma, mb


def _by_speaker(spk, mask, values):
    """{speaker: values on the speaker's masked frames}"""
    out = {}
    idx = np.nonzero(mask)[0]
    for sp in np.unique(spk[idx]):
        out[sp] = values[idx[spk[idx] == sp]]
    return out


def _gather(per, draw):
    """the values of the drawn speakers, each once (np.isin's semantics: a draw selects a set of speakers)"""
    parts = [per[sp] for sp in sorted(set(draw)) if sp in per]
    return np.concatenate(parts) if parts else np.array([])


def _file_mean_median(x, fl):
    vals = [np.median(x[fl == f]) for f in np.unique(fl)]
    return float(np.mean(vals)) if vals else float("nan")


def cmd_report() -> None:
    lines = ["D-217: would M4's reconstruction loss work better on B's trunk (D-211) than on 5b's? Descriptive; informs the "
             "B-or-v3.1 call.", ""]
    js = {"checks": json.loads((CACHE / "scan_checks.json").read_text())}
    lines.append("Code checks (D-123's, each trunk's seed 1): " + "; ".join(
        f"{f} {'all ok' if all(v[1] for v in c.values()) else 'FAILS: ' + ', '.join(k for k, v in c.items() if not v[1])}" for f, c in js["checks"].items()))
    lines.append("")
    readA = _scan_report(lines, js)
    readB = _path_report(lines, js)
    meaning = {
        ("A PATH ON B'S TRUNK THAT 5B'S LACKS", "ALIKE"): "the widened data looks like a prerequisite for M4's loss: favours B",
        ("A PATH ON B'S TRUNK THAT 5B'S LACKS", "PUSHES LESS ON B"): "the widened data looks like a prerequisite for M4's loss: favours B",
        ("A PATH ON B'S TRUNK THAT 5B'S LACKS", "PUSHES MORE ON B"): "a trade-off between M4's benefit and a compounding F1 overread, to be weighed",
    }
    if readB == "NO PATH ON EITHER":
        m = "M4 needs a change to the bandwidth range or the loss whichever trunk it starts from; B's case rests on its present merits"
        if readA == "PUSHES MORE ON B":
            m += " (and the loss pushes women's F1 more on B: favours v3.1, or a change to the loss first)"
    elif readA == "PUSHES MORE ON B" and readB != "A PATH ON B'S TRUNK THAT 5B'S LACKS":
        m = "favours v3.1, or a change to the loss first (D-123's candidates)"
    else:
        m = meaning.get((readB, readA), "no registered implication for this combination; reported as it falls")
    lines.append(f"Readings: A {readA}; B {readB} -> {m}")
    js["meaning"] = m
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "d217.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d217.json").write_text(json.dumps(js, indent=1, default=float), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    {"checks": cmd_checks, "scan": cmd_scan, "path_check": cmd_path_check, "path": cmd_path, "report": cmd_report}[sys.argv[1]]()
