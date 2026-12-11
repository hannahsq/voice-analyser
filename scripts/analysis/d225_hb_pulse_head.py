r"""D-225: a pulse head trained through the harmonic-balance steady state (`vocal_analysis.train.harmonic_balance`),
judged by the real renderer. See decisions.md D-225.

    python d225_hb_pulse_head.py prep            (CPU pool: per clip the tract at the harmonics, the target harmonics)
    python d225_hb_pulse_head.py hbcheck         (CPU: harmonic balance against D-223's real re-renders, evaluation clips)
    python d225_hb_pulse_head.py heads INPUT     (CPU: the L, S and L+S heads on one input: KT, H_bi1 or H_bi2)
    python d225_hb_pulse_head.py score           (CPU pool: re-render every head's estimates)
    python d225_hb_pulse_head.py report

Clips, labels and floors are D-223's (cache/d223); inputs are D-224's arms (cache/d224).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d223_area_pulse_probe as P  # noqa: E402
import d224_pulse_sources as Q  # noqa: E402

CACHE = Path(os.environ.get("D225_CACHE", ROOT / "cache/d225"))
REP = Path(os.environ.get("D225_REP", ROOT / "reports/analysis/d225"))
WORKERS = int(os.environ.get("D225_WORKERS", "24"))
THREADS = int(os.environ.get("D225_THREADS", "10"))
MAX_EPOCHS = int(os.environ.get("D225_EPOCHS", "60"))
M = 256
KH = 62  # harmonics below 5 kHz at 80 Hz
INPUTS = ("KT", "H_bi1", "H_bi2")
LOSSES = ("L", "S", "LS")
SEED = 225
BATCH = 64
PATIENCE = 8
BAR_OQ, D_MIS = 0.6, 1.0
HB_BAR_ABS, HB_BAR_RHO = 0.3, 0.98


def oq128(C):
    """Open quotient of each row (any length): the share of points above min + 10 % of the range, after normalising."""
    C = np.maximum(np.asarray(C, float), 0)
    y = C / np.maximum(C.max(1, keepdims=True), 1e-12)
    lo = y.min(1, keepdims=True)
    return (y > lo + 0.1 * (1 - lo)).mean(1)


# ---------------------------------------------------------------- prep

def _prep_one(args):
    which, i = args
    from vocal_analysis.train import harmonic_balance as hb
    d9 = P._d9(P.SETS[which][0])
    d = d9._draw(i)
    z = np.load(P.CACHE / which / f"{i:05d}.npz")
    resp, gN = P._geom(d9, d)
    f0 = d["f0"]
    Zk, Hk = hb.tract_harmonics(resp, f0, M, KH, P.FS)
    a, _ = P.harm_db(z["audio"].astype(np.float64), f0)
    k = min(len(a), KH)
    tgt, mask = np.zeros(KH), np.zeros(KH)
    tgt[:k], mask[:k] = a[:k], 1.0
    return {"Zk": Zk, "Hk": Hk, "tgt": tgt, "mask": mask, "depth": gN.depth_cm, "length": gN.length_cm,
            "peak": float(z["peak"]), "f0": f0}


def prep():
    CACHE.mkdir(parents=True, exist_ok=True)
    for which, (_, n) in P.SETS.items():
        out = CACHE / f"prep_{which}.npz"
        if out.exists():
            continue
        ids = [int(i) for i in np.flatnonzero(P._meta(which)["valid"])]
        with ProcessPoolExecutor(WORKERS) as ex:
            R = list(ex.map(_prep_one, [(which, i) for i in ids], chunksize=8))
        D = {}
        for key in R[0]:
            shp = np.shape(R[0][key])
            arr = np.full((n,) + shp, np.nan, dtype=complex if np.iscomplexobj(R[0][key]) else float)
            for i, r in zip(ids, R):
                arr[i] = r[key]
            D[key] = arr
        np.savez(out, **D)
        print(f"prep {which}: {len(ids)} clips", flush=True)


def _tensors(which, idx):
    import torch
    D = np.load(CACHE / f"prep_{which}.npz")
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x[idx]))
    return {k: T(D[k]) for k in D.files}


def _hb_misfit(c, t, u0=None):
    """HB misfit (dB) of cycles c (B, N) on the clips' tensors t; returns misfit, converged, solution."""
    import torch
    from vocal_analysis.train import harmonic_balance as hb
    a = hb.pulse_to_area(c, t["peak"], M)
    p = torch.full_like(t["f0"], P.NOMINAL_P)
    u, ok = hb.solve(a, t["Zk"], t["f0"], t["depth"], t["length"], p, P.FS, u0=u0)
    return hb.misfit(hb.radiated_db(u, t["Hk"], t["f0"], P.FS), t["tgt"], t["mask"]), ok, u


# ---------------------------------------------------------------- hbcheck

def hbcheck():
    import torch
    torch.set_num_threads(THREADS)
    out = CACHE / "hbcheck.npz"
    if out.exists():
        return
    me, mt = P._meta("eval"), P._meta("train")
    ids = np.flatnonzero(me["valid"])
    null = mt["label"][mt["valid"]].astype(float).mean(0)  # D-223's null (min-first mean)
    real_null = np.array([json.loads((P.CACHE / "score" / f"{i:05d}.json").read_text())["null"]["all"] for i in ids])
    R = {"label": [], "null": [], "ok_label": [], "ok_null": []}
    for s in range(0, len(ids), BATCH):
        b = ids[s:s + BATCH]
        t = _tensors("eval", b)
        with torch.no_grad():
            for k, c in (("label", torch.from_numpy(me["label"][b].astype(float))),
                         ("null", torch.from_numpy(np.tile(null, (len(b), 1))))):
                m, ok, _ = _hb_misfit(c, t)
                R[k].append(m.numpy())
                R[f"ok_{k}"].append(ok.numpy())
    R = {k: np.concatenate(v) for k, v in R.items()}
    np.savez(out, ids=ids, real_label=me["floor_all"][ids], real_null=real_null, **R)
    print("hbcheck done", flush=True)


# ---------------------------------------------------------------- heads

def heads(inp):
    import torch
    torch.set_num_threads(THREADS)
    mt, me = P._meta("train"), P._meta("eval")
    Xt, Xe = Q._arm_X("train", inp), Q._arm_X("eval", inp)
    Lt = Q._targets("train")[:, :P.NPT]
    ok_t = mt["valid"] & np.all(np.isfinite(Xt), 1)
    ok_e = me["valid"] & np.all(np.isfinite(Xe), 1)
    tr, va = Q._split(ok_t)
    rng0 = np.random.default_rng(SEED)
    mx, sx = Q._std(Xt[tr])
    lab_mean = np.nanmean(Lt[tr], 0)
    null_min = mt["label"][tr].astype(float).mean(0)
    # loss scales: the mean pulse's values on the training clips
    L0 = float(np.mean((Lt[tr] - lab_mean) ** 2))
    S0 = []
    with torch.no_grad():
        for s in range(0, len(tr), BATCH):
            b = tr[s:s + BATCH]
            m, ok, _ = _hb_misfit(torch.from_numpy(np.tile(null_min, (len(b), 1))), _tensors("train", b))
            S0.append(m[ok].numpy())
    S0 = float(np.mean(np.concatenate(S0)))
    print(f"{inp}: L0 {L0:.4f}, S0 {S0:.2f} dB; {len(tr)} training clips, {len(va)} held", flush=True)
    XT = torch.from_numpy(((Xt - mx) / sx).astype(np.float64))
    XE = torch.from_numpy(((np.where(ok_e[:, None], Xe, 0) - mx) / sx).astype(np.float64))
    LT = torch.from_numpy(np.nan_to_num(Lt))
    for loss_kind in LOSSES:
        outp = CACHE / f"head_{inp}_{loss_kind}.npz"
        if outp.exists():
            continue
        torch.manual_seed(SEED)
        net = torch.nn.Sequential(torch.nn.Linear(XT.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, P.NPT)).double()
        with torch.no_grad():  # the output starts at the mean pulse
            net[-1].weight.mul_(0.1)
            net[-1].bias.copy_(torch.from_numpy(np.log(np.expm1(np.maximum(lab_mean, 1e-3)))))
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        ucache = {}
        use_s = loss_kind in ("S", "LS")

        def batch_loss(b, train):
            c = torch.nn.functional.softplus(net(XT[b]))
            cn = c / c.amax(1, keepdim=True)
            lab = ((cn - LT[b]) ** 2).mean(1)
            if not use_s:
                return lab.mean(), 0
            t = _tensors("train", b)
            u0 = torch.stack([ucache[j] for j in b]) if all(j in ucache for j in b) else None
            mis, ok, u = _hb_misfit(c, t, u0)
            for j, uj, okj in zip(b, u.detach(), ok):
                if bool(okj):
                    ucache[j] = uj
                else:
                    ucache.pop(j, None)
            okf = ok.to(mis.dtype)
            s = (mis * okf).sum() / okf.sum().clamp_min(1)
            nfail = int((~ok).sum())
            if loss_kind == "S":
                return s, nfail
            return lab.mean() / L0 + s / S0, nfail
        best, state, wait, log = np.inf, None, 0, []
        rng = np.random.default_rng([SEED, LOSSES.index(loss_kind)])
        for ep in range(MAX_EPOCHS):
            t0 = time.time()
            net.train()
            perm = rng.permutation(tr)
            fails = 0
            for s in range(0, len(perm), BATCH):
                loss, nf = batch_loss(perm[s:s + BATCH], True)
                fails += nf
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            vl, vf = [], 0
            with torch.no_grad():
                for s in range(0, len(va), BATCH):
                    b = va[s:s + BATCH]
                    l, nf = batch_loss(b, False)
                    vl.append(float(l) * len(b))
                    vf += nf
            v = sum(vl) / len(va)
            log.append([v, fails, vf])
            print(f"  {inp} {loss_kind} epoch {ep + 1}: held {v:.4f}, failed solves {fails} / {vf}, {time.time() - t0:.0f} s",
                  flush=True)
            if v < best - 1e-5:
                best, wait = v, 0
                state = {k: x.detach().clone() for k, x in net.state_dict().items()}
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            est = torch.nn.functional.softplus(net(XE)).numpy()
        est[~ok_e] = np.nan
        # the training-time emulator's misfit on the evaluation estimates (reported)
        ids = np.flatnonzero(ok_e)
        hbm, hbok = np.full(len(est), np.nan), np.zeros(len(est), bool)
        with torch.no_grad():
            for s in range(0, len(ids), BATCH):
                b = ids[s:s + BATCH]
                m, ok, _ = _hb_misfit(torch.from_numpy(est[b]), _tensors("eval", b))
                hbm[b], hbok[b] = m.numpy(), ok.numpy()
        np.savez(outp, est=est, log=np.array(log), epochs=len(log), best=best, L0=L0, S0=S0, hb_mis=hbm, hb_ok=hbok)
        print(f"head {inp} {loss_kind}: {len(log)} epochs, best held {best:.4f}", flush=True)


# ---------------------------------------------------------------- score

def _score_one(args):
    i, pulses = args
    out = CACHE / "score" / f"{i:05d}.json"
    if out.exists():
        return
    d9 = P._d9(P.SETS["eval"][0])
    d = d9._draw(i)
    z = np.load(P.CACHE / "eval" / f"{i:05d}.npz")
    y, peak = z["audio"].astype(np.float64), float(z["peak"])
    resp, gN = P._geom(d9, d)
    res = {}
    for k, c in pulses.items():
        if c is None or not np.all(np.isfinite(c)) or np.max(c) <= 0:
            res[k] = None
            continue
        res[k] = P.misfit(y, P.rerender(P.area_from(c, d["f0"], len(y), peak), resp, gN, len(y)), d["f0"])
    out.write_text(json.dumps(res))


def score():
    me = P._meta("eval")
    heads_ = {f"{i}_{l}": np.load(CACHE / f"head_{i}_{l}.npz")["est"] for i in INPUTS for l in LOSSES}
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in np.flatnonzero(me["valid"]):
        if (CACHE / "score" / f"{int(i):05d}.json").exists():
            continue
        jobs.append((int(i), {k: (v[i] if np.all(np.isfinite(v[i])) else None) for k, v in heads_.items()}))
    with ProcessPoolExecutor(WORKERS) as ex:
        list(ex.map(_score_one, jobs, chunksize=4))
    print(f"score: {len(jobs)} clips", flush=True)


# ---------------------------------------------------------------- report

def report():
    from scipy.stats import spearmanr
    REP.mkdir(parents=True, exist_ok=True)
    me = P._meta("eval")
    ids = np.flatnonzero(me["valid"])
    S = {int(i): json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids}
    lab = Q.centre(me["label"][ids].astype(float))
    oq_true = oq128(lab)
    f0, fam = me["f0"][ids], me["family"][ids].astype(int)
    floor = me["floor_all"][ids]
    real_null = np.array([json.loads((P.CACHE / "score" / f"{i:05d}.json").read_text())["null"]["all"] for i in ids])
    J = {"floor": P._med(floor), "null": P._med(real_null)}
    J["bar"] = bar = (J["floor"] + J["null"]) / 2
    rng = np.random.default_rng([SEED, 1])
    hc = np.load(CACHE / "hbcheck.npz")
    okb = hc["ok_label"] & hc["ok_null"]
    dif = np.abs(np.r_[hc["label"][okb] - hc["real_label"][okb], hc["null"][okb] - hc["real_null"][okb]])
    rho = float(spearmanr(np.r_[hc["label"][okb], hc["null"][okb]], np.r_[hc["real_label"][okb], hc["real_null"][okb]])[0])
    J["hb"] = {"abs_diff_median": float(np.median(dif)), "abs_diff_p90": float(np.percentile(dif, 90)), "spearman": rho,
               "failed": int((~okb).sum()), "label_hb": float(np.median(hc["label"][hc["ok_label"]])),
               "null_hb": float(np.median(hc["null"][hc["ok_null"]]))}
    J["hb"]["passes"] = bool(J["hb"]["abs_diff_median"] <= HB_BAR_ABS and rho >= HB_BAR_RHO)
    lines = [f"D-225: a pulse head trained through harmonic balance (M {M}). Evaluation clips {len(ids)}.",
             f"Floor {J['floor']:.2f} dB, null (D-223's min-first mean pulse) {J['null']:.2f}, bar {bar:.2f}",
             f"Harmonic balance against the real re-render (labels and the null, evaluation clips): |misfit difference| median "
             f"{J['hb']['abs_diff_median']:.2f} dB, 90th {J['hb']['abs_diff_p90']:.2f}; Spearman {rho:.3f}; failed solves "
             f"{J['hb']['failed']}; HB misfit of the labels {J['hb']['label_hb']:.2f}, of the null {J['hb']['null_hb']:.2f} -> "
             f"{'PASSES' if J['hb']['passes'] else 'FAILS'} (median <= {HB_BAR_ABS}, Spearman >= {HB_BAR_RHO})", ""]
    H = {}
    for inp in INPUTS:
        for lk in LOSSES:
            k = f"{inp}_{lk}"
            z = np.load(CACHE / f"head_{k}.npz")
            est = z["est"][ids]
            mis = np.array([S[i][k]["all"] if S[i].get(k) is not None else np.nan for i in ids])
            en = np.maximum(est, 0) / np.maximum(np.nanmax(est, 1, keepdims=True), 1e-12)
            err = np.sqrt(np.mean((Q.centre(np.nan_to_num(en)) - lab) ** 2, 1))
            r2oq = P._r2(oq_true, oq128(np.nan_to_num(est)))
            hbm = z["hb_mis"][ids]
            T = {"epochs": int(z["epochs"]), "median": P._med(mis), "ci": P._boot_med(mis, rng),
                 "p90": float(np.nanpercentile(mis, 90)), "r2_oq": r2oq, "label_err": float(np.nanmedian(err)),
                 "hb_median": float(np.nanmedian(hbm)), "hb_failed": int((~z["hb_ok"][ids]).sum()),
                 "hb_vs_real_spearman": float(spearmanr(hbm[np.isfinite(hbm) & np.isfinite(mis)],
                                                        mis[np.isfinite(hbm) & np.isfinite(mis)])[0]),
                 "by_f0": [P._med(mis[(f0 >= a) & (f0 < b + 1e-9)]) for a, b in zip(P.F0_EDGES[:-1], P.F0_EDGES[1:])],
                 "by_family": [P._med(mis[fam == j]) for j in range(3)],
                 "failed_train": int(np.sum(z["log"][:, 1])) if z["log"].ndim == 2 else 0}
            T["reads"] = bool(T["median"] <= bar and r2oq >= BAR_OQ)
            H[k] = T
            lines += [f"{inp} {lk}: {T['epochs']} epochs; real misfit median {T['median']:.2f} dB "
                      f"(95 % {np.round(T['ci'], 2).tolist()}), 90th {T['p90']:.2f}; open quotient R^2 {r2oq:.3f}; label error "
                      f"{T['label_err']:.3f}; HB misfit {T['hb_median']:.2f} (Spearman with real {T['hb_vs_real_spearman']:.3f}, "
                      f"failed {T['hb_failed']}); {'READS' if T['reads'] else 'does not read'}",
                      "  by f0 third " + ", ".join(f"{v:.2f}" for v in T["by_f0"]) + "; by family "
                      + ", ".join(f"{v:.2f}" for v in T["by_family"])]
        lines.append("")

    def grp(inp, lk):
        if inp == "H":
            ks = [f"H_bi1_{lk}", f"H_bi2_{lk}"]
            return {"median": float(np.mean([H[k]["median"] for k in ks])), "reads": all(H[k]["reads"] for k in ks),
                    "each": [H[k]["median"] for k in ks]}
        return {"median": H[f"{inp}_{lk}"]["median"], "reads": H[f"{inp}_{lk}"]["reads"], "each": [H[f"{inp}_{lk}"]["median"]]}
    R = {}
    for inp in ("KT", "H"):
        L_, LS = grp(inp, "L"), grp(inp, "LS")
        helps = all(ls <= l - D_MIS for ls, l in zip(LS["each"], L_["each"]))
        R[inp] = {"LS_reads": LS["reads"], "S_reads": grp(inp, "S")["reads"], "helps": helps}
    J["heads"], J["reading"] = H, R
    lines += ["READING (registered):",
              f"  K+T: L+S reads the pulse {R['KT']['LS_reads']}; the spectral loss helps (L+S >= 1 dB below L) {R['KT']['helps']}",
              f"  H (both seeds): L+S reads the pulse {R['H']['LS_reads']}; helps {R['H']['helps']}",
              f"  (S alone, reported: K+T {R['KT']['S_reads']}, H {R['H']['S_reads']})"]
    (REP / "d225.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d225.json").write_text(json.dumps(J, indent=1, default=float), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        heads(sys.argv[2])
    else:
        {"prep": prep, "hbcheck": hbcheck, "score": score, "report": report}[cmd]()
