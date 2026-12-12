r"""D-247: do the output normalisation and a path-length penalty cause or cure the pulse head's peak artefacts?

A 2 x 2 on W1L's recipe (D-244 amendment 2: AdamW 0.01, clip 1.0, WSD 5 % warmup and 1 - sqrt decay over the last
20 %, peak 1e-3, 80 epochs, LS1), seeds 243 and 244, trunks bi1 and bi2, on the GPU:
  K   output normalised by its maximum in both losses (as W1L);  KT  K + the excess-path-length penalty;
  U   no output normalisation: shape MSE on the raw softplus output, harmonic balance on raw output x true peak area
      (local interpolation, no renormalisation);  UT  U + the penalty.
Penalty: 0.25 x batch mean of (sum |circular diff| - 2 (max - min)) of the cycle the losses see (zero for any
single-peaked cycle). Checkpoints every 10 epochs and at the end (weights, optimiser, standardisation, config); estimates
at epochs 40, 60 and 80 for the budget curve. Run with D243_CACHE=cache/d247 (D-243's truth copied in by `prep`);
checkpoints in runs/d247/ckpt.

Commands: prep | heads ARM TK SEED | score | report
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
import d244_optimisation as O  # noqa: E402

H = O.H
CACHE = H.CACHE
REP = Path(os.environ.get("D247_REP", ROOT / "reports/analysis/d247"))
DEV = os.environ.get("D247_DEVICE", "cuda")
EPOCHS = int(os.environ.get("D247_EPOCHS", 80))
CKPT_EVERY = 10
CURVE = tuple(int(x) for x in os.environ.get("D247_CURVE", "40,60").split(","))  # plus the final epoch
CKPT = Path(os.environ.get("D247_CKPT", ROOT / "runs/d247/ckpt"))  # model checkpoints live under runs/
PEAK = 1e-3
LAM = 0.25
ARMS = {"K": (True, 0.0), "KT": (True, LAM), "U": (False, 0.0), "UT": (False, LAM)}
SEEDS = (243, 244)
TRUNKS = ("bi1", "bi2")
THRESH = 0.3
CTRL_DB, CTRL_OQ = 0.2, 0.05
BAR, BAR_OQ = 2.74, 0.6
W1L_REP = ROOT / "reports/analysis/d244/long_w1l/d244_long_w1l.json"


def _name(arm, tk, seed):
    return f"{tk}_{arm}_s{int(seed)}"


def _all():
    return [(a, tk, s) for a in ARMS for tk in TRUNKS for s in SEEDS]


def prep():
    assert CACHE.resolve() == (ROOT / "cache/d247").resolve() or "smoke" in str(CACHE), "set D243_CACHE=cache/d247"
    O.prep()
    CKPT.mkdir(parents=True, exist_ok=True)


def xtv(x):
    """Excess path length of each row (circular): sum |diff| - 2 (max - min); 0 for any single-peaked cycle."""
    import torch
    if isinstance(x, torch.Tensor):
        return (torch.roll(x, -1, 1) - x).abs().sum(1) - 2 * (x.amax(1) - x.amin(1))
    return np.abs(np.roll(x, -1, 1) - x).sum(1) - 2 * (x.max(1) - x.min(1))


def _hb_raw(c, t, u0=None):
    """Harmonic balance on the raw cycle times the true peak area (no renormalisation; cf. hb.pulse_to_area)."""
    import torch
    from vocal_analysis.train import harmonic_balance as hb
    B, N = c.shape
    M = H.NP
    x = torch.arange(M, dtype=c.dtype, device=c.device) * (N / M)
    i0 = torch.floor(x).long()
    w = (x - i0).to(c.dtype)
    a = (c[:, i0] * (1 - w) + c[:, (i0 + 1) % N] * w) * t["peak"][:, None]
    u, ok = hb.solve(a, t["Zk"], t["f0"], t["depth"], t["length"], t["p"], H.P.FS, u0=u0)
    return hb.misfit(hb.radiated_db(u, t["Hk"], t["f0"], H.P.FS), t["tgt"], t["mask"]), ok, u


def heads(arm, tk, seed):
    import torch
    torch.set_num_threads(H.THREADS)
    seed = int(seed)
    norm, lam = ARMS[arm]
    name = _name(arm, tk, seed)
    out = CACHE / f"head_{name}.npz"
    if out.exists():
        return
    dev = torch.device(DEV)
    Tt = H._T("train")
    Xt = H._inputs(tk, "stationary", "train")
    ok_t = H.P._meta("train")["valid"] & np.all(np.isfinite(H.Q._arm_X("train", f"H_{tk}")), 1) & np.all(np.isfinite(Tt["area"]), 1)
    if H.SMOKE_N:
        ok_t &= np.isin(np.arange(len(ok_t)), H._ids("train"))
    tr, va = H.Q._split(ok_t)
    mx, sx = H.Q._std(Xt[tr])
    XT = torch.from_numpy(np.nan_to_num((Xt - mx) / sx).astype(np.float64)).to(dev)
    LT = torch.from_numpy(np.nan_to_num(Tt["area"])).to(dev)
    tens = {k: torch.from_numpy(np.ascontiguousarray(np.nan_to_num(v))).to(dev) for k, v in Tt.items() if k != "area"}

    def tb(b):
        bt = torch.as_tensor(b, device=dev)
        return {k: v[bt] for k, v in tens.items()}
    lab_mean = Tt["area"][tr].mean(0)
    L0 = float(np.mean((Tt["area"][tr] - lab_mean) ** 2))
    S0 = []
    with torch.no_grad():
        for s in range(0, len(tr), H.BATCH):
            b = tr[s:s + H.BATCH]
            m, ok, _ = H._hb(torch.from_numpy(np.tile(lab_mean, (len(b), 1))).to(dev), tb(b))
            S0.append(m[ok].cpu().numpy())
    S0 = float(np.mean(np.concatenate(S0)))
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 7])  # as D-244's W arms
    net = torch.nn.Sequential(torch.nn.Linear(XT.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, H.NP)).double()
    with torch.no_grad():
        net[-1].weight.mul_(0.1)
        net[-1].bias.copy_(torch.from_numpy(np.log(np.expm1(np.maximum(lab_mean, 1e-3)))))
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), PEAK, weight_decay=0.01)
    per_ep = int(np.ceil(len(tr) / H.BATCH))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, O._wsd(EPOCHS * per_ep))
    ucache = {}

    def terms(b):
        bt = torch.as_tensor(b, device=dev)
        c = torch.nn.functional.softplus(net(XT[bt]))
        cy = c / c.amax(1, keepdim=True) if norm else c
        lab = ((cy - LT[bt]) ** 2).mean(1)
        u0 = torch.stack([ucache[j] for j in b]) if all(j in ucache for j in b) else None
        mis, ok, u = (H._hb(cy, tb(b), u0) if norm else _hb_raw(cy, tb(b), u0))
        for j, uj, okj in zip(b, u.detach(), ok.tolist()):
            if okj:
                ucache[j] = uj
            else:
                ucache.pop(j, None)
        okf = ok.to(mis.dtype)
        s = (mis * okf).sum() / okf.sum().clamp_min(1)
        x = xtv(cy)
        tot = lab.mean() / L0 + s / S0 + lam * x.mean()
        return tot, lab, mis, ok, x

    def estimates():
        net.eval()
        est = {}
        with torch.no_grad():
            for vv in H.VERSIONS:
                Xe = H._inputs(tk, vv)
                ok_e = np.all(np.isfinite(H.Q._arm_X("eval", f"H_{tk}")), 1) if vv == "stationary" else np.isfinite(Xe[:, 0])
                XE = torch.from_numpy(np.nan_to_num((np.where(ok_e[:, None], Xe, 0) - mx) / sx).astype(np.float64)).to(dev)
                e = torch.nn.functional.softplus(net(XE)).cpu().numpy()
                e[~ok_e] = np.nan
                est[vv] = e
        return est

    def ckpt(ep):
        torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "mx": mx, "sx": sx, "arm": arm, "norm": norm, "lam": lam, "peak": PEAK,
                    "epochs": EPOCHS, "epoch": ep, "trunk": tk, "seed": seed}, CKPT / f"{name}_e{ep:03d}.pt")
    (CACHE / "logs").mkdir(exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    logf = (CACHE / "logs" / f"{name}.jsonl").open("w", encoding="utf-8")
    print(f"{name}: norm {norm}, lam {lam}, L0 {L0:.4f}, S0 {S0:.2f} dB; {len(tr)} training clips, {len(va)} held; device {DEV}", flush=True)
    log, curve = [], {}
    for ep in range(EPOCHS):
        t0 = time.time()
        net.train()
        fails, gn, tr_tot = 0, [], []
        perm = rng.permutation(tr)
        for s in range(0, len(perm), H.BATCH):
            tot, _, _, ok, _ = terms(perm[s:s + H.BATCH])
            fails += int((~ok).sum())
            opt.zero_grad()
            tot.backward()
            gn.append(float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)))
            opt.step()
            sched.step()
            tr_tot.append(float(tot))
        net.eval()
        vl, labs, miss, xs, vf = 0.0, [], [], [], 0
        with torch.no_grad():
            for s in range(0, len(va), H.BATCH):
                b = va[s:s + H.BATCH]
                tot, lab, mis, ok, x = terms(b)
                vl += float(tot) * len(b)
                labs.append(lab.cpu().numpy())
                miss.append(mis[ok].cpu().numpy())
                xs.append(x.cpu().numpy())
                vf += int((~ok).sum())
        v = vl / len(va)
        lab_a, mis_a, x_a = np.concatenate(labs), np.concatenate(miss), np.concatenate(xs)
        rec = {"epoch": ep + 1, "train": float(np.mean(tr_tot)), "held": v, "lr": opt.param_groups[0]["lr"],
               "grad_norm_mean": float(np.mean(gn)), "grad_norm_max": float(np.max(gn)), "failed_train": fails, "failed_held": vf,
               "seconds": time.time() - t0,
               "shape": {"mean": float(lab_a.mean()), "median": float(np.median(lab_a)), "p90": float(np.percentile(lab_a, 90))},
               "spectrum": {"mean": float(mis_a.mean()), "median": float(np.median(mis_a)), "p90": float(np.percentile(mis_a, 90))},
               "xtv": {"mean": float(x_a.mean()), "median": float(np.median(x_a)), "p90": float(np.percentile(x_a, 90))}}
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        log.append([v, rec["shape"]["mean"], rec["spectrum"]["mean"], fails, vf])
        print(f"  {name} epoch {ep + 1}: train {rec['train']:.4f}, held {v:.4f} (shape {rec['shape']['mean']:.4f}, spectrum "
              f"{rec['spectrum']['mean']:.2f} / {rec['spectrum']['median']:.2f} / {rec['spectrum']['p90']:.2f} dB, xtv "
              f"{rec['xtv']['median']:.3f}), lr {rec['lr']:.1e}, grad {rec['grad_norm_mean']:.2f}, failed {fails} / {vf}, "
              f"{rec['seconds']:.0f} s", flush=True)
        if (ep + 1) % CKPT_EVERY == 0 or ep + 1 == EPOCHS:
            ckpt(ep + 1)
        if ep + 1 in CURVE:
            curve[ep + 1] = estimates()
    logf.close()
    est = estimates()
    extra = {f"est{e}_{vv}": x for e, d in curve.items() for vv, x in d.items()}
    np.savez(out, **{f"est_{vv}": e for vv, e in est.items()}, **extra, log=np.array(log), epochs=len(log),
             final_held=log[-1][0], L0=L0, S0=S0, peak=PEAK)
    print(f"head {name}: {len(log)} epochs, final held {log[-1][0]:.4f}", flush=True)


def _avail():
    return [h for h in _all() if (CACHE / f"head_{_name(*h)}.npz").exists()]


def score():
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    Te = H._T("eval")
    ids = [i for i in H._ids("eval") if np.isfinite(Te["peak"][i])]
    pulses = {}
    for h in _avail():
        n = _name(*h)
        z = np.load(CACHE / f"head_{n}.npz")
        for v in H.VERSIONS:
            pulses[(n, v)] = H.D8._shape(z[f"est_{v}"])
            for e in CURVE:
                if f"est{e}_{v}" in z.files and v != "stationary":
                    pulses[(f"{n}@{e}", v)] = H.D8._shape(z[f"est{e}_{v}"])
    tru = H.D8._shape(np.nan_to_num(Te["area"]))
    jobs = []
    for i in ids:
        if (CACHE / "score" / f"{i:05d}.json").exists():
            continue
        pv = {v: {"truth": tru[i]} for v in H.VERSIONS}
        for (n, v), E in pulses.items():
            pv[v][n] = E[i] if np.all(np.isfinite(E[i])) else None
        jobs.append((i, float(Te["peak"][i]), pv))
    with ProcessPoolExecutor(H.WORKERS) as ex:
        list(ex.map(H._score_one, jobs, chunksize=4))
    print(f"score: {len(jobs)} clips, {len(_avail())} heads", flush=True)


def _smooth(E, k=5):
    return np.mean([np.roll(E, j, 1) for j in range(-(k // 2), k // 2 + 1)], 0)


def report():
    REP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(H.SEED)
    Te = H._T("eval")
    ids = [i for i in H._ids("eval") if np.isfinite(Te["peak"][i])]
    S = [json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids]
    tru = H.D8._shape(Te["area"][ids])
    oq_t = H.R.oq128(tru)
    cr_t, _ = H.D9.closure(tru)
    f0 = np.array([s["f0"] for s in S])
    th = np.quantile(f0, [1 / 3, 2 / 3])
    thirds = (f0 < th[0], (f0 >= th[0]) & (f0 < th[1]), f0 >= th[1])
    V, K = H.VERSIONS, H.D36.KINDS

    def med(n, v):
        x = np.array([s[v].get(n) if s[v].get(n) is not None else np.nan for s in S], float)
        return x
    J = {"n_clips": len(S), "heads": {}, "groups": {}, "readings": {}}
    L = [f"D-247: output normalisation x excess-path-length penalty (W1L's recipe). {len(S)} evaluation clips; median re-render "
         "misfit (dB), stationary / vibrato / drift / fast; OQ R^2 coefficient of determination, rho Spearman; xtv the estimates' "
         "excess path length (peak-normalised; 0 for any single-peaked cycle)."]
    tr_m = [H._boot(med("truth", v), rng)[0] for v in V]
    L.append("truth (floor): " + " / ".join(f"{x:.2f}" for x in tr_m))
    for h in _avail():
        n = _name(*h)
        z = np.load(CACHE / f"head_{n}.npz")
        row = {"final_held": float(z["final_held"])}
        for v in V:
            m = med(n, v)
            row[v] = H._boot(m, rng)
            row[f"{v}_thirds"] = [float(np.nanmedian(m[t])) for t in thirds]
        e = H.D8._shape(z["est_stationary"][ids])
        ev = H.D8._shape(z["est_vibrato"][ids])
        row["oq_r2"] = H._r2(oq_t, H.R.oq128(e))
        row["oq_rho"] = O._spearman(oq_t, H.R.oq128(e))
        cr, _ = H.D9.closure(e)
        crs, _ = H.D9.closure(_smooth(e))
        crt_s, _ = H.D9.closure(_smooth(tru))
        row["closing_rho"] = O._spearman(np.log(cr_t), np.log(np.maximum(cr, 1e-9)))
        row["closing_r2"] = H._r2(np.log(cr_t), np.log(np.maximum(cr, 1e-9)))
        row["closing_smooth_rho"] = O._spearman(np.log(crt_s), np.log(np.maximum(crs, 1e-9)))
        row["closing_smooth_r2"] = H._r2(np.log(crt_s), np.log(np.maximum(crs, 1e-9)))
        x = xtv(ev)
        row["xtv_median"], row["xtv_p90"] = float(np.nanmedian(x)), float(np.nanpercentile(x, 90))
        row["moving_mean"] = float(np.mean([row[v][0] for v in K]))
        row["curve"] = {str(ep): float(np.mean([np.nanmedian(med(f"{n}@{ep}", v)) for v in K])) for ep in CURVE}
        row["curve"][str(EPOCHS)] = row["moving_mean"]
        J["heads"][n] = row
        L.append(f"{n} (held {row['final_held']:.4f}): " + " / ".join(f"{row[v][0]:.2f}" for v in V)
                 + f"; OQ R^2 {row['oq_r2']:.2f} (rho {row['oq_rho']:.2f}); closing R^2 {row['closing_r2']:.2f} (rho {row['closing_rho']:.2f}), "
                 + f"smoothed R^2 {row['closing_smooth_r2']:.2f} (rho {row['closing_smooth_rho']:.2f}); xtv {row['xtv_median']:.3f} / "
                 + f"{row['xtv_p90']:.3f}; budget curve (moving mean, epochs 40 / 60 / 80) "
                 + " / ".join(f"{x:.2f}" for x in row["curve"].values())
                 + "; stationary by f0 third " + " / ".join(f"{x:.2f}" for x in row["stationary_thirds"]))
    G = {}
    for arm in ARMS:
        for tk in TRUNKS:
            rows = [J["heads"].get(_name(arm, tk, s)) for s in SEEDS]
            if not all(rows):
                continue
            g = {v: float(np.mean([r[v][0] for r in rows])) for v in V}
            g["moving_mean"] = float(np.mean([g[v] for v in K]))
            for k in ("oq_r2", "xtv_median", "closing_rho", "closing_smooth_rho"):
                g[k] = float(np.mean([r[k] for r in rows]))
            g["thirds"] = [float(np.mean([r["stationary_thirds"][i] for r in rows])) for i in range(3)]
            g["curve"] = {k: float(np.mean([r["curve"][k] for r in rows])) for k in rows[0]["curve"]}
            G[(arm, tk)] = g
    J["groups"] = {f"{a}_{tk}": g for (a, tk), g in G.items()}
    L += ["", "Seed means (moving-f0 mean; stationary / vibrato / drift / fast; OQ R^2; xtv; closing rho raw / smoothed; budget curve 40 / 60 / 80):"]
    for (a, tk), g in G.items():
        L.append(f"  {a} {tk}: {g['moving_mean']:.2f}; " + " / ".join(f"{g[v]:.2f}" for v in V)
                 + f"; OQ {g['oq_r2']:.2f}; xtv {g['xtv_median']:.3f}; closing rho {g['closing_rho']:.2f} / {g['closing_smooth_rho']:.2f}; "
                 + "curve " + " / ".join(f"{x:.2f}" for x in g["curve"].values()) + "; thirds "
                 + " / ".join(f"{x:.2f}" for x in g["thirds"]))
    L += ["", "Readings:"]
    if W1L_REP.exists():
        D = json.loads(W1L_REP.read_text())["heads"]
        res = []
        for tk in TRUNKS:
            for s in SEEDS:
                r, d = J["heads"].get(_name("K", tk, s)), D.get(f"{tk}_W1L_LS1_s{s}")
                if r is None or d is None:
                    continue
                dd = [r[v][0] - d[v][0] for v in V]
                doq = r["oq_r2"] - d["stationary_oq_r2"]
                ok = all(abs(x) <= CTRL_DB for x in dd) and abs(doq) <= CTRL_OQ
                res.append(ok)
                L.append(f"  Control {tk} seed {s}: K - W1L " + " / ".join(f"{x:+.2f}" for x in dd) + f" dB, OQ {doq:+.2f}: {'within' if ok else 'outside'}")
        J["readings"]["control"] = "reproduces W1L" if res and all(res) else "does not reproduce W1L (gap reported)"
        L.append(f"1. Control: {J['readings']['control']}")

    def effect(a, b):
        d = [G[(a, tk)]["moving_mean"] - G[(b, tk)]["moving_mean"] for tk in TRUNKS]
        xr = [G[(a, tk)]["xtv_median"] / max(G[(b, tk)]["xtv_median"], 1e-9) for tk in TRUNKS]
        if all(x <= -THRESH for x in d) or (all(abs(x) < THRESH for x in d) and all(r <= 0.5 for r in xr)):
            v = "helps"
        elif all(x >= THRESH for x in d):
            v = "hurts"
        else:
            v = "no clear effect"
        return v, d, xr
    for label, pairs in (("2. Normalisation dropped", (("U", "K"), ("UT", "KT"))), ("3. Penalty added", (("KT", "K"), ("UT", "U")))):
        vs = []
        for a, b in pairs:
            if all((x, tk) in G for x in (a, b) for tk in TRUNKS):
                v, d, xr = effect(a, b)
                vs.append(v)
                L.append(f"  {a} - {b}: " + " / ".join(f"{x:+.2f}" for x in d) + " dB; xtv ratio " + " / ".join(f"{x:.2f}" for x in xr) + f": {v}")
        verdict = vs[0] if vs and all(v == vs[0] for v in vs) else "interacts (pairs disagree: " + ", ".join(vs) + ")"
        J["readings"][label] = verdict
        L.append(f"{label}: {verdict}")
    ok_arms = [a for a in ARMS if all((a, tk) in G for tk in TRUNKS)
               and all(G[(a, tk)][v] <= BAR for tk in TRUNKS for v in K) and all(G[(a, tk)]["oq_r2"] >= BAR_OQ for tk in TRUNKS)]
    if ok_arms:
        mm = {a: float(np.mean([G[(a, tk)]["moving_mean"] for tk in TRUNKS])) for a in ok_arms}
        best = min(mm.values())
        tied = [a for a in ok_arms if mm[a] - best <= 0.1]
        choice = min(tied, key=lambda a: np.mean([G[(a, tk)]["xtv_median"] for tk in TRUNKS]))
        J["readings"]["choice"] = choice
        L.append(f"4. Choice for stage 2: {choice} (arms meeting A3's bars: {', '.join(ok_arms)}; moving means "
                 + ", ".join(f"{a} {mm[a]:.2f}" for a in ok_arms) + ")")
    else:
        J["readings"]["choice"] = None
        L.append("4. Choice for stage 2: none meets A3's bars")
    (REP / "d247.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "d247.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        heads(*sys.argv[2:5])
    else:
        {"prep": prep, "score": score, "report": report}[cmd]()
