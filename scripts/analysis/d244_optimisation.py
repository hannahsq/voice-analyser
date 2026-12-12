r"""D-244: was the pulse head held back by how it was optimised?

D-243's head, data, input, output, losses and scoring, trained on the GPU (float64) with:
  C    Adam (L2 1e-4), 1e-3 constant, early stopping (patience 8, <= 60 epochs), best epoch: D-243's recipe, the
       precision / device control (seeds 243 and 244 reproduce D-243's LS1 and LS1b: same initialisation and order)
  W1   AdamW (0.01), clip 1.0, peak 1e-3, WSD (5 % warmup, 1 - sqrt decay over the last 20 %), 40 epochs, final weights
  W3   as W1 at 3e-4;  W10  as W1 at 1e-4
  A    Adam (L2 1e-4), clip 1.0, WSD at the peak rate `select` picks (the W arm with the lowest final held-out LS1 loss
       on the training split, mean over seeds and trunks)
Losses LS1 (deciding) and S (reported); C is LS1 only. Seeds 243 and 244.
Run with D243_CACHE=cache/d244 so D-243's module (truth, score workers) reads and writes there.

Commands: prep | heads ARM LOSS TK SEED | select | score | report
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d243_a3_pulse_head as H  # noqa: E402

CACHE = H.CACHE
REP = Path(os.environ.get("D244_REP", ROOT / "reports/analysis/d244"))
DEV = os.environ.get("D244_DEVICE", "cuda")
EPOCHS = int(os.environ.get("D244_EPOCHS", 40))
C_MAX = int(os.environ.get("D244_C_MAX", 60))
SEEDS = (243, 244)
W_ARMS = {"W1": 1e-3, "W3": 3e-4, "W10": 1e-4}
LOSSES = ("LS1", "S")
WARM, DECAY = 0.05, 0.20
THRESH, CTRL_DB, CTRL_OQ = 0.3, 0.2, 0.05
D243_REP = ROOT / "reports/analysis/d243/d243.json"


def _name(arm, loss, tk, seed):
    return f"{tk}_{arm}_{loss}_s{seed}"


def _all_heads():
    out = [("C", "LS1", tk, s) for tk in H.TRUNKS for s in SEEDS]
    out += [(a, lo, tk, s) for a in list(W_ARMS) + ["A"] for lo in LOSSES for tk in H.TRUNKS for s in SEEDS]
    return out


def prep():
    assert CACHE.resolve() != (ROOT / "cache/d243").resolve(), "set D243_CACHE to D-244's cache"
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "logs").mkdir(exist_ok=True)
    for w in ("train", "eval"):
        if not (CACHE / f"truth_{w}.npz").exists():
            shutil.copy2(ROOT / "cache/d243" / f"truth_{w}.npz", CACHE / f"truth_{w}.npz")


def _wsd(n_steps):
    w, d = max(1, int(round(WARM * n_steps))), max(1, int(round(DECAY * n_steps)))

    def f(k):
        if k < w:
            return (k + 1) / w
        if k < n_steps - d:
            return 1.0
        return max(0.0, 1.0 - math.sqrt(min(1.0, (k - (n_steps - d)) / d)))
    return f


def heads(arm, loss, tk, seed):
    import torch
    torch.set_num_threads(H.THREADS)
    seed = int(seed)
    name = _name(arm, loss, tk, seed)
    out = CACHE / f"head_{name}.npz"
    if out.exists():
        return
    if arm == "A":
        peak = json.loads((CACHE / "select.json").read_text())["peak"]
    else:
        peak = W_ARMS.get(arm, 1e-3)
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
    # C reproduces D-243's LS1 (seed 243) and LS1b (seed 244): same initialisation seed and batch order
    if arm == "C":
        torch.manual_seed(seed)
        rng = np.random.default_rng([H.SEED, H.ARMS.index("LS1" if seed == H.SEED else "LS1b")])
    else:
        torch.manual_seed(seed)
        rng = np.random.default_rng([seed, 7])
    net = torch.nn.Sequential(torch.nn.Linear(XT.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, H.NP)).double()
    with torch.no_grad():
        net[-1].weight.mul_(0.1)
        net[-1].bias.copy_(torch.from_numpy(np.log(np.expm1(np.maximum(lab_mean, 1e-3)))))
    net = net.to(dev)
    if arm in W_ARMS:
        opt = torch.optim.AdamW(net.parameters(), peak, weight_decay=0.01)
    else:
        opt = torch.optim.Adam(net.parameters(), peak, weight_decay=1e-4)
    clip = None if arm == "C" else 1.0
    n_ep = C_MAX if arm == "C" else EPOCHS
    per_ep = int(np.ceil(len(tr) / H.BATCH))
    sched = None if arm == "C" else torch.optim.lr_scheduler.LambdaLR(opt, _wsd(n_ep * per_ep))
    w_s = 1.0 if loss == "LS1" else None
    ucache = {}

    def terms(b):
        c = torch.nn.functional.softplus(net(XT[torch.as_tensor(b, device=dev)]))
        cn = c / c.amax(1, keepdim=True)
        lab = ((cn - LT[torch.as_tensor(b, device=dev)]) ** 2).mean(1)
        u0 = torch.stack([ucache[j] for j in b]) if all(j in ucache for j in b) else None
        mis, ok, u = H._hb(cn, tb(b), u0)
        for j, uj, okj in zip(b, u.detach(), ok.tolist()):
            if okj:
                ucache[j] = uj
            else:
                ucache.pop(j, None)
        okf = ok.to(mis.dtype)
        s = (mis * okf).sum() / okf.sum().clamp_min(1)
        tot = s if loss == "S" else lab.mean() / L0 + w_s * s / S0
        return tot, lab, mis, ok
    logf = (CACHE / "logs" / f"{name}.jsonl").open("w", encoding="utf-8")
    print(f"{name}: peak {peak:g}, L0 {L0:.4f}, S0 {S0:.2f} dB; {len(tr)} training clips, {len(va)} held; device {DEV}", flush=True)
    best, state, wait, log = np.inf, None, 0, []
    for ep in range(n_ep):
        t0 = time.time()
        net.train()
        fails, gn = 0, []
        perm = rng.permutation(tr)
        for s in range(0, len(perm), H.BATCH):
            tot, _, _, ok = terms(perm[s:s + H.BATCH])
            fails += int((~ok).sum())
            opt.zero_grad()
            tot.backward()
            gn.append(float(torch.nn.utils.clip_grad_norm_(net.parameters(), clip if clip else float("inf"))))
            opt.step()
            if sched is not None:
                sched.step()
        net.eval()
        vl, labs, miss, vf = 0.0, [], [], 0
        with torch.no_grad():
            for s in range(0, len(va), H.BATCH):
                b = va[s:s + H.BATCH]
                tot, lab, mis, ok = terms(b)
                vl += float(tot) * len(b)
                labs.append(lab.cpu().numpy())
                miss.append(mis[ok].cpu().numpy())
                vf += int((~ok).sum())
        v = vl / len(va)
        lab_a, mis_a = np.concatenate(labs), np.concatenate(miss)
        rec = {"epoch": ep + 1, "held": v, "lr": opt.param_groups[0]["lr"], "grad_norm_mean": float(np.mean(gn)),
               "grad_norm_max": float(np.max(gn)), "failed_train": fails, "failed_held": vf, "seconds": time.time() - t0,
               "shape": {"mean": float(lab_a.mean()), "median": float(np.median(lab_a)), "p90": float(np.percentile(lab_a, 90))},
               "spectrum": {"mean": float(mis_a.mean()), "median": float(np.median(mis_a)), "p90": float(np.percentile(mis_a, 90))}}
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        log.append([v, rec["shape"]["mean"], rec["spectrum"]["mean"], fails, vf])
        print(f"  {name} epoch {ep + 1}: held {v:.4f} (shape {rec['shape']['mean']:.4f}, spectrum mean / median / p90 "
              f"{rec['spectrum']['mean']:.2f} / {rec['spectrum']['median']:.2f} / {rec['spectrum']['p90']:.2f} dB), "
              f"lr {rec['lr']:.1e}, grad {rec['grad_norm_mean']:.2f}, failed {fails} / {vf}, {rec['seconds']:.0f} s", flush=True)
        if arm == "C":
            if v < best - 1e-5:
                best, wait = v, 0
                state = {k: x.detach().clone() for k, x in net.state_dict().items()}
            else:
                wait += 1
                if wait >= H.PATIENCE:
                    break
    logf.close()
    if arm == "C":
        net.load_state_dict(state)
    final = best if arm == "C" else log[-1][0]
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
    torch.save({"state": {k: x.cpu() for k, x in net.state_dict().items()}, "mx": mx, "sx": sx, "peak": peak}, CACHE / f"head_{name}.pt")
    np.savez(out, **{f"est_{vv}": e for vv, e in est.items()}, log=np.array(log), epochs=len(log), final_held=final,
             L0=L0, S0=S0, peak=peak)
    print(f"head {name}: {len(log)} epochs, final held {final:.4f}", flush=True)


def select():
    f = CACHE / "select.json"
    if f.exists():
        print(f.read_text())
        return
    m = {}
    for a in W_ARMS:
        vals = [float(np.load(CACHE / f"head_{_name(a, 'LS1', tk, s)}.npz")["final_held"]) for tk in H.TRUNKS for s in SEEDS]
        m[a] = float(np.mean(vals))
    best = min(m, key=m.get)
    f.write_text(json.dumps({"from": best, "peak": W_ARMS[best], "held_ls1": m}, indent=1))
    print(f.read_text())


def _avail():
    return [h for h in _all_heads() if (CACHE / f"head_{_name(*h)}.npz").exists()]


def score():
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    Te = H._T("eval")
    ids = [i for i in H._ids("eval") if np.isfinite(Te["peak"][i])]
    Z = {_name(*h): np.load(CACHE / f"head_{_name(*h)}.npz") for h in _avail()}
    E = {(n, v): H.D8._shape(z[f"est_{v}"]) for n, z in Z.items() for v in H.VERSIONS}
    ok = {(n, v): np.all(np.isfinite(z[f"est_{v}"]), 1) for n, z in Z.items() for v in H.VERSIONS}
    tru = H.D8._shape(np.nan_to_num(Te["area"]))
    jobs = []
    for i in ids:
        if (CACHE / "score" / f"{i:05d}.json").exists():
            continue
        pv = {v: {"truth": tru[i]} for v in H.VERSIONS}
        for (n, v), e in E.items():
            pv[v][n] = e[i] if ok[(n, v)][i] else None
        jobs.append((i, float(Te["peak"][i]), pv))
    with ProcessPoolExecutor(H.WORKERS) as ex:
        list(ex.map(H._score_one, jobs, chunksize=4))
    print(f"score: {len(jobs)} clips, {len(Z)} heads", flush=True)


def _spearman(a, b):
    from scipy.stats import spearmanr
    m = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[m], b[m]).statistic)


def report():
    REP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(H.SEED)
    Te = H._T("eval")
    ids = [i for i in H._ids("eval") if np.isfinite(Te["peak"][i])]
    S = [json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids]
    tru = H.D8._shape(Te["area"][ids])
    oq_t = H.R.oq128(tru)
    cr_t, ca_t = H.D9.closure(tru)
    f0 = np.array([s["f0"] for s in S])
    th = np.quantile(f0, [1 / 3, 2 / 3])
    thirds = (f0 < th[0], (f0 >= th[0]) & (f0 < th[1]), f0 >= th[1])
    V, K = H.VERSIONS, H.D36.KINDS
    J = {"n_clips": len(S), "heads": {}, "groups": {}, "readings": {}}
    sel = json.loads((CACHE / "select.json").read_text()) if (CACHE / "select.json").exists() else None
    J["select"] = sel
    L = [f"D-244: was the pulse head held back by how it was optimised? {len(S)} evaluation clips; median re-render misfit (dB) "
         f"on stationary / vibrato / drift / fast; OQ R^2 is the coefficient of determination (no lower bound), rho Spearman.",
         "Stage 2 selection: " + (json.dumps(sel) if sel else "not run")]
    tr_m = {v: H._boot([s[v]["truth"] if s[v].get("truth") is not None else np.nan for s in S], rng) for v in V}
    L.append("truth (floor): " + " / ".join(f"{tr_m[v][0]:.2f}" for v in V))
    for h in _avail():
        n = _name(*h)
        z = np.load(CACHE / f"head_{n}.npz")
        row = {"epochs": int(z["epochs"]), "final_held": float(z["final_held"])}
        for v in V:
            m = np.array([s[v][n] if s[v].get(n) is not None else np.nan for s in S])
            row[v] = H._boot(m, rng)
            row[f"{v}_thirds"] = [float(np.nanmedian(m[t])) for t in thirds]
            e = H.D8._shape(z[f"est_{v}"][ids])
            row[f"{v}_oq_r2"] = H._r2(oq_t, H.R.oq128(e))
            if v == "stationary":
                oq_e = H.R.oq128(e)
                row["oq_rho"] = _spearman(oq_t, oq_e)
                row["rms"] = float(np.nanmedian(np.sqrt(np.mean((e - tru) ** 2, 1))))
                cr, ca = H.D9.closure(e)
                lc_t, lc_e = np.log(cr_t), np.log(np.maximum(cr, 1e-9))
                row["closing_rate_r2"] = H._r2(lc_t, lc_e)
                row["closing_rate_rho"] = _spearman(lc_t, lc_e)
                row["closure_timing"] = float(np.nanmedian(np.abs(((ca - ca_t) + 0.5) % 1 - 0.5)))
        row["moving_mean"] = float(np.mean([row[v][0] for v in K]))
        J["heads"][n] = row
        L.append(f"{n} ({row['epochs']} ep, held {row['final_held']:.4f}): " + " / ".join(f"{row[v][0]:.2f}" for v in V)
                 + f"; OQ R^2 {row['stationary_oq_r2']:.2f} (rho {row['oq_rho']:.2f}); closing rate R^2 {row['closing_rate_r2']:.2f} "
                 + f"(rho {row['closing_rate_rho']:.2f}); timing {row['closure_timing']:.3f}; stationary by f0 third "
                 + " / ".join(f"{x:.2f}" for x in row["stationary_thirds"]))
    # seed means per (arm, loss, trunk)
    G = {}
    for arm in ["C"] + list(W_ARMS) + ["A"]:
        for lo in LOSSES:
            for tk in H.TRUNKS:
                rows = [J["heads"].get(_name(arm, lo, tk, s)) for s in SEEDS]
                if not all(rows):
                    continue
                g = {v: float(np.mean([r[v][0] for r in rows])) for v in V}
                g["moving_mean"] = float(np.mean([g[v] for v in K]))
                g["oq_r2"] = float(np.mean([r["stationary_oq_r2"] for r in rows]))
                g["thirds"] = [float(np.mean([r["stationary_thirds"][i] for r in rows])) for i in range(3)]
                G[(arm, lo, tk)] = g
    J["groups"] = {f"{a}_{lo}_{tk}": g for (a, lo, tk), g in G.items()}
    L.append("Seed means (moving-f0 mean; stationary / vibrato / drift / fast; OQ R^2; stationary by f0 third):")
    for (a, lo, tk), g in G.items():
        L.append(f"  {a} {lo} {tk}: {g['moving_mean']:.2f}; " + " / ".join(f"{g[v]:.2f}" for v in V)
                 + f"; OQ {g['oq_r2']:.2f}; thirds " + " / ".join(f"{x:.2f}" for x in g["thirds"]))
    R_ = {}
    # 1. control against D-243's CPU heads
    if D243_REP.exists():
        D = json.loads(D243_REP.read_text())["heads"]
        res = []
        for tk in H.TRUNKS:
            for s, twin in zip(SEEDS, ("LS1", "LS1b")):
                r, d = J["heads"].get(_name("C", "LS1", tk, s)), D.get(f"{tk}_{twin}")
                if r is None or d is None:
                    continue
                dd = [r[v][0] - d[v][0] for v in V]
                doq = r["stationary_oq_r2"] - d["stationary_oq_r2"]
                ok = all(abs(x) <= CTRL_DB for x in dd) and abs(doq) <= CTRL_OQ
                res.append(ok)
                L.append(f"Control {tk} seed {s} (GPU) - D-243 {twin} (CPU): " + " / ".join(f"{x:+.2f}" for x in dd)
                         + f" dB, OQ R^2 {doq:+.2f}: {'within' if ok else 'outside'}")
        R_["control"] = "reproduces D-243" if res and all(res) else "does not reproduce D-243 (comparisons with D-243 reported only)"
        L.append(f"1. Control: {R_['control']}")

    def compare(a, b, lo, label):
        dif = [G[(a, lo, tk)]["moving_mean"] - G[(b, lo, tk)]["moving_mean"] for tk in H.TRUNKS
               if (a, lo, tk) in G and (b, lo, tk) in G]
        if len(dif) < len(H.TRUNKS):
            return None
        v = "better" if all(x <= -THRESH for x in dif) else "worse" if all(x >= THRESH for x in dif) else "no clear difference"
        L.append(f"   {label} [{lo}] {a} - {b}: " + " / ".join(f"{x:+.2f}" for x in dif) + f" dB (bi1 / bi2): {a} {v}")
        return v
    for lo in LOSSES:
        tag = "" if lo == "LS1" else " (reported only)"
        L.append(f"Comparisons, {lo}{tag}:")
        R_[f"recipe_{lo}"] = compare("W1", "C", lo, "2. teacher's recipe") if lo == "LS1" else None
        R_[f"lr3_{lo}"] = compare("W3", "W1", lo, "3. learning rate 3e-4")
        R_[f"lr10_{lo}"] = compare("W10", "W1", lo, "3. learning rate 1e-4")
        if sel:
            R_[f"opt_{lo}"] = compare("A", sel["from"], lo, "4. optimiser (Adam - AdamW)")
    passing = {}
    for a in ["C"] + list(W_ARMS) + ["A"]:
        ok = [(a, "LS1", tk) in G and all(G[(a, "LS1", tk)][v] <= H.BAR for v in K) and G[(a, "LS1", tk)]["oq_r2"] >= H.BAR_OQ
              for tk in H.TRUNKS]
        if all(ok):
            passing[a] = float(np.mean([G[(a, "LS1", tk)]["moving_mean"] for tk in H.TRUNKS]))
    R_["bars"] = (f"{min(passing, key=passing.get)} meets A3's bars (LS1, both trunks): A3's training recipe" if passing
                  else "no LS1 arm meets A3's bars on both trunks")
    L.append(f"5. A3's bars (moving-f0 <= {H.BAR} dB on every contour, OQ R^2 >= {H.BAR_OQ}, seed means, both trunks): {R_['bars']}")
    J["readings"] = R_
    (REP / "d244.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "d244.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        heads(*sys.argv[2:6])
    else:
        {"prep": prep, "select": select, "score": score, "report": report}[cmd]()
