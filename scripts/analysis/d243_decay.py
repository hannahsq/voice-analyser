r"""D-243 amendment 1 (reported only): a WSD-style decay stage from each D-243 head's best weights.

Each head restarts from its saved best-epoch weights and input standardisation, with the same data,
split, loss, batch, dropout and weight decay as D-243, and a learning rate decayed linearly per step
from 1e-3 to 0 over DECAY_EPOCHS epochs (Adam restarts; the solver's starting-point cache restarts).
The final weights are kept, as a WSD decay would. Held-out loss is logged per epoch with its shape
and spectrum terms separately. Scored and reported by D-243's own `score` and `report`, run with
D243_CACHE / D243_REP pointing at the decay directories (set by the chain, so pool workers see them).
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d243_a3_pulse_head as H  # noqa: E402

BASE = ROOT / "cache/d243"
DECAY_EPOCHS = int(os.environ.get("D243_DECAY_EPOCHS", 6))
LR0 = 1e-3


def prep():
    """Copy D-243's truth caches into the decay cache (H._T reads them from H.CACHE)."""
    H.CACHE.mkdir(parents=True, exist_ok=True)
    assert H.CACHE != BASE, "D243_CACHE must point at the decay directory"
    for w in ("train", "eval"):
        if not (H.CACHE / f"truth_{w}.npz").exists():
            shutil.copy2(BASE / f"truth_{w}.npz", H.CACHE / f"truth_{w}.npz")


def decay(tk, arm):
    import torch
    torch.set_num_threads(H.THREADS)
    out = H.CACHE / f"head_{tk}_{arm}.npz"
    if out.exists():
        return
    src = torch.load(BASE / f"head_{tk}_{arm}.pt", weights_only=False)
    z0 = np.load(BASE / f"head_{tk}_{arm}.npz")
    L0, S0 = float(z0["L0"]), float(z0["S0"])
    mx, sx = src["mx"], src["sx"]
    Tt = H._T("train")
    Xt = H._inputs(tk, "stationary", "train")
    ok_t = H.P._meta("train")["valid"] & np.all(np.isfinite(H.Q._arm_X("train", f"H_{tk}")), 1) & np.all(np.isfinite(Tt["area"]), 1)
    if H.SMOKE_N:
        ok_t &= np.isin(np.arange(len(ok_t)), H._ids("train"))
    tr, va = H.Q._split(ok_t)
    XT = torch.from_numpy(np.nan_to_num((Xt - mx) / sx).astype(np.float64))
    LT = torch.from_numpy(np.nan_to_num(Tt["area"]))
    tens = {k: torch.from_numpy(np.ascontiguousarray(np.nan_to_num(v))) for k, v in Tt.items() if k != "area"}

    def tb(b):
        return {k: v[b] for k, v in tens.items()}
    w_s = {"L": 0.0, "S": None, "LS1": 1.0, "LS3": 3.0, "LS1b": 1.0}[arm]
    torch.manual_seed(H.SEED + 100 + (1 if arm == "LS1b" else 0))
    net = torch.nn.Sequential(torch.nn.Linear(XT.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, H.NP)).double()
    net.load_state_dict(src["state"])
    opt = torch.optim.Adam(net.parameters(), LR0, weight_decay=1e-4)
    n_steps = DECAY_EPOCHS * int(np.ceil(len(tr) / H.BATCH))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: max(0.0, 1 - k / n_steps))
    ucache = {}

    def terms(b):
        c = torch.nn.functional.softplus(net(XT[b]))
        cn = c / c.amax(1, keepdim=True)
        lab = ((cn - LT[b]) ** 2).mean(1).mean()
        if arm == "L":
            return lab, None, 0
        u0 = torch.stack([ucache[j] for j in b]) if all(j in ucache for j in b) else None
        mis, ok, u = H._hb(cn, tb(b), u0)
        for j, uj, okj in zip(b, u.detach(), ok):
            if bool(okj):
                ucache[j] = uj
            else:
                ucache.pop(j, None)
        okf = ok.to(mis.dtype)
        return lab, (mis * okf).sum() / okf.sum().clamp_min(1), int((~ok).sum())

    def loss(lab, s):
        if arm == "L":
            return lab
        if arm == "S":
            return s
        return lab / L0 + w_s * s / S0
    print(f"{tk} {arm} decay: from D-243's best (held {float(z0['best']):.4f}), {DECAY_EPOCHS} epochs, {n_steps} steps", flush=True)
    rng = np.random.default_rng([H.SEED, 100 + H.ARMS.index(arm)])
    log = []
    for ep in range(DECAY_EPOCHS):
        t0 = time.time()
        net.train()
        fails = 0
        perm = rng.permutation(tr)
        for s in range(0, len(perm), H.BATCH):
            lab, sp, nf = terms(perm[s:s + H.BATCH])
            fails += nf
            opt.zero_grad()
            loss(lab, sp).backward()
            opt.step()
            sched.step()
        net.eval()
        vl = vlab = vsp = 0.0
        vf = 0
        with torch.no_grad():
            for s in range(0, len(va), H.BATCH):
                b = va[s:s + H.BATCH]
                lab, sp, nf = terms(b)
                vl += float(loss(lab, sp)) * len(b)
                vlab += float(lab) * len(b)
                vsp += (float(sp) if sp is not None else np.nan) * len(b)
                vf += nf
        n = len(va)
        log.append([vl / n, vlab / n, vsp / n, fails, vf])
        print(f"  {tk} {arm} decay epoch {ep + 1}: held {vl / n:.4f} (shape {vlab / n:.4f}, spectrum {vsp / n:.2f} dB), "
              f"failed solves {fails} / {vf}, lr {sched.get_last_lr()[0]:.1e}, {time.time() - t0:.0f} s", flush=True)
    net.eval()
    est = {}
    with torch.no_grad():
        for v in H.VERSIONS:
            Xe = H._inputs(tk, v)
            ok_e = np.all(np.isfinite(H.Q._arm_X("eval", f"H_{tk}")), 1) if v == "stationary" else np.isfinite(Xe[:, 0])
            XE = torch.from_numpy(np.nan_to_num((np.where(ok_e[:, None], Xe, 0) - mx) / sx).astype(np.float64))
            e = torch.nn.functional.softplus(net(XE)).numpy()
            e[~ok_e] = np.nan
            est[v] = e
    torch.save({"state": net.state_dict(), "mx": mx, "sx": sx}, H.CACHE / f"head_{tk}_{arm}.pt")
    np.savez(out, **{f"est_{v}": e for v, e in est.items()}, log=np.array(log), epochs=len(log),
             best=log[-1][0], L0=L0, S0=S0, from_best=float(z0["best"]))
    print(f"head {tk} {arm} decayed: final held {log[-1][0]:.4f} (D-243 best {float(z0['best']):.4f})", flush=True)


def relabel():
    """Rename the report and mark it reported only."""
    for ext in ("txt", "json"):
        f = H.REP / f"d243.{ext}"
        if f.exists():
            g = H.REP / f"d243_decay.{ext}"
            txt = f.read_text(encoding="utf-8")
            if ext == "txt":
                txt = ("D-243 amendment 1: decay stage from each head's best weights. REPORTED ONLY: the reading line "
                       "below applies D-243's rule to the decayed heads for comparison and decides nothing.\n\n" + txt)
            g.write_text(txt, encoding="utf-8")
            f.unlink()


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "decay":
        decay(sys.argv[2], sys.argv[3])
    else:
        {"prep": prep, "relabel": relabel}[cmd]()
