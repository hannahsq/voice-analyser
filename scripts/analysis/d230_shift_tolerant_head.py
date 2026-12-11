r"""D-230: D-229's best head (PCA output, K+T with the flow cycle; H) trained with a banded soft-DTW divergence instead
of MAE, so a closure a few points early or late costs little. See decisions.md D-230.

    python d230_shift_tolerant_head.py heads INPUT [ARM]  (CPU: the arms (or one) on one input: KT (with the flow
                                                      cycle), H_bi1, H_bi2)
    python d230_shift_tolerant_head.py score          (CPU pool: re-render at each clip's true pressure and peak; reported)
    python d230_shift_tolerant_head.py report

Arms:
    A     D-229's Apc (PCA output, MAE on the area), retrained here
    A2    A with a second initialisation seed (noise floor)
    S4    as A, the loss the soft-DTW divergence with a band of +-4 points (3 % of the cycle)
    S8    as S4, band +-8 points (6 %)
Soft-DTW (Cuturi and Blondel 2017) with absolute-difference local costs and gamma 0.01, as a divergence
(Blondel, Mensch and Vert 2021: sdtw(x, y) - (sdtw(x, x) + sdtw(y, y)) / 2), divided by the cycle length.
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
import d225_hb_pulse_head as R  # noqa: E402
import d227_true_area_head as T7  # noqa: E402
import d228_unnormalised_head as D8  # noqa: E402
import d229_derivative_head as D9  # noqa: E402

CACHE = Path(os.environ.get("D230_CACHE", ROOT / "cache/d230"))
REP = Path(os.environ.get("D230_REP", ROOT / "reports/analysis/d230"))
WORKERS = int(os.environ.get("D230_WORKERS", "24"))
THREADS = int(os.environ.get("D230_THREADS", "8"))
MAX_EPOCHS = int(os.environ.get("D230_EPOCHS", "60"))
SMOKE_N = int(os.environ["D230_SMOKE_N"]) if "D230_SMOKE_N" in os.environ else None
SEED = 230
NPC = 8
GAMMA = 0.01
BANDS = {"S4": 4, "S8": 8}
ARMS = ("A", "A2", "S4", "S8")
D_CLOSE, D_RMS_WORSE, D_OQ = 0.05, 0.005, 0.05
N_BOOT = 1000
BIG = 1e8


# ---------------------------------------------------------------- soft-DTW

def sdtw(x, y, gamma=GAMMA, band=None):
    """Batched soft-DTW between rows of x and y (B, N), absolute-difference costs, optional Sakoe-Chiba band; computed
    over anti-diagonals so autograd needs no in-place writes. Returns (B,)."""
    import torch
    B, N = x.shape
    C = (x[:, :, None] - y[:, None, :]).abs()
    if band is not None:
        i = torch.arange(N, device=x.device)
        C = C + BIG * ((i[:, None] - i[None, :]).abs() > band).to(C.dtype)
    Cp = torch.cat([torch.full((B, 1, N + 1), BIG, dtype=x.dtype),
                    torch.cat([torch.full((B, N, 1), BIG, dtype=x.dtype), C], 2)], 1)
    ii = torch.arange(N + 1)
    big = torch.full((B, 1), BIG, dtype=x.dtype)
    d2 = torch.cat([torch.zeros((B, 1), dtype=x.dtype), torch.full((B, N), BIG, dtype=x.dtype)], 1)  # d = 0
    d1 = torch.full((B, N + 1), BIG, dtype=x.dtype)  # d = 1
    for d in range(2, 2 * N + 1):
        jj = d - ii
        valid = (jj >= 1) & (jj <= N) & (ii >= 1)
        cd = Cp[:, ii, jj.clamp(0, N)]
        cd = torch.where(valid[None, :], cd, torch.full_like(cd, BIG))
        diag = torch.cat([big, d2[:, :-1]], 1)   # R[i-1, j-1]
        up = torch.cat([big, d1[:, :-1]], 1)     # R[i-1, j]
        left = d1                                 # R[i, j-1]
        S = torch.stack([diag, up, left], 0)
        sm = -gamma * torch.logsumexp(-S / gamma, 0)
        new = torch.where(valid[None, :], cd + sm, torch.full_like(cd, BIG))
        d2, d1 = d1, new
    return d1[:, N]


def sdtw_div(x, y, band):
    import torch
    with torch.no_grad():
        yy = sdtw(y, y, band=band)
    return (sdtw(x, y, band=band) - 0.5 * sdtw(x, x, band=band) - 0.5 * yy) / x.shape[1]


# ---------------------------------------------------------------- heads

def heads(inp, only=None):
    import torch
    torch.set_num_threads(THREADS)
    CACHE.mkdir(parents=True, exist_ok=True)
    mt, me = P._meta("train"), P._meta("eval")
    Tt = T7._truth("train")["area"]
    Xt, Xe = D9._X("train", inp), D9._X("eval", inp)
    X0 = Q._arm_X("train", inp)
    ok_t = mt["valid"] & np.all(np.isfinite(X0), 1) & np.all(np.isfinite(Tt), 1)
    ok_e = me["valid"] & np.all(np.isfinite(Q._arm_X("eval", inp)), 1)
    tr, va = Q._split(ok_t)
    mx, sx = Q._std(Xt[tr])
    t_mean = np.nanmean(Tt[tr], 0)
    _, _, Vt = np.linalg.svd(Tt[tr] - t_mean, full_matrices=False)
    V = torch.from_numpy(np.ascontiguousarray(Vt[:NPC]))
    M0 = torch.from_numpy(t_mean)
    XT = torch.from_numpy(np.nan_to_num((Xt - mx) / sx).astype(np.float64))
    XE = torch.from_numpy(np.nan_to_num((np.where(ok_e[:, None], Xe, 0) - mx) / sx).astype(np.float64))
    TT = torch.from_numpy(np.nan_to_num(Tt))
    for arm in ARMS:
        outp = CACHE / f"head_{inp}_{arm}.npz"
        if outp.exists() or (only and arm != only):
            continue
        torch.manual_seed(R.SEED + 1 if arm == "A2" else R.SEED)
        net = torch.nn.Sequential(torch.nn.Linear(XT.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, NPC)).double()
        with torch.no_grad():
            net[-1].weight.mul_(0.1)
            net[-1].bias.zero_()
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        band = BANDS.get(arm)

        def batch_loss(b):
            c = M0 + net(XT[b]) @ V
            if band is None:
                return (c - TT[b]).abs().mean(1).mean()
            return sdtw_div(c, TT[b], band).mean()
        best, state, wait, log = np.inf, None, 0, []
        rng = np.random.default_rng([R.SEED, R.LOSSES.index("L")])
        for ep in range(MAX_EPOCHS):
            t0 = time.time()
            net.train()
            perm = rng.permutation(tr)
            for s in range(0, len(perm), R.BATCH):
                loss = batch_loss(perm[s:s + R.BATCH])
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = sum(float(batch_loss(va[s:s + R.BATCH])) * len(va[s:s + R.BATCH])
                        for s in range(0, len(va), R.BATCH)) / len(va)
            log.append(v)
            print(f"  {inp} {arm} epoch {ep + 1}: held {v:.6f}, {time.time() - t0:.1f} s", flush=True)
            if not np.isfinite(best) or v < best - 1e-4 * abs(best):
                best, wait = v, 0
                state = {k: x.detach().clone() for k, x in net.state_dict().items()}
            else:
                wait += 1
                if wait >= R.PATIENCE:
                    break
        net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            est = (M0 + net(XE) @ V).numpy()
        est[~ok_e] = np.nan
        np.savez(outp, est=est, log=np.array(log), epochs=len(log), best=best)
        print(f"head {inp} {arm}: {len(log)} epochs, best held {best:.6f}", flush=True)


def _all():
    return {f"{i}_{a}": np.load(CACHE / f"head_{i}_{a}.npz")["est"] for i in R.INPUTS for a in ARMS}


# ---------------------------------------------------------------- score (reported only)

def _score_one(args):
    i, pulses = args
    out = CACHE / "score" / f"{i:05d}.json"
    if out.exists():
        return
    d9 = P._d9(P.SETS["eval"][0])
    d = d9._draw(i)
    _, y, resp, g, _ = d9.make_clip(d)
    y = np.asarray(y, np.float64)
    peak = float(np.load(T7.CACHE / "truth_eval.npz")["peak"][i])
    res = {}
    for k, c in pulses.items():
        if c is None or not np.all(np.isfinite(c)) or np.max(c) <= 0:
            res[k] = None
            continue
        res[k] = P.misfit(y, P.rerender(P.area_from(c, d["f0"], len(y), peak), resp, g, len(y)), d["f0"])["all"]
    out.write_text(json.dumps(res))


def score():
    me = P._meta("eval")
    E = _all()
    H = {k: D8._shape(v) for k, v in E.items()}
    ok = {k: np.all(np.isfinite(v), 1) for k, v in E.items()}
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    jobs = [(int(i), {k: (v[i] if ok[k][i] else None) for k, v in H.items()})
            for i in np.flatnonzero(me["valid"])[:SMOKE_N] if not (CACHE / "score" / f"{int(i):05d}.json").exists()]
    with ProcessPoolExecutor(WORKERS) as ex:
        list(ex.map(_score_one, jobs, chunksize=4))
    print(f"score: {len(jobs)} clips", flush=True)


# ---------------------------------------------------------------- report

def report():
    REP.mkdir(parents=True, exist_ok=True)
    me = P._meta("eval")
    ids = np.flatnonzero(me["valid"])[:SMOKE_N]
    tru = T7._truth("eval")["area"][ids]
    oq_t, mn_t, lv_t = R.oq128(tru), tru.min(1), tru.mean(1)
    cr_t, ca_t = D9.closure(tru)
    S = {int(i): json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids}
    E = {k: v[ids] for k, v in _all().items()}
    E["KT_d229_Apc"] = np.load(D9.CACHE / "head_KT_Apc.npz")["est"][ids]
    H, lines = {}, [f"D-230: banded soft-DTW against MAE (PCA output). Evaluation clips {len(ids)}.",
                    "Against the true area: RMS (median); R^2 of open quotient, minimum / peak, mean level, log peak "
                    "closing rate; closing timing error (median, cycles); closing-rate ratio (median); re-render misfit "
                    "at the true pressure and peak (reported)", ""]
    for k, e in E.items():
        C = D8._shape(e)
        r = np.sqrt(np.mean((C - tru) ** 2, 1))
        cr, ca = D9.closure(C)
        mis = None if "d229" in k else np.array([S[i][k] if S[i].get(k) is not None else np.nan for i in ids])
        h = {"rms": float(np.median(r)), "r2_oq": P._r2(oq_t, R.oq128(C)), "r2_min": P._r2(mn_t, C.min(1)),
             "r2_level": P._r2(lv_t, C.mean(1)), "r2_close": P._r2(np.log(cr_t), np.log(np.maximum(cr, 1e-6))),
             "close_timing": float(np.median(np.abs((ca - ca_t + 0.5) % 1 - 0.5))),
             "close_ratio": float(np.median(cr / cr_t)), "misfit": P._med(mis) if mis is not None else None,
             "_r": r, "_lc": np.log(np.maximum(cr, 1e-6))}
        H[k] = h
        lines.append(f"{k}: RMS {h['rms']:.4f}; R^2 OQ {h['r2_oq']:.3f}, min {h['r2_min']:.3f}, level {h['r2_level']:.3f}, "
                     f"closing rate {h['r2_close']:.3f}; timing {h['close_timing']:.3f}; rate ratio {h['close_ratio']:.2f}"
                     + (f"; misfit {h['misfit']:.2f} dB" if h["misfit"] is not None else " (D-229)"))
    lines.append("")

    def paired(a, b, tag):
        x, y = H[a], H[b]
        d = x["_r"] - y["_r"]
        r = np.random.default_rng([SEED, len(a), len(b), tag])
        bs, bc = [], []
        for _ in range(N_BOOT):
            j = r.integers(0, len(d), len(d))
            bs.append(np.median(d[j]))
            bc.append(P._r2(np.log(cr_t[j]), x["_lc"][j]) - P._r2(np.log(cr_t[j]), y["_lc"][j]))
        return {"d": float(np.median(d)), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "d_oq": x["r2_oq"] - y["r2_oq"], "d_close": x["r2_close"] - y["r2_close"],
                "ci_close": [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))]}
    PR, rd = {}, {}
    for t, inp in enumerate(R.INPUTS):
        seed = paired(f"{inp}_A2", f"{inp}_A", t)
        thr = max(D_CLOSE, 2 * abs(seed["d_close"]))
        PR[f"{inp}_seed"] = {**seed, "threshold_close": thr}
        for s in BANDS:
            p = paired(f"{inp}_{s}", f"{inp}_A", t + 10 * (1 + list(BANDS).index(s)))
            p["closure"] = bool(p["d_close"] >= thr and p["ci_close"][0] > 0 and p["d"] <= D_RMS_WORSE
                                 and p["d_oq"] >= -D_OQ)
            PR[f"{inp}_{s}_vs_A"] = p
    PR["KT_A_vs_d229_Apc"] = paired("KT_A", "KT_d229_Apc", 40)
    lines.append("Paired RMS to the true area (median, 95 %), R^2 changes (open quotient; log closing rate, 95 %)")
    for k, p in PR.items():
        lines.append(f"  {k}: {p['d']:+.4f} [{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}], dOQ {p['d_oq']:+.3f}, dclose "
                     f"{p['d_close']:+.3f} [{p['ci_close'][0]:+.3f}, {p['ci_close'][1]:+.3f}]"
                     + (f" (closure threshold {p['threshold_close']:.3f})" if "threshold_close" in p else "")
                     + (f" -> closure {p['closure']}" if "closure" in p else ""))
    for s in BANDS:
        rd[s] = {"KT": PR[f"KT_{s}_vs_A"]["closure"],
                 "H": PR[f"H_bi1_{s}_vs_A"]["closure"] and PR[f"H_bi2_{s}_vs_A"]["closure"]}
    lines += ["", "READING (registered): the shift-tolerant loss helps the closure"]
    lines += [f"  {s}: K+T {v['KT']}, H (both seeds) {v['H']}" for s, v in rd.items()]
    for h in H.values():
        h.pop("_r"), h.pop("_lc")
    (REP / "d230.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d230.json").write_text(json.dumps({"heads": H, "paired": PR, "reading": rd}, indent=1, default=float),
                                   encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        heads(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        {"score": score, "report": report}[cmd]()
