r"""D-229: the true-area head fitted as a zero-mean derivative plus a level, integrated, against the area fitted directly
(MAE throughout). See decisions.md D-229.

    python d229_derivative_head.py heads INPUT    (CPU: the arms on one input: KT (with the flow cycle), H_bi1 or H_bi2)
    python d229_derivative_head.py score          (CPU pool: re-render at each clip's true pressure and peak; reported)
    python d229_derivative_head.py report

Arms:
    Apc   D-228's PCmae (8 PCA components, MAE on the area); on K+T with D-228's flow cycle added to the input
    Af    as Apc, the output 128 free points (linear, starting at the mean true area)
    Af2   Af with a second initialisation seed (noise floor)
    D     as Af, the output a 128-point derivative g (made zero-mean) and a level; the area is the level plus the
          running sum of g, its mean removed; MAE on g against the target's circular first difference, plus MAE on the
          level against the target's mean, each divided by the mean predictor's value on the training clips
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

CACHE = Path(os.environ.get("D229_CACHE", ROOT / "cache/d229"))
REP = Path(os.environ.get("D229_REP", ROOT / "reports/analysis/d229"))
WORKERS = int(os.environ.get("D229_WORKERS", "24"))
THREADS = int(os.environ.get("D229_THREADS", "10"))
MAX_EPOCHS = int(os.environ.get("D229_EPOCHS", "60"))
SMOKE_N = int(os.environ["D229_SMOKE_N"]) if "D229_SMOKE_N" in os.environ else None
SEED = 229
NPC = 8
ARMS = ("Apc", "Af", "Af2", "D")
D_MIN, D_OQ, D_CLOSE = 0.005, 0.02, 0.05
N_BOOT = 1000


def closure(C):
    """Peak closing rate (max of -dA/dphase, peak-normalised area, per cycle) and its phase after the peak (cycles)."""
    d = np.roll(C, -1, 1) - C
    j = np.argmax(-d, 1)
    return -d[np.arange(len(C)), j] * C.shape[1], ((j - np.argmax(C, 1)) % C.shape[1]) / C.shape[1]


def _X(which, inp):
    return D8._X(which, inp, "PCflow" if inp == "KT" else "PC")


# ---------------------------------------------------------------- heads

def heads(inp):
    import torch
    torch.set_num_threads(THREADS)
    CACHE.mkdir(parents=True, exist_ok=True)
    mt, me = P._meta("train"), P._meta("eval")
    Tt = T7._truth("train")["area"]
    Xt, Xe = _X("train", inp), _X("eval", inp)
    X0 = Q._arm_X("train", inp)
    ok_t = mt["valid"] & np.all(np.isfinite(X0), 1) & np.all(np.isfinite(Tt), 1)  # D-227 / D-228's clips and split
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
    dT = torch.roll(TT, -1, 1) - TT
    lv = TT.mean(1)
    # the derivative arm's scales: the mean predictor's MAE on the training clips
    trt = torch.from_numpy(tr)
    dmean = torch.roll(M0, -1) - M0
    D0 = float((dT[trt] - dmean).abs().mean())
    L0 = float((lv[trt] - lv[trt].mean()).abs().mean())
    print(f"{inp}: {len(tr)} training clips, {len(va)} held; D0 {D0:.5f}, L0 {L0:.5f}", flush=True)
    for arm in ARMS:
        outp = CACHE / f"head_{inp}_{arm}.npz"
        if outp.exists():
            continue
        torch.manual_seed(R.SEED + 1 if arm == "Af2" else R.SEED)
        nout = {"Apc": NPC, "Af": P.NPT, "Af2": P.NPT, "D": P.NPT + 1}[arm]
        net = torch.nn.Sequential(torch.nn.Linear(XT.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, nout)).double()
        with torch.no_grad():
            net[-1].weight.mul_(0.1)
            if arm == "Apc":
                net[-1].bias.zero_()
            elif arm == "D":
                net[-1].bias.copy_(torch.cat([dmean, M0.mean()[None]]))
            else:
                net[-1].bias.copy_(M0)
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)

        def fwd(X):
            z = net(X)
            if arm == "Apc":
                return M0 + z @ V, None, None
            if arm == "D":
                g = z[:, :P.NPT] - z[:, :P.NPT].mean(1, keepdim=True)
                S = torch.cat([torch.zeros_like(g[:, :1]), torch.cumsum(g, 1)[:, :-1]], 1)
                return z[:, P.NPT:] + S - S.mean(1, keepdim=True), g, z[:, P.NPT]
            return z, None, None

        def batch_loss(b):
            c, g, l = fwd(XT[b])
            if arm == "D":
                return (g - dT[b]).abs().mean(1).mean() / D0 + (l - lv[b]).abs().mean() / L0
            return (c - TT[b]).abs().mean(1).mean()
        best, state, wait, log = np.inf, None, 0, []
        rng = np.random.default_rng([R.SEED, R.LOSSES.index("L")])  # D-225 to D-228's batch order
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
            print(f"  {inp} {arm} epoch {ep + 1}: held {v:.5f}, {time.time() - t0:.1f} s", flush=True)
            if v < best * (1 - 1e-4):
                best, wait = v, 0
                state = {k: x.detach().clone() for k, x in net.state_dict().items()}
            else:
                wait += 1
                if wait >= R.PATIENCE:
                    break
        net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            est = fwd(XE)[0].numpy()
        est[~ok_e] = np.nan
        np.savez(outp, est=est, log=np.array(log), epochs=len(log), best=best)
        print(f"head {inp} {arm}: {len(log)} epochs, best held {best:.5f}", flush=True)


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
    cr_t, ca_t = closure(tru)
    S = {int(i): json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids}
    E = {k: v[ids] for k, v in _all().items()}
    E.update({f"KT_d228_{a}": np.load(D8.CACHE / f"head_KT_{a}.npz")["est"][ids] for a in ("PCmae", "PCflow")})
    H, lines = {}, [f"D-229: derivative + level against the area (MAE). Evaluation clips {len(ids)}.",
                    "Against the true area: RMS (median); R^2 of open quotient, minimum / peak, mean level, log peak "
                    "closing rate; closing timing error (median, cycles); closing-rate ratio (median); re-render misfit "
                    "at the true pressure and peak (reported)", ""]
    for k, e in E.items():
        C = D8._shape(e)
        r = np.sqrt(np.mean((C - tru) ** 2, 1))
        cr, ca = closure(C)
        mis = np.array([S[i][k] if S[i].get(k) is not None else np.nan for i in ids]) if "d228" not in k else None
        h = {"rms": float(np.median(r)), "r2_oq": P._r2(oq_t, R.oq128(C)), "r2_min": P._r2(mn_t, C.min(1)),
             "r2_level": P._r2(lv_t, C.mean(1)), "r2_close": P._r2(np.log(cr_t), np.log(np.maximum(cr, 1e-6))),
             "close_timing": float(np.median(np.abs((ca - ca_t + 0.5) % 1 - 0.5))),
             "close_ratio": float(np.median(cr / cr_t)), "misfit": P._med(mis) if mis is not None else None,
             "_r": r, "_oq": R.oq128(C), "_lc": np.log(np.maximum(cr, 1e-6))}
        H[k] = h
        lines.append(f"{k}: RMS {h['rms']:.4f}; R^2 OQ {h['r2_oq']:.3f}, min {h['r2_min']:.3f}, level {h['r2_level']:.3f}, "
                     f"closing rate {h['r2_close']:.3f}; timing {h['close_timing']:.3f}; rate ratio {h['close_ratio']:.2f}"
                     + (f"; misfit {h['misfit']:.2f} dB" if h["misfit"] is not None else " (D-228)"))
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
    PR = {}
    for t, inp in enumerate(R.INPUTS):
        seed = paired(f"{inp}_Af2", f"{inp}_Af", t)
        thr = max(D_MIN, 2 * abs(seed["d"]))
        PR[f"{inp}_seed"] = {**seed, "threshold": thr}
        p = paired(f"{inp}_D", f"{inp}_Af", t + 10)
        p["shape"] = bool(p["d"] <= -thr and p["ci"][1] < 0 and p["d_oq"] >= -D_OQ)
        p["closure"] = bool(p["d_close"] >= D_CLOSE and p["ci_close"][0] > 0)
        PR[f"{inp}_D_vs_Af"] = p
        PR[f"{inp}_Af_vs_Apc"] = paired(f"{inp}_Af", f"{inp}_Apc", t + 20)
    PR["KT_Apc_vs_d228_PCmae"] = paired("KT_Apc", "KT_d228_PCmae", 30)
    lines.append("Paired RMS to the true area (median, 95 %), R^2 changes (open quotient; log closing rate, 95 %)")
    for k, p in PR.items():
        lines.append(f"  {k}: {p['d']:+.4f} [{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}], dOQ {p['d_oq']:+.3f}, dclose "
                     f"{p['d_close']:+.3f} [{p['ci_close'][0]:+.3f}, {p['ci_close'][1]:+.3f}]"
                     + (f" (threshold {p['threshold']:.4f})" if "threshold" in p else "")
                     + (f" -> shape {p['shape']}, closure {p['closure']}" if "shape" in p else ""))
    rd = {"KT": {q: PR[f"KT_D_vs_Af"][q] for q in ("shape", "closure")},
          "H": {q: PR["H_bi1_D_vs_Af"][q] and PR["H_bi2_D_vs_Af"][q] for q in ("shape", "closure")}}
    lines += ["", "READING (registered): the derivative fit helps the shape / the closure",
              f"  K+T: shape {rd['KT']['shape']}, closure {rd['KT']['closure']}",
              f"  H (both seeds): shape {rd['H']['shape']}, closure {rd['H']['closure']}"]
    for h in H.values():
        for q in ("_r", "_oq", "_lc"):
            h.pop(q)
    (REP / "d229.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d229.json").write_text(json.dumps({"heads": H, "paired": PR, "reading": rd}, indent=1, default=float),
                                   encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        heads(sys.argv[2])
    else:
        {"score": score, "report": report}[cmd]()
