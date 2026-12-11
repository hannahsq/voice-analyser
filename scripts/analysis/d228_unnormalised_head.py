r"""D-228: D-227's true-area heads without the max-normalisation in the loss, then a PCA output, MAE, and the
inverse-filtered flow cycle as an input. See decisions.md D-228.

    python d228_unnormalised_head.py heads INPUT    (CPU: the arms on one input: KT, H_bi1 or H_bi2)
    python d228_unnormalised_head.py score          (CPU pool: re-render at each clip's true pressure and peak; reported)
    python d228_unnormalised_head.py report

Arms (each differs from the one before it in one thing):
    T2      D-227's head and loss (max-normalised MSE, 128 points) with a second initialisation seed (noise floor)
    N       D-227's head, MSE against the peak-normalised target without normalising the output
    PC      as N, the output the training true areas' first 8 principal components (mean + coefficients @ basis)
    PCmae   as PC, mean absolute error
    PCflow  as PC, the input K+T plus one cycle of the inverse-filtered flow (K+T only: it needs the tract)
Targets, clips and inputs are D-227's (cache/d227, cache/d224); D-227's heads (T) are the reference.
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

CACHE = Path(os.environ.get("D228_CACHE", ROOT / "cache/d228"))
REP = Path(os.environ.get("D228_REP", ROOT / "reports/analysis/d228"))
WORKERS = int(os.environ.get("D228_WORKERS", "24"))
THREADS = int(os.environ.get("D228_THREADS", "10"))
MAX_EPOCHS = int(os.environ.get("D228_EPOCHS", "60"))
SMOKE_N = int(os.environ["D228_SMOKE_N"]) if "D228_SMOKE_N" in os.environ else None
SEED = 228
NPC = 8
D_MIN, D_OQ = 0.005, 0.02
N_BOOT = 1000
ARMS = ("T2", "N", "PC", "PCmae", "PCflow")


def arms_for(inp):
    return ARMS if inp == "KT" else ARMS[:-1]


# ---------------------------------------------------------------- inputs

def flow_cycle(which):
    """One cycle (128 points) of the glottal flow from the clip audio's harmonics divided by the radiation difference and
    the lip-flow response, DC removed, scaled to unit maximum magnitude, peak-centred. (n, 128); NaN rows for invalid."""
    D = np.load(R.CACHE / f"prep_{which}.npz")
    tc = np.load(ROOT / f"cache/d226/tgtc_{which}.npy")
    mask = np.nan_to_num(D["mask"])
    k = np.arange(1, R.KH + 1)
    om = 2 * np.pi * k[None, :] * np.nan_to_num(D["f0"])[:, None]
    Hk = np.where(np.isfinite(D["Hk"]), D["Hk"], 1)
    Uk = np.nan_to_num(tc) / ((1 - np.exp(-1j * om / P.FS)) * Hk) * mask
    Fc = np.zeros((len(Uk), P.NPT // 2 + 1), complex)
    Fc[:, 1:min(R.KH, P.NPT // 2) + 1] = Uk[:, :P.NPT // 2]
    f = np.fft.irfft(Fc, P.NPT, axis=1)
    f = Q.centre(f / np.maximum(np.abs(f).max(1, keepdims=True), 1e-30))
    f[~np.isfinite(D["f0"])] = np.nan
    return f


def _X(which, inp, arm):
    X = Q._arm_X(which, inp)
    return np.c_[X, flow_cycle(which)] if arm == "PCflow" else X


# ---------------------------------------------------------------- heads

def heads(inp):
    import torch
    torch.set_num_threads(THREADS)
    CACHE.mkdir(parents=True, exist_ok=True)
    mt, me = P._meta("train"), P._meta("eval")
    Tt = T7._truth("train")["area"]
    for arm in arms_for(inp):
        outp = CACHE / f"head_{inp}_{arm}.npz"
        if outp.exists():
            continue
        Xt, Xe = _X("train", inp, arm), _X("eval", inp, arm)
        # D-227's split (its clips: valid, finite K+T / H inputs and truth); the flow arm uses the same clips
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
        pc = arm.startswith("PC")
        torch.manual_seed(R.SEED + 1 if arm == "T2" else R.SEED)
        net = torch.nn.Sequential(torch.nn.Linear(XT.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, NPC if pc else P.NPT)).double()
        with torch.no_grad():
            net[-1].weight.mul_(0.1)
            if pc:
                net[-1].bias.zero_()  # the output starts at the mean true area
            else:
                net[-1].bias.copy_(torch.from_numpy(np.log(np.expm1(np.maximum(t_mean, 1e-3)))))
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)

        def out(X):
            z = net(X)
            return M0 + z @ V if pc else torch.nn.functional.softplus(z)

        def batch_loss(b):
            c = out(XT[b])
            if arm == "T2":
                c = c / c.amax(1, keepdim=True)
            d = c - TT[b]
            return (d.abs() if arm == "PCmae" else d * d).mean(1).mean()
        best, state, wait, log = np.inf, None, 0, []
        rng = np.random.default_rng([R.SEED, R.LOSSES.index("L")])  # D-225 / D-227's batch order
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
            if v < best - 1e-5 * (0.1 if arm == "PCmae" else 1):
                best, wait = v, 0
                state = {k: x.detach().clone() for k, x in net.state_dict().items()}
            else:
                wait += 1
                if wait >= R.PATIENCE:
                    break
        net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            est = out(XE).numpy()
        est[~ok_e] = np.nan
        np.savez(outp, est=est, log=np.array(log), epochs=len(log), best=best)
        print(f"head {inp} {arm}: {len(log)} epochs, best held {best:.5f}", flush=True)


def _shape(E):
    """Estimates as peak-normalised, peak-centred non-negative pulses (as every head is scored)."""
    E = np.maximum(np.nan_to_num(E, nan=0.0), 0)
    E = E / np.maximum(E.max(1, keepdims=True), 1e-12)
    return Q.centre(E)


def _all():
    H = {f"{i}_T": np.load(T7.CACHE / f"head_{i}_T.npz")["est"] for i in R.INPUTS}
    H.update({f"{i}_{a}": np.load(CACHE / f"head_{i}_{a}.npz")["est"] for i in R.INPUTS for a in arms_for(i)})
    return H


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
    H = {k: _shape(v) for k, v in _all().items() if not k.endswith("_T")}  # D-227's T heads were scored in D-227
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    ok = {k: np.all(np.isfinite(np.load(CACHE / f"head_{k}.npz")["est"]), 1) for k in H}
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
    oq_t, mn_t = R.oq128(tru), tru.min(1)
    f0 = me["f0"][ids]
    thirds = [(f0 >= a) & (f0 < b + 1e-9) for a, b in zip(P.F0_EDGES[:-1], P.F0_EDGES[1:])]
    S = {int(i): json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids}
    S7 = {int(i): json.loads((T7.CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids}
    E = _all()
    rng = np.random.default_rng([SEED, 1])
    H, lines = {}, [f"D-228: true-area heads without max-normalisation, a PCA output, MAE and the flow cycle. "
                    f"Evaluation clips {len(ids)}.", "Against the true area: RMS (median), open quotient R^2, minimum / "
                    "peak R^2; re-render misfit at the true pressure and peak (reported)", ""]
    for inp in R.INPUTS:
        for arm in ("T",) + arms_for(inp):
            k = f"{inp}_{arm}"
            C = _shape(E[k][ids])
            r = np.sqrt(np.mean((C - tru) ** 2, 1))
            src = S7 if arm == "T" else S
            mis = np.array([src[i][f"{inp}_true" if arm == "T" else k] if src[i].get(f"{inp}_true" if arm == "T" else k)
                            is not None else np.nan for i in ids])
            h = {"rms": float(np.median(r)), "r2_oq": P._r2(oq_t, R.oq128(C)), "r2_min": P._r2(mn_t, C.min(1)),
                 "rms_by_f0": [float(np.median(r[m])) for m in thirds], "misfit": P._med(mis), "_r": r,
                 "_oq": R.oq128(C)}
            H[k] = h
            lines.append(f"{inp} {arm}: RMS {h['rms']:.4f}; open quotient R^2 {h['r2_oq']:.3f}; minimum / peak R^2 "
                         f"{h['r2_min']:.3f}; misfit {h['misfit']:.2f} dB; RMS by f0 third "
                         + ", ".join(f"{v:.3f}" for v in h["rms_by_f0"]))
        lines.append("")

    def paired(inp, a, b):
        x, y = H[f"{inp}_{a}"], H[f"{inp}_{b}"]
        d = x["_r"] - y["_r"]
        r = np.random.default_rng([SEED, ARMS.index(a) if a in ARMS else 9, R.INPUTS.index(inp)])
        bs = [np.median(d[r.integers(0, len(d), len(d))]) for _ in range(N_BOOT)]
        return {"d": float(np.median(d)), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "d_oq": x["r2_oq"] - y["r2_oq"]}
    PR, rd = {}, {}
    for inp in R.INPUTS:
        noise = abs(paired(inp, "T2", "T")["d"])
        thr = max(D_MIN, 2 * noise)
        PR[f"{inp}_seed"] = {**paired(inp, "T2", "T"), "threshold": thr}
        for a, b in (("N", "T"), ("PC", "N"), ("PCmae", "PC")) + ((("PCflow", "PC"),) if inp == "KT" else ()):
            p = paired(inp, a, b)
            p["helps"] = bool(p["d"] <= -thr and p["ci"][1] < 0 and p["d_oq"] >= -D_OQ)
            PR[f"{inp}_{a}_vs_{b}"] = p
    lines.append("Paired RMS to the true area (median, 95 % bootstrap), open quotient R^2 change; threshold max(0.005, twice "
                 "the seed gap)")
    for k, p in PR.items():
        lines.append(f"  {k}: {p['d']:+.4f} [{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}], dOQ {p['d_oq']:+.3f}"
                     + (f" (threshold {p['threshold']:.4f})" if "threshold" in p else f" -> {'helps' if p['helps'] else 'no'}"))
    for step in ("N_vs_T", "PC_vs_N", "PCmae_vs_PC"):
        rd[step] = {"KT": PR[f"KT_{step}"]["helps"], "H": PR[f"H_bi1_{step}"]["helps"] and PR[f"H_bi2_{step}"]["helps"]}
    rd["PCflow_vs_PC"] = {"KT": PR["KT_PCflow_vs_PC"]["helps"]}
    lines += ["", "READING (registered): helps on K+T / on H (both seeds)"]
    lines += [f"  {k}: K+T {v['KT']}" + (f", H {v['H']}" if "H" in v else "") for k, v in rd.items()]
    lines.append("  (ridge probes, feasibility, not a record: K+T 0.084, K+T + flow 0.079)")
    for h in H.values():
        h.pop("_r"), h.pop("_oq")
    (REP / "d228.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d228.json").write_text(json.dumps({"heads": H, "paired": PR, "reading": rd}, indent=1, default=float),
                                   encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        heads(sys.argv[2])
    else:
        {"score": score, "report": report}[cmd]()
