r"""D-227: D-225's L head trained on the area each clip was rendered from (the true area), not D-210's convention label.
Does a head resolve D-209's ambiguity from the training prior? See decisions.md D-227.

    python d227_true_area_head.py truth          (CPU pool: each clip's true area cycle, peak and pressure)
    python d227_true_area_head.py heads INPUT    (CPU: the L head on the true area; INPUT KT, H_bi1 or H_bi2)
    python d227_true_area_head.py score          (CPU pool: re-render at each clip's true pressure and peak)
    python d227_true_area_head.py report

Clips are D-223's (cache/d223), inputs D-224's arms (cache/d224); D-225's label-trained L heads (cache/d225) are the
reference.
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

CACHE = Path(os.environ.get("D227_CACHE", ROOT / "cache/d227"))
REP = Path(os.environ.get("D227_REP", ROOT / "reports/analysis/d227"))
WORKERS = int(os.environ.get("D227_WORKERS", "24"))
THREADS = int(os.environ.get("D227_THREADS", "10"))
MAX_EPOCHS = int(os.environ.get("D227_EPOCHS", "60"))
SMOKE_N = int(os.environ["D227_SMOKE_N"]) if "D227_SMOKE_N" in os.environ else None
SEED = 227
D_RMS = 0.02
N_BOOT = 1000


# ---------------------------------------------------------------- truth

def _truth_one(args):
    which, i = args
    d9 = P._d9(P.SETS[which][0])
    d = d9._draw(i)
    area, _, _, g, _ = d9.make_clip(d)
    sl = slice(int(P.WIN[0] * P.FS), int(P.WIN[1] * P.FS))
    cy = P.cycle(np.asarray(area, float)[sl], d["f0"])
    c = P.resample(cy)
    return Q.centre((c / c.max())[None])[0], float(c.max()), float(g.pressure)


def truth():
    CACHE.mkdir(parents=True, exist_ok=True)
    for which, (_, n) in P.SETS.items():
        out = CACHE / f"truth_{which}.npz"
        if out.exists():
            continue
        ids = [int(i) for i in np.flatnonzero(P._meta(which)["valid"])][:SMOKE_N]
        with ProcessPoolExecutor(WORKERS) as ex:
            rows = list(ex.map(_truth_one, [(which, i) for i in ids], chunksize=8))
        A, pk, pr = np.full((n, P.NPT), np.nan), np.full(n, np.nan), np.full(n, np.nan)
        for i, (a, p, q) in zip(ids, rows):
            A[i], pk[i], pr[i] = a, p, q
        np.savez(out, area=A, peak=pk, pressure=pr)
        print(f"truth {which}: {len(ids)} clips", flush=True)


def _truth(which):
    return dict(np.load(CACHE / f"truth_{which}.npz"))


# ---------------------------------------------------------------- heads

def heads(inp):
    """D-225's L head and training exactly, the target the true area (peak-normalised, peak-centred)."""
    import torch
    torch.set_num_threads(THREADS)
    outp = CACHE / f"head_{inp}_T.npz"
    if outp.exists():
        return
    mt, me = P._meta("train"), P._meta("eval")
    Xt, Xe = Q._arm_X("train", inp), Q._arm_X("eval", inp)
    Tt = _truth("train")["area"]
    ok_t = mt["valid"] & np.all(np.isfinite(Xt), 1) & np.all(np.isfinite(Tt), 1)
    ok_e = me["valid"] & np.all(np.isfinite(Xe), 1)
    tr, va = Q._split(ok_t)
    mx, sx = Q._std(Xt[tr])
    t_mean = np.nanmean(Tt[tr], 0)
    print(f"{inp}: {len(tr)} training clips, {len(va)} held", flush=True)
    XT = torch.from_numpy(((Xt - mx) / sx).astype(np.float64))
    XE = torch.from_numpy(((np.where(ok_e[:, None], Xe, 0) - mx) / sx).astype(np.float64))
    TT = torch.from_numpy(np.nan_to_num(Tt))
    torch.manual_seed(R.SEED)  # D-225's initialisation
    net = torch.nn.Sequential(torch.nn.Linear(XT.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, P.NPT)).double()
    with torch.no_grad():
        net[-1].weight.mul_(0.1)
        net[-1].bias.copy_(torch.from_numpy(np.log(np.expm1(np.maximum(t_mean, 1e-3)))))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)

    def batch_loss(b):
        c = torch.nn.functional.softplus(net(XT[b]))
        return ((c / c.amax(1, keepdim=True) - TT[b]) ** 2).mean(1).mean()
    best, state, wait, log = np.inf, None, 0, []
    rng = np.random.default_rng([R.SEED, R.LOSSES.index("L")])  # D-225's L batch order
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
            v = sum(float(batch_loss(va[s:s + R.BATCH])) * len(va[s:s + R.BATCH]) for s in range(0, len(va), R.BATCH)) / len(va)
        log.append(v)
        print(f"  {inp} T epoch {ep + 1}: held {v:.5f}, {time.time() - t0:.1f} s", flush=True)
        if v < best - 1e-5:
            best, wait = v, 0
            state = {k: x.detach().clone() for k, x in net.state_dict().items()}
        else:
            wait += 1
            if wait >= R.PATIENCE:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        est = torch.nn.functional.softplus(net(XE)).numpy()
    est[~ok_e] = np.nan
    np.savez(outp, est=est, log=np.array(log), epochs=len(log), best=best)
    print(f"head {inp} T: {len(log)} epochs, best held {best:.5f}", flush=True)


# ---------------------------------------------------------------- score

def _score_one(args):
    i, pulses = args
    out = CACHE / "score" / f"{i:05d}.json"
    if out.exists():
        return
    d9 = P._d9(P.SETS["eval"][0])
    d = d9._draw(i)
    _, y, resp, g, _ = d9.make_clip(d)  # g at the clip's true pressure
    y = np.asarray(y, np.float64)
    peak = float(np.load(CACHE / "truth_eval.npz")["peak"][i])
    res = {}
    for k, c in pulses.items():
        if c is None or not np.all(np.isfinite(c)) or np.max(c) <= 0:
            res[k] = None
            continue
        res[k] = P.misfit(y, P.rerender(P.area_from(c, d["f0"], len(y), peak), resp, g, len(y)), d["f0"])["all"]
    out.write_text(json.dumps(res))


def _heads():
    H = {f"{i}_label": np.load(R.CACHE / f"head_{i}_L.npz")["est"] for i in R.INPUTS}
    H.update({f"{i}_true": np.load(CACHE / f"head_{i}_T.npz")["est"] for i in R.INPUTS})
    return H


def score():
    me = P._meta("eval")
    T, Tt = _truth("eval"), _truth("train")
    H = _heads()
    null = np.nanmean(Tt["area"][P._meta("train")["valid"]], 0)
    lab = Q.centre(np.nan_to_num(me["label"].astype(float)))
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in np.flatnonzero(me["valid"])[:SMOKE_N]:
        if (CACHE / "score" / f"{int(i):05d}.json").exists():
            continue
        p = {k: (v[i] if np.all(np.isfinite(v[i])) else None) for k, v in H.items()}
        p.update(true=T["area"][i], null=null, label=lab[i])
        jobs.append((int(i), p))
    with ProcessPoolExecutor(WORKERS) as ex:
        list(ex.map(_score_one, jobs, chunksize=4))
    print(f"score: {len(jobs)} clips", flush=True)


# ---------------------------------------------------------------- report

def report():
    REP.mkdir(parents=True, exist_ok=True)
    me = P._meta("eval")
    ids = np.flatnonzero(me["valid"])[:SMOKE_N]
    T = _truth("eval")
    tru = T["area"][ids]
    lab = Q.centre(me["label"][ids].astype(float))
    lab = lab / lab.max(1, keepdims=True)
    S = {int(i): json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids}
    col = lambda k: np.array([S[i][k] if S[i].get(k) is not None else np.nan for i in ids])
    rms = lambda a, b: np.sqrt(np.mean((a - b) ** 2, 1))
    oq_t, mn_t = R.oq128(tru), tru.min(1)
    f0 = me["f0"][ids]
    thirds = [(f0 >= a) & (f0 < b + 1e-9) for a, b in zip(P.F0_EDGES[:-1], P.F0_EDGES[1:])]
    rng = np.random.default_rng([SEED, 1])
    J = {"n": len(ids), "floor": P._med(col("true")), "null": P._med(col("null")), "label_at_true_p": P._med(col("label")),
         "label_rms_to_true": float(np.median(rms(lab, tru))), "label_r2_oq": P._r2(oq_t, R.oq128(lab)),
         "label_r2_min": P._r2(mn_t, lab.min(1))}
    lines = [f"D-227: the L head on the true area against D-225's on the convention label. Evaluation clips {len(ids)}.",
             f"Re-render at each clip's true pressure and true peak area: true area {J['floor']:.2f} dB (floor), training-mean "
             f"true area {J['null']:.2f} (null), convention label {J['label_at_true_p']:.2f}",
             f"Convention label against the true area: RMS {J['label_rms_to_true']:.3f}; open quotient R^2 {J['label_r2_oq']:.3f}; "
             f"minimum / peak R^2 {J['label_r2_min']:.3f}", ""]
    H, E = {}, _heads()
    for inp in R.INPUTS:
        for tg in ("label", "true"):
            k = f"{inp}_{tg}"
            e = np.maximum(E[k][ids], 0)
            en = Q.centre(np.nan_to_num(e / np.nanmax(e, 1, keepdims=True)))
            r_t, r_l = rms(en, tru), rms(en, lab)
            mis = col(k)
            h = {"rms_true": float(np.median(r_t)), "rms_label": float(np.median(r_l)), "r2_oq": P._r2(oq_t, R.oq128(en)),
                 "r2_min": P._r2(mn_t, en.min(1)), "misfit": P._med(mis), "misfit_ci": P._boot_med(mis, rng),
                 "rms_true_by_f0": [float(np.median(r_t[m])) for m in thirds], "_rt": r_t, "_en": en}
            if tg == "true":
                h["epochs"] = int(np.load(CACHE / f"head_{inp}_T.npz")["epochs"])
            H[k] = h
            lines.append(f"{inp} {tg}-trained: RMS to true {h['rms_true']:.3f} (to label {h['rms_label']:.3f}); open quotient "
                         f"R^2 {h['r2_oq']:.3f}; minimum / peak R^2 {h['r2_min']:.3f}; misfit {h['misfit']:.2f} dB "
                         f"(95 % {np.round(h['misfit_ci'], 2).tolist()}); RMS to true by f0 third "
                         + ", ".join(f"{v:.3f}" for v in h["rms_true_by_f0"]))
        lines.append("")
    P_ = {}
    for inp in R.INPUTS:
        a, b = H[f"{inp}_true"], H[f"{inp}_label"]
        d = a["_rt"] - b["_rt"]
        r = np.random.default_rng([SEED, R.INPUTS.index(inp)])
        bs = [np.median(d[r.integers(0, len(d), len(d))]) for _ in range(N_BOOT)]
        ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        dm = float(np.median(d))
        ok = bool(dm <= -D_RMS and ci[1] < 0 and a["r2_oq"] >= b["r2_oq"])
        P_[inp] = {"d_rms_median": dm, "ci": ci, "passes": ok, "beats_convention": bool(a["rms_true"] < J["label_rms_to_true"])}
        lines.append(f"Paired {inp} (true-trained minus label-trained, RMS to true): median {dm:+.3f} [{ci[0]:+.3f}, "
                     f"{ci[1]:+.3f}] -> {'passes' if ok else 'fails'}; under the convention label's own "
                     f"{J['label_rms_to_true']:.3f}: {P_[inp]['beats_convention']}")
    rd = {"KT": P_["KT"]["passes"], "H": P_["H_bi1"]["passes"] and P_["H_bi2"]["passes"]}
    lines += ["", "READING (registered):", f"  K+T resolves towards the true area: {rd['KT']}",
              f"  H (both seeds) resolves towards the true area: {rd['H']}"]
    for h in H.values():
        h.pop("_rt"), h.pop("_en")
    J.update(heads=H, paired=P_, reading=rd)
    (REP / "d227.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d227.json").write_text(json.dumps(J, indent=1, default=float), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        heads(sys.argv[2])
    else:
        {"truth": truth, "score": score, "report": report}[cmd]()
