r"""D-232: does a pulse head on the trunk read the pulse once it also gets the audio's phase? D-229's best head (PCA
output, MAE; D-230's arm A) on H with D-231's phase features added to its input. See decisions.md D-232.

    python d232_phase_input_head.py heads INPUT [ARM]  (CPU: the arms (or one) on one input: H_bi1, H_bi2; or M (M_PD))
    python d232_phase_input_head.py score          (CPU pool: re-render at each clip's true pressure and peak; reported)
    python d232_phase_input_head.py report

Arms on each H seed:
    A     H alone: D-229's Apc, retrained (D-230's A)
    A2    A with a second initialisation seed (noise floor)
    PD    H + D-231's phase distortion (122 features)
    PD2   PD with the second initialisation seed (the floor for ALL against PD; reported)
    ALL   H + all four of D-231's phase sets (RPS, PD, ST, CC; 879 features)
And M_PD (reported): D-231's M (harmonic magnitudes, log f0) + PD, no trunk.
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
import d230_shift_tolerant_head as D30  # noqa: E402
import d231_phase_feature_probe as D31  # noqa: E402

CACHE = Path(os.environ.get("D232_CACHE", ROOT / "cache/d232"))
REP = Path(os.environ.get("D232_REP", ROOT / "reports/analysis/d232"))
WORKERS = int(os.environ.get("D232_WORKERS", "24"))
THREADS = int(os.environ.get("D232_THREADS", "5"))  # D-230 chain's, so A can reproduce its A exactly
MAX_EPOCHS = int(os.environ.get("D232_EPOCHS", "60"))
SMOKE_N = int(os.environ["D232_SMOKE_N"]) if "D232_SMOKE_N" in os.environ else None
SEED = 232
NPC = 8
ARMS = ("A", "A2", "PD", "PD2", "ALL")
TRUNKS = ("H_bi1", "H_bi2")
D_RMS, D_OQ, D_CLOSE = 0.005, 0.05, 0.05
N_BOOT = 1000


# ---------------------------------------------------------------- inputs

def _phase(which):
    """D-231's phase sets: PD and ALL (RPS, PD, ST, CC), from its harmonics and its cached audio features."""
    D = np.load(R.CACHE / f"prep_{which}.npz")
    tc = np.nan_to_num(np.load(ROOT / f"cache/d226/tgtc_{which}.npy"))
    mask = np.nan_to_num(D["mask"])
    F = np.load(D31.CACHE / f"feat_{which}.npz")
    rps, db = D31.rel_phase(tc, mask)
    pd = D31.phase_distortion(tc, mask)
    return {"PD": pd, "ALL": np.c_[rps, pd, F["st"], F["cc"]], "M": np.c_[db, np.log(P._meta(which)["f0"])[:, None]]}


def _X(which, inp, arm):
    ph = _phase(which)
    if inp == "M":
        return np.c_[ph["M"], ph["PD"]]
    X = Q._arm_X(which, inp)
    if arm in ("PD", "PD2"):
        return np.c_[X, ph["PD"]]
    if arm == "ALL":
        return np.c_[X, ph["ALL"]]
    return X


# ---------------------------------------------------------------- heads

def heads(inp, only=None):
    """D-230's arm A in everything but the input. The clips are D-230's (the trunk's own mask; M uses seed 1's), so A
    reproduces D-230's A; the few non-finite phase features are standardised to 0, as non-finite inputs were before."""
    import torch
    torch.set_num_threads(THREADS)
    CACHE.mkdir(parents=True, exist_ok=True)
    mt, me = P._meta("train"), P._meta("eval")
    Tt = T7._truth("train")["area"]
    base = "H_bi1" if inp == "M" else inp
    ok_t = mt["valid"] & np.all(np.isfinite(Q._arm_X("train", base)), 1) & np.all(np.isfinite(Tt), 1)
    ok_e = me["valid"] & np.all(np.isfinite(Q._arm_X("eval", base)), 1)
    tr, va = Q._split(ok_t)
    t_mean = np.nanmean(Tt[tr], 0)
    _, _, Vt = np.linalg.svd(Tt[tr] - t_mean, full_matrices=False)
    V = torch.from_numpy(np.ascontiguousarray(Vt[:NPC]))
    M0 = torch.from_numpy(t_mean)
    TT = torch.from_numpy(np.nan_to_num(Tt))
    for arm in (("M_PD",) if inp == "M" else ARMS):
        outp = CACHE / f"head_{inp}_{arm}.npz"
        if outp.exists() or (only and arm != only):
            continue
        Xt, Xe = _X("train", inp, arm), _X("eval", inp, arm)
        nonfin = int((~np.isfinite(Xt[tr])).any(1).sum())
        mx, sx = Q._std(Xt[tr])
        XT = torch.from_numpy(np.nan_to_num((Xt - mx) / sx).astype(np.float64))
        XE = torch.from_numpy(np.nan_to_num((np.where(ok_e[:, None], Xe, 0) - mx) / sx).astype(np.float64))
        torch.manual_seed(R.SEED + 1 if arm in ("A2", "PD2") else R.SEED)
        net = torch.nn.Sequential(torch.nn.Linear(XT.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, NPC)).double()
        with torch.no_grad():
            net[-1].weight.mul_(0.1)
            net[-1].bias.zero_()
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)

        def batch_loss(b):
            return (M0 + net(XT[b]) @ V - TT[b]).abs().mean(1).mean()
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
        np.savez(outp, est=est, log=np.array(log), epochs=len(log), best=best, n_in=XT.shape[1], nonfinite=nonfin)
        print(f"head {inp} {arm}: {XT.shape[1]} inputs ({nonfin} training clips with a non-finite feature), "
              f"{len(log)} epochs, best held {best:.6f}", flush=True)


def _names():
    return [f"{t}_{a}" for t in TRUNKS for a in ARMS] + ["M_M_PD"]


def _all():
    return {k: np.load(CACHE / f"head_{k}.npz")["est"] for k in _names()}


# ---------------------------------------------------------------- score (reported only)

def _score_one(args):
    D30.CACHE = CACHE
    return D30._score_one(args)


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
    lc_t = np.log(cr_t)
    S = {int(i): json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids}
    E = {k: v[ids] for k, v in _all().items()}
    for t in TRUNKS:
        E[f"{t}_d230_A"] = np.load(D30.CACHE / f"head_{t}_A.npz")["est"][ids]
    E["KT_d229_Apc"] = np.load(D9.CACHE / "head_KT_Apc.npz")["est"][ids]
    ok = np.all([np.all(np.isfinite(v), 1) for v in E.values()], 0)
    meta = {k: dict(np.load(CACHE / f"head_{k}.npz")) for k in _names()}
    H = {}
    lines = [f"D-232: D-229's best head (PCA output, MAE) on H with D-231's phase features. Evaluation clips "
             f"{int(ok.sum())} of {len(ids)}.",
             "Against the true area: RMS (median); R^2 of open quotient, minimum / peak, mean level, log peak closing "
             "rate; closing timing error (median, cycles); closing-rate ratio (median); re-render misfit at the true "
             "pressure and peak (reported); [inputs, epochs]", ""]
    for k, e in E.items():
        C = D8._shape(e[ok])
        r = np.sqrt(np.mean((C - tru[ok]) ** 2, 1))
        cr, ca = D9.closure(C)
        oq = R.oq128(C)
        lc = np.log(np.maximum(cr, 1e-6))
        mis = None if ("d229" in k or "d230" in k) else np.array(
            [S[i][k] if S[i].get(k) is not None else np.nan for i in ids[ok]])
        h = {"rms": float(np.median(r)), "r2_oq": P._r2(oq_t[ok], oq), "r2_min": P._r2(mn_t[ok], C.min(1)),
             "r2_level": P._r2(lv_t[ok], C.mean(1)), "r2_close": P._r2(lc_t[ok], lc),
             "close_timing": float(np.median(np.abs((ca - ca_t[ok] + 0.5) % 1 - 0.5))),
             "close_ratio": float(np.median(cr / cr_t[ok])), "misfit": P._med(mis) if mis is not None else None,
             "_r": r, "_oq": oq, "_lc": lc}
        H[k] = h
        extra = f" [{int(meta[k]['n_in'])}, {int(meta[k]['epochs'])}]" if k in meta else ""
        lines.append(f"{k}: RMS {h['rms']:.4f}; R^2 OQ {h['r2_oq']:.3f}, min {h['r2_min']:.3f}, level "
                     f"{h['r2_level']:.3f}, closing rate {h['r2_close']:.3f}; timing {h['close_timing']:.3f}; rate ratio "
                     f"{h['close_ratio']:.2f}" + (f"; misfit {h['misfit']:.2f} dB" if h["misfit"] is not None else "")
                     + extra)
    ridge = json.loads((D31.REP / "d231.json").read_text())["rows"]
    lines += ["", "D-231's ridge probes on the same inputs (RMS; R^2 OQ, closing rate), for comparison:"]
    for t in TRUNKS:
        for k, lab in ((t, "alone"), (f"{t} + PD", "PD"), (f"{t} + ALL", "ALL")):
            s = ridge[k]
            lines.append(f"  {t} {lab}: {s['rms']:.4f}; {s['r2_oq']:.3f}, {s['r2_close']:.3f}")
    s = ridge["M + PD"]
    lines.append(f"  M PD: {s['rms']:.4f}; {s['r2_oq']:.3f}, {s['r2_close']:.3f}")
    lines.append("")
    oq_ok, lc_ok = oq_t[ok], lc_t[ok]

    def paired(base, test, tag):
        """Gain of test over base: RMS (paired median, base - test), R^2 OQ and log closing rate (test - base)."""
        x, y = H[base], H[test]
        d = x["_r"] - y["_r"]
        rng = np.random.default_rng([SEED, tag])
        bs, bo, bc = [], [], []
        for _ in range(N_BOOT):
            j = rng.integers(0, len(d), len(d))
            bs.append(np.median(d[j]))
            bo.append(P._r2(oq_ok[j], y["_oq"][j]) - P._r2(oq_ok[j], x["_oq"][j]))
            bc.append(P._r2(lc_ok[j], y["_lc"][j]) - P._r2(lc_ok[j], x["_lc"][j]))
        q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
        return {"rms": float(np.median(d)), "ci_rms": q(bs), "oq": y["r2_oq"] - x["r2_oq"], "ci_oq": q(bo),
                "close": y["r2_close"] - x["r2_close"], "ci_close": q(bc), "rms_worse": y["rms"] - x["rms"]}

    def rule(p, floor):
        thr_r, thr_o = max(D_RMS, 2 * abs(floor["rms"])), max(D_OQ, 2 * abs(floor["oq"]))
        on = [m for m, thr in (("rms", thr_r), ("oq", thr_o)) if p[m] >= thr and p[f"ci_{m}"][0] > 0]
        p.update({"thr_rms": thr_r, "thr_oq": thr_o, "passes_on": on,
                  "helps": bool(on) and p["rms_worse"] <= D_RMS and p["close"] >= -D_CLOSE})
        return p
    PR, rd = {}, {}
    for t_i, t in enumerate(TRUNKS):
        fl = paired(f"{t}_A", f"{t}_A2", 10 * t_i)
        fl2 = paired(f"{t}_PD", f"{t}_PD2", 10 * t_i + 1)
        PR[f"{t}: A2 vs A (floor)"], PR[f"{t}: PD2 vs PD (floor)"] = fl, fl2
        PR[f"{t}: PD vs A"] = rule(paired(f"{t}_A", f"{t}_PD", 10 * t_i + 2), fl)
        PR[f"{t}: ALL vs A"] = rule(paired(f"{t}_A", f"{t}_ALL", 10 * t_i + 3), fl)
        PR[f"{t}: ALL vs PD"] = rule(paired(f"{t}_PD", f"{t}_ALL", 10 * t_i + 4), fl2)
        PR[f"{t}: M_PD vs PD (reported)"] = paired(f"{t}_PD", "M_M_PD", 10 * t_i + 5)
        PR[f"{t}: A vs D-230's A (reproduction)"] = paired(f"{t}_d230_A", f"{t}_A", 10 * t_i + 6)
    for c in ("PD vs A", "ALL vs A", "ALL vs PD"):
        rd[c] = all(PR[f"{t}: {c}"]["helps"] for t in TRUNKS)
    lines.append("Paired gains (RMS: base - test, median [95 %]; R^2 OQ and log closing rate: test - base [95 %]); "
                 "thresholds; passes on; helps")
    for k, p in PR.items():
        s = (f"  {k}: RMS {p['rms']:+.4f} [{p['ci_rms'][0]:+.4f}, {p['ci_rms'][1]:+.4f}]; OQ {p['oq']:+.3f} "
             f"[{p['ci_oq'][0]:+.3f}, {p['ci_oq'][1]:+.3f}]; close {p['close']:+.3f} [{p['ci_close'][0]:+.3f}, "
             f"{p['ci_close'][1]:+.3f}]")
        if "helps" in p:
            s += (f"; thresholds {p['thr_rms']:.4f} / {p['thr_oq']:.3f}; {','.join(p['passes_on']) or '-'}; "
                  f"{p['helps']}")
        lines.append(s)
    lines += ["", "READING (registered): helps the head (both H seeds)"] + [f"  {k}: {v}" for k, v in rd.items()]
    for h in H.values():
        h.pop("_r"), h.pop("_oq"), h.pop("_lc")
    (REP / "d232.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d232.json").write_text(json.dumps({"heads": H, "paired": PR, "reading": rd}, indent=1, default=float),
                                   encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        heads(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        {"score": score, "report": report}[cmd]()
