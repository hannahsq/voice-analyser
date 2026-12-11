r"""D-226: D-225's pulse heads with a loss on the relative harmonic phases added (S+P, L+S+P), through the harmonic balance;
D-225's L, S and L+S heads are the reference arms (their cached estimates). See decisions.md D-226.

    python d226_phase_pulse_head.py prep           (CPU pool: each clip's complex harmonics of the clean audio)
    python d226_phase_pulse_head.py heads INPUT    (CPU: the S+P and L+S+P heads on one input: KT, H_bi1 or H_bi2)
    python d226_phase_pulse_head.py score          (CPU pool: re-render every head's estimates, D-225's included; misfit and
                                                    phase error)
    python d226_phase_pulse_head.py report

Clips, labels and floors are D-223's (cache/d223); inputs D-224's (cache/d224); the tract at the harmonics, the magnitude
targets and D-225's heads from cache/d225.
"""
from __future__ import annotations

import json
import math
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

CACHE = Path(os.environ.get("D226_CACHE", ROOT / "cache/d226"))
REP = Path(os.environ.get("D226_REP", ROOT / "reports/analysis/d226"))
WORKERS = int(os.environ.get("D226_WORKERS", "24"))
THREADS = int(os.environ.get("D226_THREADS", "10"))
MAX_EPOCHS = int(os.environ.get("D226_EPOCHS", "60"))
NEW = ("SP", "LSP")
OLD = ("L", "S", "LS")
SEED = 226
NGRID = 2048
D_R2, D_MIS = 0.15, 0.5
N_BOOT = 1000
SMOKE_N = int(os.environ["D226_SMOKE_N"]) if "D226_SMOKE_N" in os.environ else None  # smoke tests: score this many

# ---------------------------------------------------------------- phases

def audio_harm(y, f0, K):
    """Complex harmonics 1..K of y over the whole periods in D-223's measurement window (as `harm_db`)."""
    n0, n1 = int(P.MEAS[0] * P.FS), int(P.MEAS[1] * P.FS)
    per = P.FS / f0
    n1 = n0 + int(np.floor((n1 - n0) / per) * per)
    t = np.arange(n0, n1) / P.FS
    return np.exp(-2j * np.pi * np.outer(np.arange(1, K + 1) * f0, t)) @ y[n0:n1]


def best_shift(d, w):
    """Shift tau (cycles; (B,)) minimising sum_k w_k (1 - cos(d_k - 2 pi k tau)), numpy (B, K): a grid of NGRID, then
    three Newton steps."""
    k = np.arange(1, d.shape[1] + 1)
    # on the grid tau_n = n / NGRID: sum_k w_k cos(d_k - 2 pi k tau_n) = Re FFT(z)[n], z[k] = w_k e^{j d_k}
    z = np.zeros((len(d), NGRID), complex)
    z[:, 1:d.shape[1] + 1] = w * np.exp(1j * d)
    best = np.fft.fft(z, axis=1).real.argmax(1) / NGRID
    for _ in range(3):
        e = d - 2 * np.pi * k[None, :] * best[:, None]
        g = (w * np.sin(e) * (-2 * np.pi * k)).sum(1)
        h = (w * np.cos(e) * (2 * np.pi * k) ** 2).sum(1)
        best = np.where(h > 0, best - g / np.where(h > 0, h, 1), best)
    return best


def phase_err(Ph, Pt, w):
    """Weighted RMS of the wrapped phase error (rad) after the best shift; numpy, (B, K) complex, w (B, K) >= 0."""
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-300)
    d = np.angle(Ph) - np.angle(Pt)
    tau = best_shift(d, w)
    e = d - 2 * np.pi * np.arange(1, d.shape[1] + 1)[None, :] * tau[:, None]
    return np.sqrt(2 * np.maximum((w * (1 - np.cos(e))).sum(1), 0))


def phase_loss(Ph, Pt, w):
    """Torch: sum_k w_k (1 - cos d_k), w normalised per clip, the shift found without gradient (envelope theorem)."""
    import torch
    w = w / w.sum(1, keepdim=True).clamp_min(1e-300)
    d = torch.angle(Ph) - torch.angle(Pt)
    tau = torch.from_numpy(best_shift(d.detach().numpy(), w.detach().numpy())).to(d.dtype)
    k = torch.arange(1, d.shape[1] + 1, dtype=d.dtype)
    return (w * (1 - torch.cos(d - 2 * math.pi * k[None, :] * tau[:, None]))).sum(1)


def hb_complex(c, t, u0=None):
    """Harmonic balance on cycles c (B, N): the radiated complex harmonics (B, KH), converged flags, the flow."""
    import torch
    from vocal_analysis.train import harmonic_balance as hb
    a = hb.pulse_to_area(c, t["peak"], R.M)
    u, ok = hb.solve(a, t["Zk"], t["f0"], t["depth"], t["length"], torch.full_like(t["f0"], P.NOMINAL_P), P.FS, u0=u0)
    U = torch.fft.rfft(u)[:, 1:R.KH + 1] / R.M
    k = torch.arange(1, R.KH + 1, dtype=t["f0"].dtype)
    w = 2 * math.pi * k[None, :] * t["f0"][:, None]
    return (1 - torch.exp(-1j * w / P.FS)) * t["Hk"] * U, ok, u


def _mag_misfit(Ph, t):
    import torch
    from vocal_analysis.train import harmonic_balance as hb
    return hb.misfit(20 * torch.log10(Ph.abs() + 1e-12), t["tgt"], t["mask"])


# ---------------------------------------------------------------- prep

def _prep_one(args):
    which, i, f0 = args
    z = np.load(P.CACHE / which / f"{i:05d}.npz")
    K = min(int(P.FMAX / f0), R.KH)
    out = np.zeros(R.KH, complex)
    out[:K] = audio_harm(z["audio"].astype(np.float64), f0, K)
    return out


def prep():
    CACHE.mkdir(parents=True, exist_ok=True)
    for which, (_, n) in P.SETS.items():
        out = CACHE / f"tgtc_{which}.npy"
        if out.exists():
            continue
        meta = P._meta(which)
        ids = [int(i) for i in np.flatnonzero(meta["valid"])]
        with ProcessPoolExecutor(WORKERS) as ex:
            rows = list(ex.map(_prep_one, [(which, i, float(meta["f0"][i])) for i in ids], chunksize=16))
        T = np.full((n, R.KH), np.nan + 0j)
        T[ids] = np.array(rows)
        # the magnitudes must agree with D-225's targets
        D = np.load(R.CACHE / f"prep_{which}.npz")
        m = D["mask"][ids] > 0
        dif = np.abs(20 * np.log10(np.abs(T[ids]) + 1e-12) - D["tgt"][ids])[m]
        assert dif.max() < 1e-6, f"magnitude targets differ from D-225's by up to {dif.max()}"
        np.save(out, T)
        print(f"prep {which}: {len(ids)} clips", flush=True)


def _tensors(which, idx):
    import torch
    t = R._tensors(which, idx)
    T = np.load(CACHE / f"tgtc_{which}.npy", mmap_mode="r")
    t["tgtc"] = torch.from_numpy(np.ascontiguousarray(T[idx]))
    t["w"] = t["tgtc"].abs() * t["mask"]
    return t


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
    mx, sx = Q._std(Xt[tr])
    lab_mean = np.nanmean(Lt[tr], 0)
    null_min = mt["label"][tr].astype(float).mean(0)
    L0 = float(np.mean((Lt[tr] - lab_mean) ** 2))
    S0, P0 = [], []
    with torch.no_grad():
        for s in range(0, len(tr), R.BATCH):
            b = tr[s:s + R.BATCH]
            t = _tensors("train", b)
            Ph, ok, _ = hb_complex(torch.from_numpy(np.tile(null_min, (len(b), 1))), t)
            S0.append(_mag_misfit(Ph, t)[ok].numpy())
            P0.append(phase_loss(Ph, t["tgtc"], t["w"])[ok].numpy())
    S0, P0 = float(np.mean(np.concatenate(S0))), float(np.mean(np.concatenate(P0)))
    print(f"{inp}: L0 {L0:.4f}, S0 {S0:.2f} dB, P0 {P0:.4f}; {len(tr)} training clips, {len(va)} held", flush=True)
    XT = torch.from_numpy(((Xt - mx) / sx).astype(np.float64))
    XE = torch.from_numpy(((np.where(ok_e[:, None], Xe, 0) - mx) / sx).astype(np.float64))
    LT = torch.from_numpy(np.nan_to_num(Lt))
    CACHE.mkdir(parents=True, exist_ok=True)
    for loss_kind in NEW:
        outp = CACHE / f"head_{inp}_{loss_kind}.npz"
        if outp.exists():
            continue
        torch.manual_seed(R.SEED)  # D-225's initialisation, so the arms differ only in the loss
        net = torch.nn.Sequential(torch.nn.Linear(XT.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(256, P.NPT)).double()
        with torch.no_grad():
            net[-1].weight.mul_(0.1)
            net[-1].bias.copy_(torch.from_numpy(np.log(np.expm1(np.maximum(lab_mean, 1e-3)))))
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        ucache = {}

        def batch_loss(b):
            c = torch.nn.functional.softplus(net(XT[b]))
            cn = c / c.amax(1, keepdim=True)
            lab = ((cn - LT[b]) ** 2).mean(1)
            t = _tensors("train", b)
            u0 = torch.stack([ucache[j] for j in b]) if all(j in ucache for j in b) else None
            Ph, ok, u = hb_complex(c, t, u0)
            for j, uj, okj in zip(b, u.detach(), ok):
                if bool(okj):
                    ucache[j] = uj
                else:
                    ucache.pop(j, None)
            okf = ok.to(c.dtype)
            n_ok = okf.sum().clamp_min(1)
            s = (_mag_misfit(Ph, t) * okf).sum() / n_ok
            p = (phase_loss(Ph, t["tgtc"], t["w"]) * okf).sum() / n_ok
            loss = s / S0 + p / P0
            if loss_kind == "LSP":
                loss = loss + lab.mean() / L0
            return loss, int((~ok).sum()), float(s.detach()), float(p.detach())
        best, state, wait, log = np.inf, None, 0, []
        rng = np.random.default_rng([SEED, NEW.index(loss_kind)])
        for ep in range(MAX_EPOCHS):
            t0 = time.time()
            net.train()
            fails = 0
            perm = rng.permutation(tr)
            for s in range(0, len(perm), R.BATCH):
                loss, nf, _, _ = batch_loss(perm[s:s + R.BATCH])
                fails += nf
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            vl, vf, vs, vp = 0.0, 0, 0.0, 0.0
            with torch.no_grad():
                for s in range(0, len(va), R.BATCH):
                    b = va[s:s + R.BATCH]
                    l, nf, sm, pm = batch_loss(b)
                    vl, vf, vs, vp = vl + float(l) * len(b), vf + nf, vs + sm * len(b), vp + pm * len(b)
            v = vl / len(va)
            log.append([v, fails, vf, vs / len(va), vp / len(va)])
            print(f"  {inp} {loss_kind} epoch {ep + 1}: held {v:.4f} (S {vs / len(va):.2f} dB, P {vp / len(va):.4f}), "
                  f"failed solves {fails} / {vf}, {time.time() - t0:.0f} s", flush=True)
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
        ids = np.flatnonzero(ok_e)
        hbm, hbp, hbok = np.full(len(est), np.nan), np.full(len(est), np.nan), np.zeros(len(est), bool)
        with torch.no_grad():
            for s in range(0, len(ids), R.BATCH):
                b = ids[s:s + R.BATCH]
                t = _tensors("eval", b)
                Ph, ok, _ = hb_complex(torch.from_numpy(est[b]), t)
                hbm[b], hbok[b] = _mag_misfit(Ph, t).numpy(), ok.numpy()
                hbp[b] = phase_err(Ph.numpy(), t["tgtc"].numpy(), t["w"].numpy())
        np.savez(outp, est=est, log=np.array(log), epochs=len(log), best=best, L0=L0, S0=S0, P0=P0, hb_mis=hbm,
                 hb_phase=hbp, hb_ok=hbok)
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
    y, peak, f0 = z["audio"].astype(np.float64), float(z["peak"]), d["f0"]
    resp, gN = P._geom(d9, d)
    K = min(int(P.FMAX / f0), R.KH)
    Tc = audio_harm(y, f0, K)[None, :]
    res = {}
    for k, c in pulses.items():
        if c is None or not np.all(np.isfinite(c)) or np.max(c) <= 0:
            res[k] = None
            continue
        yh = P.rerender(P.area_from(c, f0, len(y), peak), resp, gN, len(y))
        if not np.all(np.isfinite(yh)):
            res[k] = None
            continue
        Hc = audio_harm(yh, f0, K)[None, :]
        res[k] = {"mis": P.misfit(y, yh, f0)["all"], "ph_amp": float(phase_err(Hc, Tc, np.abs(Tc))[0]),
                  "ph_unif": float(phase_err(Hc, Tc, np.ones_like(np.abs(Tc)))[0])}
    out.write_text(json.dumps(res))


def _all_heads():
    H = {f"{i}_{l}": np.load(R.CACHE / f"head_{i}_{l}.npz")["est"] for i in R.INPUTS for l in OLD}
    H.update({f"{i}_{l}": np.load(CACHE / f"head_{i}_{l}.npz")["est"] for i in R.INPUTS for l in NEW})
    return H


def score():
    me, mt = P._meta("eval"), P._meta("train")
    H = _all_heads()
    null = mt["label"][mt["valid"]].astype(float).mean(0)
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in np.flatnonzero(me["valid"])[:SMOKE_N]:
        if (CACHE / "score" / f"{int(i):05d}.json").exists():
            continue
        p = {k: (v[i] if np.all(np.isfinite(v[i])) else None) for k, v in H.items()}
        p["label"], p["null"] = me["label"][i].astype(float), null
        jobs.append((int(i), p))
    with ProcessPoolExecutor(WORKERS) as ex:
        list(ex.map(_score_one, jobs, chunksize=4))
    print(f"score: {len(jobs)} clips", flush=True)


# ---------------------------------------------------------------- report

def report():
    REP.mkdir(parents=True, exist_ok=True)
    me = P._meta("eval")
    ids = np.flatnonzero(me["valid"])[:SMOKE_N]
    S = {int(i): json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids}

    def col(k, q):
        return np.array([S[i][k][q] if S[i].get(k) is not None else np.nan for i in ids])
    lab = Q.centre(me["label"][ids].astype(float))
    oq_true = R.oq128(lab)
    f0, fam = me["f0"][ids], me["family"][ids].astype(int)
    floor, null = col("label", "mis"), col("null", "mis")
    J = {"floor": P._med(floor), "null": P._med(null),
         "d225_floor": P._med(me["floor_all"][ids]),
         "label_phase": [float(np.nanmedian(col("label", q))) for q in ("ph_amp", "ph_unif")],
         "null_phase": [float(np.nanmedian(col("null", q))) for q in ("ph_amp", "ph_unif")]}
    bar = 2.74  # D-223's, registered (floor 0.43, null 5.04)
    J["bar"] = bar
    lines = [f"D-226: phase-aware pulse heads through harmonic balance. Evaluation clips {len(ids)}.",
             f"Bar {bar} dB (D-223's). Re-scored here: label misfit {J['floor']:.2f} (D-223's floor {J['d225_floor']:.2f}), "
             f"null {J['null']:.2f}; phase error (rad, amplitude-weighted / uniform): label {J['label_phase'][0]:.3f} / "
             f"{J['label_phase'][1]:.3f}, null {J['null_phase'][0]:.3f} / {J['null_phase'][1]:.3f}", ""]
    rng = np.random.default_rng([SEED, 1])
    H, EST = {}, _all_heads()
    for inp in R.INPUTS:
        for lk in OLD + NEW:
            k = f"{inp}_{lk}"
            est = EST[k][ids]
            mis = col(k, "mis")
            oq_est = R.oq128(np.nan_to_num(est))
            en = np.maximum(est, 0) / np.maximum(np.nanmax(est, 1, keepdims=True), 1e-12)
            err = np.sqrt(np.mean((Q.centre(np.nan_to_num(en)) - lab) ** 2, 1))
            T = {"median": P._med(mis), "ci": P._boot_med(mis, rng), "r2_oq": P._r2(oq_true, oq_est),
                 "label_err": float(np.nanmedian(err)), "ph_amp": float(np.nanmedian(col(k, "ph_amp"))),
                 "ph_unif": float(np.nanmedian(col(k, "ph_unif"))),
                 "by_f0": [P._med(mis[(f0 >= a) & (f0 < b + 1e-9)]) for a, b in zip(P.F0_EDGES[:-1], P.F0_EDGES[1:])],
                 "r2_oq_by_f0": [P._r2(oq_true[m], oq_est[m]) for m in
                                 ((f0 >= a) & (f0 < b + 1e-9) for a, b in zip(P.F0_EDGES[:-1], P.F0_EDGES[1:]))],
                 "by_family": [P._med(mis[fam == j]) for j in range(3)], "_oq": oq_est}
            if lk in NEW:
                z = np.load(CACHE / f"head_{k}.npz")
                T["epochs"] = int(z["epochs"])
                hp, hm = z["hb_phase"][ids], z["hb_mis"][ids]
                T["hb_phase_median"] = float(np.nanmedian(hp))
                T["hb_phase_vs_real"] = P._spearman(hp, col(k, "ph_amp"))
                T["hb_mis_vs_real"] = P._spearman(hm, mis)
                T["hb_failed"] = int((~z["hb_ok"][ids]).sum())
                T["failed_train"] = int(np.sum(z["log"][:, 1]))
            T["reads"] = bool(T["median"] <= bar and T["r2_oq"] >= R.BAR_OQ)
            H[k] = T
            lines.append(f"{inp} {lk}: misfit {T['median']:.2f} dB (95 % {np.round(T['ci'], 2).tolist()}); open quotient "
                         f"R^2 {T['r2_oq']:.3f}; label error {T['label_err']:.3f}; phase error {T['ph_amp']:.3f} amp / "
                         f"{T['ph_unif']:.3f} unif" + (f"; {T['epochs']} epochs, HB phase {T['hb_phase_median']:.3f} "
                         f"(Spearman with real {T['hb_phase_vs_real']:.3f}), HB misfit Spearman {T['hb_mis_vs_real']:.3f}, "
                         f"failed {T['failed_train']} / {T['hb_failed']}" if lk in NEW else "")
                         + f"; {'READS' if T['reads'] else 'does not read'}")
            lines.append("  misfit by f0 third " + ", ".join(f"{v:.2f}" for v in T["by_f0"]) + "; open quotient R^2 by "
                         "f0 third " + ", ".join(f"{v:.2f}" for v in T["r2_oq_by_f0"]) + "; misfit by family "
                         + ", ".join(f"{v:.2f}" for v in T["by_family"]))
        lines.append("")

    # paired: R^2 difference with a bootstrap interval over clips
    def paired(inp, new, old):
        a, b = H[f"{inp}_{new}"], H[f"{inp}_{old}"]
        d = a["r2_oq"] - b["r2_oq"]
        r = np.random.default_rng([SEED, len(new), len(old), R.INPUTS.index(inp)])
        bs = []
        for _ in range(N_BOOT):
            j = r.integers(0, len(ids), len(ids))
            bs.append(P._r2(oq_true[j], a["_oq"][j]) - P._r2(oq_true[j], b["_oq"][j]))
        ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        dm = a["median"] - b["median"]
        ok = bool(d >= D_R2 and ci[0] > 0 and dm <= D_MIS)
        return {"d_r2": d, "ci": ci, "d_mis": dm, "passes": ok}
    PR = {f"{inp}_{n}_vs_{o}": paired(inp, n, o) for inp in R.INPUTS for n, o in (("SP", "S"), ("LSP", "LS"))}
    lines.append("Paired (new minus old): open quotient R^2 difference [95 % bootstrap], misfit difference")
    for k, v in PR.items():
        lines.append(f"  {k}: dR^2 {v['d_r2']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}], dmisfit {v['d_mis']:+.2f} dB "
                     f"-> {'passes' if v['passes'] else 'fails'}")
    rd = {}
    for grp, inps in (("KT", ["KT"]), ("H", ["H_bi1", "H_bi2"])):
        helps = all(PR[f"{i}_{n}_vs_{o}"]["passes"] for i in inps for n, o in (("SP", "S"), ("LSP", "LS")))
        reads = {lk: all(H[f"{i}_{lk}"]["reads"] for i in inps) for lk in NEW}
        rd[grp] = {"helps": helps, "reads": reads}
    lines += ["", "READING (registered):",
              f"  K+T: phase helps {rd['KT']['helps']}; reads the pulse: S+P {rd['KT']['reads']['SP']}, "
              f"L+S+P {rd['KT']['reads']['LSP']}",
              f"  H (both seeds): phase helps {rd['H']['helps']}; reads: S+P {rd['H']['reads']['SP']}, "
              f"L+S+P {rd['H']['reads']['LSP']}"]
    for T in H.values():
        T.pop("_oq")
    J.update(heads=H, paired=PR, reading=rd)
    (REP / "d226.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d226.json").write_text(json.dumps(J, indent=1, default=float), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        heads(sys.argv[2])
    else:
        {"prep": prep, "score": score, "report": report}[cmd]()
