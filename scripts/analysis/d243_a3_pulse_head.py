r"""D-243: can one pulse head read the pulse's shape and re-render it, once it hears the phase? (A3's dry run.)

D-235's input (the trunk's clip-mean state plus the four phase sets in 4-cycle frames at the trunk's f0) -> D-225's
MLP with a 256-point softplus output, trained on the shape (L), the re-rendered spectrum through harmonic balance at
the true pressure and peak (S), or both (LS1: L/L0 + S/S0; LS3: L/L0 + 3 S/S0; LS1b: LS1's second initialisation).
Scored by the real renderer on stationary clips and D-236's vibrato, drift and fast-glide renders of the same draws,
the cycle laid on each clip's own f0 phase, misfit along the phase (D-241's).

  python scripts/analysis/d243_a3_pulse_head.py truth         # CPU pool: 256-point true cycles and HB tensors
  python scripts/analysis/d243_a3_pulse_head.py heads TK ARM  # CPU: one head (TK bi1 / bi2; ARM L, S, LS1, LS3, LS1b)
  python scripts/analysis/d243_a3_pulse_head.py score         # CPU pool: re-render every head's estimates
  python scripts/analysis/d243_a3_pulse_head.py report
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
import d228_unnormalised_head as D8  # noqa: E402
import d229_derivative_head as D9  # noqa: E402
import d236_moving_f0 as D36  # noqa: E402
import d241_moving_tract as D41  # noqa: E402
from d243_feas_pulse_screen import cycle_fine  # noqa: E402

CACHE = Path(os.environ.get("D243_CACHE", ROOT / "cache/d243"))
REP = Path(os.environ.get("D243_REP", ROOT / "reports/analysis/d243"))
SMOKE_N = int(os.environ["D243_SMOKE_N"]) if os.environ.get("D243_SMOKE_N") else None
WORKERS = int(os.environ.get("D243_WORKERS", 16))
THREADS = int(os.environ.get("D243_THREADS", 2))
MAX_EPOCHS = int(os.environ.get("D243_EPOCHS", 60))
NP = 256
KH = 62
TRUNKS = ("bi1", "bi2")
ARMS = ("L", "S", "LS1", "LS3", "LS1b")
DECIDE = ("LS1", "LS3")
VERSIONS = ("stationary",) + D36.KINDS
SEED = 243
BATCH = 64
PATIENCE = 8
BAR, BAR_OQ = 2.74, 0.6
N_BOOT = 2000


def _ids(which):
    ids = [int(i) for i in np.flatnonzero(P._meta(which)["valid"])]
    return ids[:SMOKE_N] if SMOKE_N else ids


# ---------------------------------------------------------------- truth and HB tensors

def _truth_one(args):
    which, i = args
    from vocal_analysis.train import harmonic_balance as hb
    d9 = P._d9(P.SETS[which][0])
    d = d9._draw(i)
    area, y, resp, g, _ = d9.make_clip(d)
    sl = slice(int(P.WIN[0] * P.FS), int(P.WIN[1] * P.FS))
    a = np.asarray(area, float)[sl]
    # the cycle's peak before normalising (as D-227's truth): the period-synchronous average at 512 bins
    n0, n1 = int(P.MEAS[0] * P.FS), int(P.MEAS[1] * P.FS)
    x = a[n0 - sl.start: n1 - sl.start]
    ph = (d["f0"] * (np.arange(n0, n1) / P.FS)) % 1.0
    k = np.minimum((ph * 512).astype(int), 511)
    peak = float((np.bincount(k, x, 512) / np.maximum(np.bincount(k, None, 512), 1)).max())
    c = cycle_fine(a, d["f0"])
    c = np.interp(np.linspace(0, 512, NP, endpoint=False), np.arange(513), np.r_[c, c[0]])
    Zk, Hk = hb.tract_harmonics(resp, d["f0"], NP, KH, P.FS)
    db, _ = P.harm_db(np.asarray(y, float), d["f0"])
    kk = min(len(db), KH)
    tgt, mask = np.zeros(KH), np.zeros(KH)
    tgt[:kk], mask[:kk] = db[:kk], 1.0
    return dict(area=c, peak=peak, p=float(g.pressure), depth=float(g.depth_cm), length=float(g.length_cm),
                f0=float(d["f0"]), Zk=Zk, Hk=Hk, tgt=tgt, mask=mask)


def truth():
    CACHE.mkdir(parents=True, exist_ok=True)
    for which, (_, n) in P.SETS.items():
        out = CACHE / f"truth_{which}.npz"
        if out.exists():
            continue
        ids = _ids(which)
        with ProcessPoolExecutor(WORKERS) as ex:
            rows = list(ex.map(_truth_one, [(which, i) for i in ids], chunksize=8))
        D = {}
        for key in rows[0]:
            shp = np.shape(rows[0][key])
            arr = np.full((n,) + shp, np.nan, dtype=complex if np.iscomplexobj(rows[0][key]) else float)
            for i, r in zip(ids, rows):
                arr[i] = r[key]
            D[key] = arr
        np.savez(out, **D)
        print(f"truth {which}: {len(ids)} clips", flush=True)


def _T(which):
    return dict(np.load(CACHE / f"truth_{which}.npz"))


# ---------------------------------------------------------------- inputs

def _inputs(tk, version, which="eval"):
    """D-235's ALL input: stationary (train or eval) from D-235's features; moving from D-236's."""
    import d235_all_short_frames as D35
    inp = f"H_{tk}"
    if version == "stationary":
        return D35._X(which, inp, "ALL")
    return D36._inputs(inp, "ALL", version)


# ---------------------------------------------------------------- heads

def _hb(c, t, u0=None):
    import torch
    from vocal_analysis.train import harmonic_balance as hb
    a = hb.pulse_to_area(c, t["peak"], NP)
    u, ok = hb.solve(a, t["Zk"], t["f0"], t["depth"], t["length"], t["p"], P.FS, u0=u0)
    return hb.misfit(hb.radiated_db(u, t["Hk"], t["f0"], P.FS), t["tgt"], t["mask"]), ok, u


def heads(tk, arm):
    import torch
    torch.set_num_threads(THREADS)
    out = CACHE / f"head_{tk}_{arm}.npz"
    if out.exists():
        return
    Tt, Te = _T("train"), _T("eval")
    Xt = _inputs(tk, "stationary", "train")
    ok_t = P._meta("train")["valid"] & np.all(np.isfinite(Q._arm_X("train", f"H_{tk}")), 1) & np.all(np.isfinite(Tt["area"]), 1)
    if SMOKE_N:
        ok_t &= np.isin(np.arange(len(ok_t)), _ids("train"))
    tr, va = Q._split(ok_t)
    mx, sx = Q._std(Xt[tr])
    XT = torch.from_numpy(np.nan_to_num((Xt - mx) / sx).astype(np.float64))
    LT = torch.from_numpy(np.nan_to_num(Tt["area"]))
    tens = {k: torch.from_numpy(np.ascontiguousarray(np.nan_to_num(v))) for k, v in Tt.items() if k != "area"}

    def tb(b):
        return {k: v[b] for k, v in tens.items()}
    lab_mean = Tt["area"][tr].mean(0)
    L0 = float(np.mean((Tt["area"][tr] - lab_mean) ** 2))
    S0 = []
    with torch.no_grad():
        for s in range(0, len(tr), BATCH):
            b = tr[s:s + BATCH]
            m, ok, _ = _hb(torch.from_numpy(np.tile(lab_mean, (len(b), 1))), tb(b))
            S0.append(m[ok].numpy())
    S0 = float(np.mean(np.concatenate(S0)))
    w_s = {"L": 0.0, "S": None, "LS1": 1.0, "LS3": 3.0, "LS1b": 1.0}[arm]
    print(f"{tk} {arm}: L0 {L0:.4f}, S0 {S0:.2f} dB; {len(tr)} training clips, {len(va)} held", flush=True)
    torch.manual_seed(SEED + (1 if arm == "LS1b" else 0))
    net = torch.nn.Sequential(torch.nn.Linear(XT.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, NP)).double()
    with torch.no_grad():
        net[-1].weight.mul_(0.1)
        net[-1].bias.copy_(torch.from_numpy(np.log(np.expm1(np.maximum(lab_mean, 1e-3)))))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    ucache = {}

    def batch_loss(b):
        c = torch.nn.functional.softplus(net(XT[b]))
        cn = c / c.amax(1, keepdim=True)
        lab = ((cn - LT[b]) ** 2).mean(1).mean()
        if arm == "L":
            return lab, 0
        u0 = torch.stack([ucache[j] for j in b]) if all(j in ucache for j in b) else None
        mis, ok, u = _hb(cn, tb(b), u0)
        for j, uj, okj in zip(b, u.detach(), ok):
            if bool(okj):
                ucache[j] = uj
            else:
                ucache.pop(j, None)
        okf = ok.to(mis.dtype)
        s = (mis * okf).sum() / okf.sum().clamp_min(1)
        nfail = int((~ok).sum())
        if arm == "S":
            return s, nfail
        return lab / L0 + w_s * s / S0, nfail
    best, state, wait, log = np.inf, None, 0, []
    rng = np.random.default_rng([SEED, ARMS.index(arm)])
    for ep in range(MAX_EPOCHS):
        t0 = time.time()
        net.train()
        fails = 0
        perm = rng.permutation(tr)
        for s in range(0, len(perm), BATCH):
            loss, nf = batch_loss(perm[s:s + BATCH])
            fails += nf
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        vl, vf = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(va), BATCH):
                b = va[s:s + BATCH]
                l, nf = batch_loss(b)
                vl += float(l) * len(b)
                vf += nf
        v = vl / len(va)
        log.append([v, fails, vf])
        print(f"  {tk} {arm} epoch {ep + 1}: held {v:.4f}, failed solves {fails} / {vf}, {time.time() - t0:.0f} s", flush=True)
        if v < best - 1e-5:
            best, wait = v, 0
            state = {k: x.detach().clone() for k, x in net.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    net.load_state_dict(state)
    net.eval()
    est = {}
    with torch.no_grad():
        for v in VERSIONS:
            Xe = _inputs(tk, v)
            ok_e = np.all(np.isfinite(Q._arm_X("eval", f"H_{tk}")), 1) if v == "stationary" else np.isfinite(Xe[:, 0])
            XE = torch.from_numpy(np.nan_to_num((np.where(ok_e[:, None], Xe, 0) - mx) / sx).astype(np.float64))
            e = torch.nn.functional.softplus(net(XE)).numpy()
            e[~ok_e] = np.nan
            est[v] = e
    torch.save({"state": state, "mx": mx, "sx": sx}, CACHE / f"head_{tk}_{arm}.pt")
    np.savez(out, **{f"est_{v}": e for v, e in est.items()}, log=np.array(log), epochs=len(log), best=best, L0=L0, S0=S0)
    print(f"head {tk} {arm}: {len(log)} epochs, best held {best:.4f}", flush=True)


# ---------------------------------------------------------------- score

def _area_on_phase(c, f0s, peak):
    ph = (np.cumsum(f0s) / P.FS) % 1.0
    c = np.maximum(np.asarray(c, float), 0)
    a = np.interp(ph * len(c), np.arange(len(c) + 1), np.r_[c, c[0]])
    return a / max(c.max(), 1e-12) * peak


def _score_one(args):
    i, peak, pulses = args
    f = CACHE / "score" / f"{i:05d}.json"
    if f.exists():
        return
    from voice_analyser_synth.synth.voice import CTRL
    from d236_feas_render import make_clip_moving
    d9 = P._d9(P.SETS["eval"][0])
    d = d9._draw(i)
    n = int(d9.DUR * d9.FS)
    res = {"f0": d["f0"], "family": d["family"]}
    for v in VERSIONS:
        if v == "stationary":
            _, y, resp, g, _ = d9.make_clip(d)
            f0s = np.full(n, float(d["f0"]))
        else:
            f0c, _ = D36.contour(v, i, n // CTRL + 1, CTRL / d9.FS, d["f0"])
            _, y, resp, g, f0s = make_clip_moving(d9, d, f0c)
            f0s = np.asarray(f0s, float)[:n]
            f0s = np.r_[f0s, np.full(max(0, n - len(f0s)), f0s[-1])]
        y = np.asarray(y, float)[:n]
        R_ = {}
        for k, c in pulses[v].items():
            if c is None:
                R_[k] = None
                continue
            try:
                R_[k] = D41.misfit_track(y, P.rerender(_area_on_phase(c, f0s, peak), resp, g, n), f0s)["all"]
            except Exception as e:  # noqa: BLE001
                R_[k] = None
                res.setdefault("errors", []).append(f"{v} {k}: {e!r}")
        res[v] = R_
    f.write_text(json.dumps(res))


def _heads_avail():
    return [(tk, a) for tk in TRUNKS for a in ARMS if (CACHE / f"head_{tk}_{a}.npz").exists()]


def score():
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    Te = _T("eval")
    ids = [i for i in _ids("eval") if np.isfinite(Te["peak"][i])]
    H = {(tk, a): np.load(CACHE / f"head_{tk}_{a}.npz") for tk, a in _heads_avail()}
    E = {(tk, a, v): D8._shape(z[f"est_{v}"]) for (tk, a), z in H.items() for v in VERSIONS}
    ok = {(tk, a, v): np.all(np.isfinite(H[(tk, a)][f"est_{v}"]), 1) for tk, a in H for v in VERSIONS}
    pulses = {"truth": D8._shape(np.nan_to_num(Te["area"]))}
    jobs = []
    for i in ids:
        if (CACHE / "score" / f"{i:05d}.json").exists():
            continue
        pv = {v: {"truth": pulses["truth"][i]} for v in VERSIONS}
        for (tk, a, v), e in E.items():
            pv[v][f"{tk}_{a}"] = e[i] if ok[(tk, a, v)][i] else None
        jobs.append((i, float(Te["peak"][i]), pv))
    with ProcessPoolExecutor(WORKERS) as ex:
        list(ex.map(_score_one, jobs, chunksize=4))
    print(f"score: {len(jobs)} clips", flush=True)


# ---------------------------------------------------------------- report

def _boot(x, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    b = [np.median(rng.choice(x, len(x))) for _ in range(N_BOOT)]
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(len(x))


def _r2(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    return float(1 - np.sum((y[m] - p[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2))


def report():
    REP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    Te = _T("eval")
    ids = [i for i in _ids("eval") if np.isfinite(Te["peak"][i])]
    S = [json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids]
    tru = D8._shape(Te["area"][ids])
    oq_t = R.oq128(tru)
    cr_t, ca_t = D9.closure(tru)
    f0 = np.array([s["f0"] for s in S])
    fam = np.array([s["family"] for s in S])
    th = np.quantile(f0, [1 / 3, 2 / 3])
    thirds = (f0 < th[0], (f0 >= th[0]) & (f0 < th[1]), f0 >= th[1])
    J = {"n_clips": len(S), "bar": BAR, "bar_oq": BAR_OQ, "heads": {}, "rule": {}}
    L = [f"D-243: A3's dry run. {len(S)} evaluation clips; re-render misfit along each clip's f0 phase (dB, median and "
         f"95 % interval) on stationary / vibrato / drift / fast; open-quotient R^2 (stationary) and on moving clips. "
         f"Bars {BAR} dB and R^2 {BAR_OQ}."]
    tr_m = {v: _boot([s[v]["truth"] if s[v].get("truth") is not None else np.nan for s in S], rng) for v in VERSIONS}
    L.append("truth (floor): " + " / ".join(f"{tr_m[v][0]:.2f}" for v in VERSIONS))
    J["truth"] = tr_m
    for tk, a in _heads_avail():
        z = np.load(CACHE / f"head_{tk}_{a}.npz")
        k = f"{tk}_{a}"
        row = {"epochs": int(z["epochs"])}
        for v in VERSIONS:
            m = np.array([s[v][k] if s[v].get(k) is not None else np.nan for s in S])
            row[v] = _boot(m, rng)
            row[f"{v}_thirds"] = [float(np.nanmedian(m[t])) for t in thirds]
            row[f"{v}_families"] = {f_: float(np.nanmedian(m[fam == f_])) for f_ in sorted(set(fam))}
            e = D8._shape(z[f"est_{v}"][ids])
            row[f"{v}_oq_r2"] = _r2(oq_t, R.oq128(e))
            if v == "stationary":
                row["rms"] = float(np.nanmedian(np.sqrt(np.mean((e - tru) ** 2, 1))))
                cr, ca = D9.closure(e)
                row["closing_rate_r2"] = _r2(np.log(cr_t), np.log(np.maximum(cr, 1e-9)))
                dt = np.abs(((ca - ca_t) + 0.5) % 1 - 0.5)
                row["closure_timing"] = float(np.nanmedian(dt))
        J["heads"][k] = row
        L.append(f"{k} ({row['epochs']} epochs): misfit " + " / ".join(f"{row[v][0]:.2f} [{row[v][1]:.2f}, {row[v][2]:.2f}]" for v in VERSIONS)
                 + f"; OQ R^2 {row['stationary_oq_r2']:.2f} (moving " + " / ".join(f"{row[f'{v}_oq_r2']:.2f}" for v in D36.KINDS)
                 + f"); RMS {row['rms']:.4f}; closing rate R^2 {row['closing_rate_r2']:.2f}; closure timing {row['closure_timing']:.3f}")
        L.append(f"    stationary by f0 third " + " / ".join(f"{x:.2f}" for x in row["stationary_thirds"])
                 + "; drift by f0 third " + " / ".join(f"{x:.2f}" for x in row["drift_thirds"])
                 + "; stationary by family " + ", ".join(f"{f_} {x:.2f}" for f_, x in row["stationary_families"].items()))
    passing = {}
    for a in DECIDE:
        ok = []
        for tk in TRUNKS:
            row = J["heads"].get(f"{tk}_{a}")
            if row is None:
                ok.append(False)
                continue
            ok.append(all(row[v][0] <= BAR for v in D36.KINDS) and row["stationary_oq_r2"] >= BAR_OQ)
        J["rule"][a] = {"passes_both_trunks": bool(all(ok)), "per_trunk": ok}
        if all(ok):
            passing[a] = float(np.mean([J["heads"][f"{tk}_{a}"][v][0] for tk in TRUNKS for v in D36.KINDS]))
        L.append(f"{a}: moving-f0 misfit <= {BAR} on every contour and OQ R^2 >= {BAR_OQ}, per trunk: "
                 + ", ".join(f"{tk} {'yes' if o else 'no'}" for tk, o in zip(TRUNKS, ok)))
    if passing:
        best = min(passing, key=passing.get)
        verdict = f"A3's pulse head works: {best} (moving-f0 misfit mean {passing[best]:.2f} dB)"
    else:
        verdict = "the spectrum and the shape still pull apart: no deciding arm meets both bars on both trunks"
    noise = []
    for tk in TRUNKS:
        a, b = J["heads"].get(f"{tk}_LS1"), J["heads"].get(f"{tk}_LS1b")
        if a and b:
            noise.append(f"{tk}: " + " / ".join(f"{b[v][0] - a[v][0]:+.2f}" for v in VERSIONS)
                         + f" dB, OQ R^2 {b['stationary_oq_r2'] - a['stationary_oq_r2']:+.2f}")
    L.append("Second initialisation (LS1b - LS1): " + "; ".join(noise))
    J["verdict"] = verdict
    L.append(f"Reading (both trunks): {verdict}")
    (REP / "d243.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "d243.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heads":
        heads(sys.argv[2], sys.argv[3])
    else:
        {"truth": truth, "score": score, "report": report}[cmd]()
