r"""D-224: where does D-223's area pulse go missing? Clip-level probes on clean and channel-augmented audio, from B+I's
trunk (H), the VQT (V), the harmonic amplitudes (K), and with the true tract given (V+T, K+T). See decisions.md D-224.

    python d224_pulse_sources.py features   (GPU, short bursts: clip-mean h and VQT, clean and augmented)
    python d224_pulse_sources.py inputs     (CPU, a process pool: harmonic amplitudes, the tract at the VQT's bins and at
                                             the harmonics, geometry, closed poles)
    python d224_pulse_sources.py probes     (CPU: ridge and clip-level MLP per arm; the controls)
    python d224_pulse_sources.py score      (CPU, a process pool: re-render the null and every arm's estimates)
    python d224_pulse_sources.py report

Clips, audio and convention labels are D-223's (cache/d223). The labels are re-centred on their peak.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "scripts/analysis"
sys.path.insert(0, str(HERE))
import d223_area_pulse_probe as P  # noqa: E402  (its CACHE: D223_CACHE)

CACHE = Path(os.environ.get("D224_CACHE", ROOT / "cache/d224"))
REP = Path(os.environ.get("D224_REP", ROOT / "reports/analysis/d224"))
WORKERS = int(os.environ.get("D224_WORKERS", "24"))
H_TRUNKS = ("bi1", "bi2")
KMAX = 60
SEED = 224
LAMS = (0.1, 1.0, 10.0, 100.0, 1000.0)
ARMS = ("H_bi1", "H_bi2", "V", "K", "VT", "KT", "Haug_bi1", "Haug_bi2", "Vaug")
BAR_OQ, D_OQ, D_MIS = 0.6, 0.2, 1.0
GATE_POLES, GATE_F0 = 0.8, 0.9


def centre(L):
    """Circular shift so each row's peak sits at NPT // 2."""
    n = L.shape[1]
    return np.stack([np.roll(x, n // 2 - int(np.argmax(x))) for x in L])


# ---------------------------------------------------------------- features (GPU)

def features():
    import torch
    d203 = P._d203()
    d45 = P._mod("d045_discriminator")
    from vocal_analysis.device import DeviceConfig, setup_device
    from vocal_analysis.features.vqt import HOP, TorchVQT
    from vocal_analysis.synth.channel import ChannelConfig, augment
    dev = setup_device(DeviceConfig(device=os.environ.get("VA_DEVICE", "cuda")))
    cfg3 = json.load(open(d45.TEACHER_V3_CFG))
    channel = ChannelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg3["channel"].items()})
    nf_ = int(P.FADE * P.FS)
    fade = 0.5 - 0.5 * np.cos(np.pi * np.arange(nf_) / nf_)
    lo, hi = int(P.WIN[0] * 100), int(P.WIN[1] * 100)
    CACHE.mkdir(parents=True, exist_ok=True)

    def audio(which, j, aug):
        x = np.load(P.CACHE / which / f"{j:05d}.npz")["audio"].astype(np.float64)
        x[:nf_] *= fade
        x[-nf_:] *= fade[::-1]
        if aug:
            x = augment(x, np.random.default_rng([P.SETS[which][0], j]), channel, np.ones(len(x), bool),
                        codec_stream=False)[0]
        return x.astype(np.float32)

    vq = TorchVQT(dev)
    for which in P.SETS:
        out = CACHE / f"feat_{which}.npz"
        if out.exists():
            continue
        meta = P._meta(which)
        n = P.SETS[which][1]
        F = {k: np.full((n, 128), np.nan, np.float32) for k in [f"{a}_{tk}" for a in ("H", "Haug") for tk in H_TRUNKS]}
        F.update({k: np.full((n, 363), np.nan, np.float32) for k in ("V", "Vaug")})
        for tk in H_TRUNKS:
            m = d203.V31(P.CKPT[tk], dev)
            for aug in (False, True):
                key = f"{'Haug' if aug else 'H'}_{tk}"
                for j in range(n):
                    if not meta["valid"][j]:
                        continue
                    r = m.file(audio(which, j, aug))
                    ok = (r["voiced_p"] > 0.5) & (r["sonorant_p"] > 0.5) & (r["f0"] > 0)
                    ok[:lo] = False
                    ok[hi:] = False
                    if ok.any():
                        F[key][j] = r["h"][ok].mean(0)
                print(f"features {which} {key}: {int(np.isfinite(F[key][:, 0]).sum())} clips with frames", flush=True)
            del m
            torch.cuda.empty_cache()
        for aug in (False, True):
            key = "Vaug" if aug else "V"
            for j in range(n):
                if not meta["valid"][j]:
                    continue
                x = audio(which, j, aug)
                with torch.inference_mode():
                    lp = vq.log_power(torch.from_numpy(x)[None].to(dev), len(x) // HOP + 1)[0].float().cpu().numpy()
                v = lp[:, lo:hi].mean(1)
                F[key][j] = v - v.mean()
            print(f"features {which} {key} done", flush=True)
        np.savez(out, **F)


# ---------------------------------------------------------------- inputs (CPU)

def _mag_db(ir, freqs):
    nfft = 1 << 15
    S = np.abs(np.fft.rfft(ir, nfft))
    fr = np.arange(len(S)) * P.FS / nfft
    return 20 * np.log10(np.interp(freqs, fr, S) + 1e-12)


def _inputs_one(args):
    which, i = args
    from voice_analyser_synth.synth import coupling, tract, tube
    from voice_analyser_synth.synth import interactive as isrc
    from vocal_analysis.features.vqt import bin_frequencies
    d9 = P._d9(P.SETS[which][0])
    d = d9._draw(i)
    z = np.load(P.CACHE / which / f"{i:05d}.npz")
    y = z["audio"].astype(np.float64)
    L = d["L"]
    shape = tube.build_shape(d["q1"], d["q2"], L, area_scale=(L / tube.STORY_LENGTH_CM) ** 2)
    g = coupling.sample_glottis(np.random.default_rng(d["glottis_rng"]), L)
    resp = isrc.tract_responses(shape, P.FS, sub_scale=g.sub_scale, sub_gain=1.0, z_rolloff_hz=7000.0)
    f0 = d["f0"]
    a, hs = P.harm_db(y, f0)
    k = min(len(a), KMAX)
    amp, mask = np.zeros(KMAX), np.zeros(KMAX)
    amp[:k], mask[:k] = a[:k], 1.0
    harm_f = f0 * np.arange(1, KMAX + 1)
    Hh, Zh = _mag_db(resp.h, harm_f), _mag_db(resp.z, harm_f)
    vb = bin_frequencies()
    Hv, Zv = _mag_db(resp.h, vb), _mag_db(resp.z, vb)
    fp, _ = tube.poles(shape, float(tract.F_MAX_HZ))
    fp = np.asarray(fp, float)
    return {"amp": amp, "mask": mask, "Hh": Hh, "Zh": Zh, "Hv": Hv, "Zv": Zv,
            "geom": np.array([L, g.depth_cm, g.length_cm, g.sub_scale]),
            "poles": np.r_[fp[:3], np.full(max(0, 3 - len(fp)), np.nan)][:3], "f0": f0}


def inputs():
    for which, (_, n) in P.SETS.items():
        out = CACHE / f"inputs_{which}.npz"
        if out.exists():
            continue
        meta = P._meta(which)
        ids = [int(i) for i in np.flatnonzero(meta["valid"])]
        with ProcessPoolExecutor(WORKERS) as ex:
            R = list(ex.map(_inputs_one, [(which, i) for i in ids], chunksize=8))
        D = {}
        for key in R[0]:
            shp = np.shape(R[0][key])
            arr = np.full((n,) + shp, np.nan)
            for i, r in zip(ids, R):
                arr[i] = r[key]
            D[key] = arr
        np.savez(out, **D)
        print(f"inputs {which}: {len(ids)} clips", flush=True)


# ---------------------------------------------------------------- arms

def _arm_X(which, arm):
    F = np.load(CACHE / f"feat_{which}.npz")
    I = np.load(CACHE / f"inputs_{which}.npz")
    if arm in F.files:
        return F[arm].astype(float)
    amp, mask = I["amp"], I["mask"]
    lowest = np.nanmin(np.where(mask > 0, amp, np.inf), 1, keepdims=True)
    a = np.where(mask > 0, amp, lowest)
    a = a - np.nansum(a * mask, 1, keepdims=True) / np.maximum(mask.sum(1, keepdims=True), 1)
    K = np.c_[a, mask]
    if arm == "K":
        return K
    Hh = I["Hh"] - I["Hh"].mean(1, keepdims=True)
    if arm == "KT":
        src = np.where(mask > 0, a - Hh, 0.0)
        return np.c_[K, Hh, I["Zh"], src, I["geom"]]
    if arm == "VT":
        Hv = I["Hv"] - I["Hv"].mean(1, keepdims=True)
        return np.c_[F["V"].astype(float), Hv, I["Zv"], I["geom"]]
    raise KeyError(arm)


def _targets(which):
    meta = P._meta(which)
    lab = np.full_like(meta["label"], np.nan, dtype=float)
    v = meta["valid"]
    lab[v] = centre(meta["label"][v].astype(float))
    return np.c_[lab, meta["oq"], meta["close"]]


def _controls(which):
    """log F1-F3, log f0 (the gates), then the speed quotient and gap (reported)."""
    I = np.load(CACHE / f"inputs_{which}.npz")
    m = P._meta(which)
    return np.c_[np.log(I["poles"]), np.log(I["f0"]), m["sq"], m["gap"]]


# ---------------------------------------------------------------- probes (CPU)

def _std(Xtr):
    m, s = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-6
    return m, s


def _ridge(Xtr, Ytr, Xva, Yva):
    """Best penalty by held-out standardised MSE; returns (loss, predict fn, lam)."""
    mx, sx = _std(Xtr)
    my, sy = _std(Ytr)
    A = np.c_[(Xtr - mx) / sx, np.ones(len(Xtr))]
    B = np.c_[(Xva - mx) / sx, np.ones(len(Xva))]
    Yt = (Ytr - my) / sy
    Yv = (Yva - my) / sy
    best = None
    G, R = A.T @ A, A.T @ Yt
    for lam in LAMS:
        reg = lam * np.eye(A.shape[1])
        reg[-1, -1] = 0.0
        W = np.linalg.solve(G + reg, R)
        loss = float(np.mean((B @ W - Yv) ** 2))
        if best is None or loss < best[0]:
            best = (loss, W, lam)
    loss, W, lam = best
    return loss, (lambda X: np.c_[(X - mx) / sx, np.ones(len(X))] @ W * sy + my), lam


def _mlp(Xtr, Ytr, Xva, Yva):
    import torch
    torch.manual_seed(SEED)
    torch.set_num_threads(8)
    mx, sx = _std(Xtr)
    my, sy = _std(Ytr)

    def T(x, m, s):
        return torch.from_numpy(((x - m) / s).astype(np.float32))
    xt, yt, xv, yv = T(Xtr, mx, sx), T(Ytr, my, sy), T(Xva, mx, sx), T(Yva, my, sy)
    net = torch.nn.Sequential(torch.nn.Linear(xt.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(256, yt.shape[1]))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(SEED)
    best, state, wait, ep = np.inf, None, 0, 0
    for ep in range(300):
        net.train()
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(xt), 256):
            b = perm[i:i + 256]
            loss = torch.nn.functional.mse_loss(net(xt[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(torch.nn.functional.mse_loss(net(xv), yv))
        if vl < best - 1e-5:
            best, wait = vl, 0
            state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 10:
                break
    net.load_state_dict(state)
    net.eval()

    def pred(X):
        with torch.no_grad():
            return net(T(X, mx, sx)).numpy().astype(float) * sy + my
    return best, pred, ep + 1


def _split(ok):
    keep = np.flatnonzero(ok)
    rng = np.random.default_rng(SEED)
    hold = np.zeros(len(ok), bool)
    hold[rng.choice(keep, len(keep) // 10, replace=False)] = True
    return keep[~hold[keep]], keep[hold[keep]]


def _fit_pair(Xt, Yt, tr, va, Xe):
    lr, pr, lam = _ridge(Xt[tr], Yt[tr], Xt[va], Yt[va])
    lm, pm, ep = _mlp(Xt[tr], Yt[tr], Xt[va], Yt[va])
    use = "ridge" if lr <= lm else "mlp"
    return {"ridge": pr(Xe), "mlp": pm(Xe), "use": use, "loss_ridge": lr, "loss_mlp": lm, "lam": lam, "epochs": ep}


def probes():
    Yt, Ye = _targets("train"), _targets("eval")
    Ct, Ce = _controls("train"), _controls("eval")
    mt, me = P._meta("train"), P._meta("eval")
    for arm in ARMS:
        out = CACHE / f"probe_{arm}.npz"
        if out.exists():
            continue
        Xt, Xe = _arm_X("train", arm), _arm_X("eval", arm)
        ok_t = mt["valid"] & np.all(np.isfinite(Xt), 1) & np.all(np.isfinite(Yt), 1) & np.all(np.isfinite(Ct), 1)
        ok_e = me["valid"] & np.all(np.isfinite(Xe), 1)
        tr, va = _split(ok_t)
        Xe0 = np.where(ok_e[:, None], Xe, 0.0)
        r = _fit_pair(Xt, Yt, tr, va, Xe0)
        c = _fit_pair(Xt, Ct, tr, va, Xe0)
        est = {k: np.where(ok_e[:, None], r[k], np.nan) for k in ("ridge", "mlp")}
        cest = {k: np.where(ok_e[:, None], c[k], np.nan) for k in ("ridge", "mlp")}
        np.savez(out, est=est[r["use"]], est_ridge=est["ridge"], est_mlp=est["mlp"], use=r["use"],
                 loss_ridge=r["loss_ridge"], loss_mlp=r["loss_mlp"], lam=r["lam"], epochs=r["epochs"],
                 ctrl=cest[c["use"]], ctrl_use=c["use"], n_train=len(tr), n_eval_missing=int((me["valid"] & ~ok_e).sum()))
        print(f"probe {arm}: {len(tr)} training clips; ridge {r['loss_ridge']:.3f} (lam {r['lam']}), mlp {r['loss_mlp']:.3f} "
              f"({r['epochs']} epochs) -> {r['use']}; controls -> {c['use']}", flush=True)


# ---------------------------------------------------------------- score

def _score_one(args):
    i, pulses = args
    out = CACHE / "score" / f"{i:05d}.json"
    if out.exists():
        return
    d9 = P._d9(P.SETS["eval"][0])
    d = d9._draw(i)
    z = np.load(P.CACHE / "eval" / f"{i:05d}.npz")
    y, peak = z["audio"].astype(np.float64), float(z["peak"])
    resp, gN = P._geom(d9, d)
    res = {}
    for k, c in pulses.items():
        if c is None or not np.all(np.isfinite(c)) or np.max(c) <= 0:
            res[k] = None
            continue
        res[k] = P.misfit(y, P.rerender(P.area_from(c, d["f0"], len(y), peak), resp, gN, len(y)), d["f0"])
    out.write_text(json.dumps(res))


def score():
    me = P._meta("eval")
    Yt = _targets("train")
    null = np.nanmean(Yt[P._meta("train")["valid"], :P.NPT], 0)
    np.save(CACHE / "null_pulse.npy", null)
    est = {a: np.load(CACHE / f"probe_{a}.npz")["est"] for a in ARMS}
    (CACHE / "score").mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in np.flatnonzero(me["valid"]):
        if (CACHE / "score" / f"{int(i):05d}.json").exists():
            continue
        p = {"null": null}
        for a in ARMS:
            e = est[a][i, :P.NPT]
            p[a] = e if np.all(np.isfinite(e)) else None
        jobs.append((int(i), p))
    with ProcessPoolExecutor(WORKERS) as ex:
        for k, _ in enumerate(ex.map(_score_one, jobs, chunksize=4)):
            if (k + 1) % 250 == 0:
                print(f"score: {k + 1} / {len(jobs)}", flush=True)
    print(f"score: {len(jobs)} clips", flush=True)


# ---------------------------------------------------------------- report

def report():
    REP.mkdir(parents=True, exist_ok=True)
    mt, me = P._meta("train"), P._meta("eval")
    ids = np.flatnonzero(me["valid"])
    S = {int(i): json.loads((CACHE / "score" / f"{i:05d}.json").read_text()) for i in ids}
    Ye = _targets("eval")[ids]
    Ce = _controls("eval")[ids]
    lab = Ye[:, :P.NPT]
    f0, L, fam = me["f0"][ids], me["L"][ids], me["family"][ids].astype(int)
    lower = f0 < P.F0_EDGES[2]
    floor = me["floor_all"][ids]

    def col(k, b="all"):
        return np.array([S[i][k][b] if S[i].get(k) is not None else np.nan for i in ids])
    nullm = col("null")
    J = {"floor": P._med(floor), "null": P._med(nullm)}
    J["bar"] = bar = (J["floor"] + J["null"]) / 2
    J["floor_lower"], J["null_lower"] = P._med(floor[lower]), P._med(nullm[lower])
    J["bar_lower"] = (J["floor_lower"] + J["null_lower"]) / 2
    rng = np.random.default_rng([SEED, 1])
    fam_names = ("Rosenberg", "LF-derived", "CHIMERA")
    lines = [f"D-224: where the pulse goes missing. D-223's clips (evaluation {len(ids)} valid of {len(me['valid'])}); "
             "labels centred on their peak.",
             f"Floor {J['floor']:.2f} dB, null (re-centred mean pulse) {J['null']:.2f}, bar {bar:.2f}; lower two f0 thirds "
             f"(< {P.F0_EDGES[2]:.0f} Hz): floor {J['floor_lower']:.2f}, null {J['null_lower']:.2f}, bar {J['bar_lower']:.2f}",
             "Dropped clips (no valid member) by family: " + ", ".join(
                 f"{fam_names[k]} {int((~mt['valid'] & (mt['family'] == k)).sum()) + int((~me['valid'] & (me['family'] == k)).sum())}"
                 for k in range(3)) + "; by f0 third: " + ", ".join(
                 f"{a:.0f}-{b:.0f} Hz {int(sum(((~m['valid']) & (m['f0'] >= a) & (m['f0'] < b + 1e-9)).sum() for m in (mt, me)))}"
                 for a, b in zip(P.F0_EDGES[:-1], P.F0_EDGES[1:])), ""]
    A = {}
    for arm in ARMS:
        z = np.load(CACHE / f"probe_{arm}.npz")
        est = z["est"][ids]
        mis = col(arm)
        e = np.maximum(est[:, :P.NPT], 0)
        en = e / np.maximum(e.max(1, keepdims=True), 1e-12)
        err = np.sqrt(np.mean((en - lab) ** 2, 1))
        mir = centre(lab[:, ::-1].copy())
        err_m = np.minimum(err, np.sqrt(np.mean((en - mir) ** 2, 1)))
        ctrl = z["ctrl"][ids]
        r2p = [P._r2(Ce[:, k], ctrl[:, k]) for k in range(3)]
        r2f0 = P._r2(Ce[:, 3], ctrl[:, 3])
        isH = arm.startswith("H")
        gate = bool(np.mean(r2p) >= GATE_POLES and (r2f0 >= GATE_F0 if arm in ("V", "Vaug") else True))
        T = {"use": str(z["use"]), "loss_ridge": float(z["loss_ridge"]), "loss_mlp": float(z["loss_mlp"]),
             "lam": float(z["lam"]), "epochs": int(z["epochs"]), "missing": int(np.isnan(est[:, 0]).sum()),
             "failed": int(np.sum(~np.isfinite(mis) & np.isfinite(est[:, 0]))),
             "median": P._med(mis), "ci": P._boot_med(mis, rng), "p90": float(np.nanpercentile(mis, 90)),
             "median_lower": P._med(mis[lower]),
             "r2_oq": P._r2(Ye[:, P.NPT], est[:, P.NPT]), "r2_close": P._r2(Ye[:, P.NPT + 1], est[:, P.NPT + 1]),
             "r2_oq_lower": P._r2(Ye[lower, P.NPT], est[lower, P.NPT]),
             "r2_sq": P._r2(Ce[:, 4], ctrl[:, 4]), "r2_gap": P._r2(Ce[:, 5], ctrl[:, 5]),
             "label_err": float(np.nanmedian(err)), "label_err_mirror": float(np.nanmedian(err_m)),
             "r2_poles": r2p, "r2_logf0": r2f0, "gate": gate,
             "spearman": P._spearman(err, mis),
             "bands": {f"b{b}": P._med(col(arm, f"b{b}")) for b in range(len(P.BANDS))},
             "by_family": [P._med(mis[fam == k]) for k in range(3)],
             "by_f0": [P._med(mis[(f0 >= a) & (f0 < b + 1e-9)]) for a, b in zip(P.F0_EDGES[:-1], P.F0_EDGES[1:])],
             "by_L": [P._med(mis[(L >= a) & (L < b + 1e-9)]) for a, b in zip(P.L_EDGES[:-1], P.L_EDGES[1:])]}
        T["reads"] = bool(T["median"] <= bar and T["r2_oq"] >= BAR_OQ)
        T["reads_lower"] = bool(T["median_lower"] <= J["bar_lower"] and T["r2_oq_lower"] >= BAR_OQ)
        A[arm] = T
        # reported, ridge and MLP separately
        for k in ("ridge", "mlp"):
            T[f"r2_oq_{k}"] = P._r2(Ye[:, P.NPT], z[f"est_{k}"][ids, P.NPT])
        lines += [f"{arm}: deciding probe {T['use']} (held-out loss ridge {T['loss_ridge']:.3f} at penalty {T['lam']:g}, "
                  f"MLP {T['loss_mlp']:.3f} after {T['epochs']} epochs); {T['missing']} without input, {T['failed']} failed "
                  f"re-renders; controls: F1-F3 R^2 {', '.join(f'{x:.3f}' for x in r2p)}, log f0 {r2f0:.3f} "
                  f"({'pass' if gate else 'FAIL: broken'})",
                  f"  misfit median {T['median']:.2f} dB (95 % {np.round(T['ci'], 2).tolist()}), 90th {T['p90']:.2f}; open "
                  f"quotient R^2 {T['r2_oq']:.3f} (ridge {T['r2_oq_ridge']:.3f}, MLP {T['r2_oq_mlp']:.3f}), closing slope "
                  f"{T['r2_close']:.3f}, speed quotient {T['r2_sq']:.3f}, gap {T['r2_gap']:.3f}; {'READS the pulse' if T['reads'] else 'does not read the pulse'}",
                  f"  lower two f0 thirds: misfit {T['median_lower']:.2f}, open quotient R^2 {T['r2_oq_lower']:.3f} "
                  f"({'reads' if T['reads_lower'] else 'does not read'})",
                  f"  label error {T['label_err']:.3f} (mirror-invariant {T['label_err_mirror']:.3f}); Spearman against "
                  f"misfit {T['spearman']:.2f}",
                  "  misfit by band " + ", ".join(f"{v:.2f}" for v in T["bands"].values()) + "; by family "
                  + ", ".join(f"{v:.2f}" for v in T["by_family"]) + "; by f0 third " + ", ".join(f"{v:.2f}" for v in T["by_f0"])
                  + "; by length third " + ", ".join(f"{v:.2f}" for v in T["by_L"]), ""]

    def H(prefix):
        a = [A[f"{prefix}_{t}"] for t in H_TRUNKS]
        return {"r2_oq": float(np.mean([x["r2_oq"] for x in a])), "median": float(np.mean([x["median"] for x in a])),
                "gate": all(x["gate"] for x in a), "reads": all(x["reads"] for x in a)}
    G = {"H": H("H"), "Haug": H("Haug"), **{a: A[a] for a in ("V", "K", "VT", "KT", "Vaug")}}

    def more(a, b):
        return bool(G[a]["gate"] and G[b]["gate"] and G[a]["r2_oq"] >= G[b]["r2_oq"] + D_OQ
                    and G[a]["median"] <= G[b]["median"] - D_MIS)
    R = {"channel": more("H", "Haug"),
         "trunk": more("V", "H") or more("K", "H"),
         "separation": (more("VT", "V") and more("VT", "K")) or (more("KT", "V") and more("KT", "K")),
         "representation": bool(G["KT"]["gate"] and not G["KT"]["reads"]),
         "reads": {a: bool(G[a]["reads"] and G[a]["gate"]) for a in G}}
    J["arms"], J["groups"], J["reading"] = A, G, R
    lines += [f"H (seeds' mean): open quotient R^2 {G['H']['r2_oq']:.3f}, misfit {G['H']['median']:.2f}; augmented "
              f"{G['Haug']['r2_oq']:.3f}, {G['Haug']['median']:.2f}", "",
              "READING (registered; not exclusive):",
              f"  (1) the channel destroys the cues (clean H reads more than augmented H): {R['channel']}",
              f"  (2) the trunk discards the pulse (V or K reads more than H): {R['trunk']}",
              f"  (3) source-tract separation is the hard part (V+T or K+T reads more than both V and K): {R['separation']}",
              f"  (4) the magnitude representation is the limit (K+T doesn't read the pulse): {R['representation']}",
              "  reads the pulse: " + ", ".join(f"{a} {v}" for a, v in R["reads"].items())]
    (REP / "d224.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "d224.json").write_text(json.dumps(J, indent=1, default=float), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    {"features": features, "inputs": inputs, "probes": probes, "score": score, "report": report}[sys.argv[1]]()
