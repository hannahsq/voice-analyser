r"""D-237: do the phase heads learn to ignore a microphone's phase response when they're trained through one?

D-238's pre-registration found that a microphone-like high-pass shifts the phase heads' open quotient by +0.02 to
+0.07 (median) on synthetic clips, as much as their own error, and that a zero-phase filter barely moves it. Here each
training clip passes one random causal high-pass (seeded per clip) before the phase sets are read; the heads are
D-232's, retrained unchanged on the filtered sets. The trunk's pooled features H stay those of the unfiltered clip,
so only the phase input changes.

    feats WHICH   the four phase sets (D-234 / D-235's 4-cycle framing at each trunk's estimated f0) on filtered
                  audio: train (one random filter per clip), eval (one random filter per clip, and a fixed grid)
    heads         PD, ALL and ALL2 (second initialisation) per trunk on the filtered training sets; weights saved
    report        clean, randomly filtered and grid evaluation against D-234 / D-235's heads (retrained in
                  cache/d238/heads, identical to the cached ones)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d223_area_pulse_probe as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("D237_CACHE", ROOT / "cache/d237"))
REP = Path(os.environ.get("D237_REP", ROOT / "reports/analysis/d237"))
SMOKE_N = int(os.environ["D237_SMOKE_N"]) if "D237_SMOKE_N" in os.environ else None
WORKERS = int(os.environ.get("D237_WORKERS", "16"))
SEED = 237
TRUNKS = ("bi1", "bi2")
P_NONE = 0.2
FC = (10.0, 150.0)  # Hz, log-uniform
GRID = (("hp1_20", (1, 20.0, False)), ("hp1_50", (1, 50.0, False)), ("hp1_80", (1, 80.0, False)),
        ("hp2_20", (2, 20.0, False)), ("hp2_50", (2, 50.0, False)), ("hp2_80", (2, 80.0, False)),
        ("zero_phase_hp1_80", (1, 80.0, True)))
N_BOOT = 1000
D_RMS, D_OQ = 0.005, 0.05  # D-233's "kept"


def draw(which, i):
    """The random filter of clip i: None, or (order, cutoff Hz, zero-phase False)."""
    rng = np.random.default_rng([SEED, i, 0 if which == "train" else 1])
    if rng.random() < P_NONE:
        return None
    return int(rng.choice([1, 2])), float(np.exp(rng.uniform(np.log(FC[0]), np.log(FC[1])))), False


def hp(y, spec):
    from scipy.signal import butter, sosfilt, sosfiltfilt
    if spec is None:
        return y
    order, fc, zero = spec
    sos = butter(order, fc, "highpass", fs=P.FS, output="sos")
    return sosfiltfilt(sos, y) if zero else sosfilt(sos, y)


def _sets(z, f0, lag):
    import d225_hb_pulse_head as R
    import d234_short_frames as D34
    import d235_all_short_frames as D35
    r, st, cc = D35.clip_short(z, f0, R.KH, lag)
    return r, D34.pd_short(z, f0, R.KH), st, cc


def _one(args):
    which, i, f0s, lag = args
    y = np.load(P.CACHE / which / f"{i:05d}.npz")["audio"].astype(np.float64)
    conds = [("rand", draw(which, i))] + (list(GRID) if which == "eval" else [])
    return i, {(c, tk): _sets(hp(y, spec), f0, lag) for c, spec in conds for tk, f0 in f0s.items()}


DIMS = None


def _dims():
    import d225_hb_pulse_head as R
    import d231_phase_feature_probe as D31
    return (("rps", 2 * R.KH), ("pd", 2 * (R.KH - 1)), ("st", D31.NST * (1 + 2 * D31.NB)), ("cc", D31.NCC + D31.NSEG + 1))


def feats(which):
    from concurrent.futures import ProcessPoolExecutor
    import d231_phase_feature_probe as D31
    out = CACHE / f"feat_{which}.npz"
    if out.exists():
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    lag = float(np.load(D31.CACHE / "feat_train.npz")["lag"])
    F0 = dict(np.load(ROOT / "cache/d233" / f"f0_{which}.npz"))
    n = P.SETS[which][1]
    valid = P._meta(which)["valid"]
    ids = np.flatnonzero(valid & np.all([np.isfinite(F0[f"f0_{tk}"]) for tk in TRUNKS], 0))[:SMOKE_N]
    conds = ["rand"] + ([c for c, _ in GRID] if which == "eval" else [])
    arr = {f"{s}_{c}_{tk}": np.full((n, d), np.nan) for s, d in _dims() for c in conds for tk in TRUNKS}
    jobs = [(which, int(i), {tk: float(F0[f"f0_{tk}"][i]) for tk in TRUNKS}, lag) for i in ids]
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, o in ex.map(_one, jobs, chunksize=4):
            for (c, tk), vals in o.items():
                for (s, _), v in zip(_dims(), vals):
                    if v is not None:
                        arr[f"{s}_{c}_{tk}"][i] = v
    spec = [draw(which, int(i)) for i in ids]
    np.savez(out, ids=ids, order=np.array([0 if s is None else s[0] for s in spec]),
             fc=np.array([np.nan if s is None else s[1] for s in spec]), **arr)
    print(f"feats {which}: {len(ids)} clips, {len(conds)} conditions ({time.time() - t0:.0f} s)", flush=True)


def X_of(which, tk, arm, cond):
    """The head input: H with PD (arm PD) or the four sets (ALL, ALL2) under a condition: 'clean' (D-234 / D-235's
    cached sets), 'rand' or a grid name (this entry's)."""
    import d224_pulse_sources as Q
    H = Q._arm_X(which, f"H_{tk}")
    if cond == "clean":
        F = np.load(ROOT / "cache/d235" / f"feat_{which}.npz")
        s = {"rps": F[f"rps_{tk}"], "pd": np.load(ROOT / "cache/d234" / f"feat_{which}.npz")[f"pds_{tk}"],
             "st": F[f"st_{tk}"], "cc": F[f"cc_{tk}"]}
    else:
        F = np.load(CACHE / f"feat_{which}.npz")
        s = {k: F[f"{k}_{cond}_{tk}"] for k in ("rps", "pd", "st", "cc")}
    return np.c_[H, s["pd"]] if arm == "PD" else np.c_[H, s["rps"], s["pd"], s["st"], s["cc"]]


def heads():
    """D-232's head training, unchanged but for the (filtered) training input; weights saved."""
    import torch
    import d224_pulse_sources as Q
    import d225_hb_pulse_head as R
    import d227_true_area_head as T7
    import d232_phase_input_head as D32
    torch.set_num_threads(D32.THREADS)
    (CACHE / "heads").mkdir(parents=True, exist_ok=True)
    mt = P._meta("train")
    Tt = T7._truth("train")["area"]
    for tk in TRUNKS:
        for arm in ("PD", "ALL", "ALL2"):
            outp = CACHE / "heads" / f"H_{tk}_{arm}.pt"
            if outp.exists():
                continue
            Xt = X_of("train", tk, arm, "rand")
            ok_t = mt["valid"] & np.all(np.isfinite(Q._arm_X("train", f"H_{tk}")), 1) & np.all(np.isfinite(Tt), 1)
            if SMOKE_N:
                ok_t &= np.all(np.isfinite(Xt), 1)
            tr, va = Q._split(ok_t)
            t_mean = np.nanmean(Tt[tr], 0)
            _, _, Vt = np.linalg.svd(Tt[tr] - t_mean, full_matrices=False)
            V, M0 = torch.from_numpy(np.ascontiguousarray(Vt[:D32.NPC])), torch.from_numpy(t_mean)
            TT = torch.from_numpy(np.nan_to_num(Tt))
            mx, sx = Q._std(Xt[tr])
            XT = torch.from_numpy(np.nan_to_num((Xt - mx) / sx).astype(np.float64))
            torch.manual_seed(R.SEED + 1 if arm == "ALL2" else R.SEED)
            net = _net(XT.shape[1])
            with torch.no_grad():
                net[-1].weight.mul_(0.1)
                net[-1].bias.zero_()
            opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
            loss_of = lambda b: (M0 + net(XT[b]) @ V - TT[b]).abs().mean(1).mean()  # noqa: E731
            best, state, wait, n_ep = np.inf, None, 0, 0
            rng = np.random.default_rng([R.SEED, R.LOSSES.index("L")])
            t0 = time.time()
            for _ in range(D32.MAX_EPOCHS if not SMOKE_N else 2):
                n_ep += 1
                net.train()
                perm = rng.permutation(tr)
                for s in range(0, len(perm), R.BATCH):
                    loss = loss_of(perm[s:s + R.BATCH])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    v = sum(float(loss_of(va[s:s + R.BATCH])) * len(va[s:s + R.BATCH])
                            for s in range(0, len(va), R.BATCH)) / len(va)
                if not np.isfinite(best) or v < best - 1e-4 * abs(best):
                    best, wait = v, 0
                    state = {k: x.detach().clone() for k, x in net.state_dict().items()}
                else:
                    wait += 1
                    if wait >= R.PATIENCE:
                        break
            torch.save({"state": state, "mx": mx, "sx": sx, "V": V, "M0": M0, "epochs": n_ep, "best": best}, outp)
            print(f"head {tk} {arm}: {n_ep} epochs, best held {best:.6f} ({time.time() - t0:.0f} s)", flush=True)


def _net(n_in):
    import torch
    import d232_phase_input_head as D32
    return torch.nn.Sequential(torch.nn.Linear(n_in, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                               torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                               torch.nn.Linear(256, D32.NPC)).double()


def estimate(path, X):
    import torch
    ck = torch.load(path, weights_only=False)
    net = _net(X.shape[1])
    net.load_state_dict(ck["state"])
    net.eval()
    ok = np.all(np.isfinite(X), 1)
    with torch.no_grad():
        e = (ck["M0"] + net(torch.from_numpy(np.nan_to_num((np.where(ok[:, None], X, 0) - ck["mx"]) / ck["sx"]))) @ ck["V"]).numpy()
    e[~ok] = np.nan
    return e


def report():
    import d225_hb_pulse_head as R
    import d227_true_area_head as T7
    import d228_unnormalised_head as D8
    import d229_derivative_head as D9
    REP.mkdir(parents=True, exist_ok=True)
    F = np.load(CACHE / "feat_eval.npz")
    ids = F["ids"]
    tru = T7._truth("eval")["area"][ids]
    oq_t = R.oq128(tru)
    lc_t = np.log(D9.closure(tru)[0])
    cur = ROOT / "cache/d238/heads"
    heads_ = {"cur_PD": lambda tk: cur / f"H_{tk}_PD.pt", "cur_ALL": lambda tk: cur / f"H_{tk}_ALL.pt",
              "aug_PD": lambda tk: CACHE / "heads" / f"H_{tk}_PD.pt", "aug_ALL": lambda tk: CACHE / "heads" / f"H_{tk}_ALL.pt",
              "aug_ALL2": lambda tk: CACHE / "heads" / f"H_{tk}_ALL2.pt"}
    conds = ["clean", "rand"] + [c for c, _ in GRID]
    lines = [f"D-237: phase heads trained through random microphone-like high-passes (none {P_NONE:.0%}; else order 1 or 2,"
             f" cutoff log-uniform {FC[0]:g}-{FC[1]:g} Hz). Evaluation clips: {len(ids)}.",
             "Per head and condition: cycle RMS against the true area (median); R^2 of open quotient and log closing rate;"
             " closing timing (median, cycles); OQ shift from the clean input (median, median |.|, 90th of |.|).", ""]
    res = {}
    for tk in TRUNKS:
        res[tk] = {}
        for h, pth in heads_.items():
            arm = h.split("_")[1]
            base_oq = None
            for c in conds:
                e = estimate(pth(tk), X_of("eval", tk, arm, c)[ids])
                C = D8._shape(np.nan_to_num(e))
                fin = np.isfinite(e[:, 0])
                r = np.where(fin, np.sqrt(np.mean((C - tru) ** 2, 1)), np.nan)
                oq = np.where(fin, R.oq128(C), np.nan)
                cr, ca = D9.closure(C)
                lc = np.log(np.maximum(cr, 1e-6))
                ca_t = D9.closure(tru)[1]
                m = fin
                row = {"rms": float(np.nanmedian(r)), "r2_oq": P._r2(oq_t[m], oq[m]), "r2_close": P._r2(lc_t[m], lc[m]),
                       "timing": float(np.median(np.abs((ca[m] - ca_t[m] + 0.5) % 1 - 0.5))), "_r": r, "_oq": oq, "_lc": lc}
                if c == "clean":
                    base_oq = oq
                else:
                    d = oq - base_oq
                    row.update({"shift": float(np.nanmedian(d)), "abs_shift": float(np.nanmedian(np.abs(d))),
                                "abs_shift90": float(np.nanpercentile(np.abs(d), 90))})
                res[tk][(h, c)] = row
        lines.append(f"{tk}:")
        for c in conds:
            lines.append(f"  {c}:")
            for h in heads_:
                x = res[tk][(h, c)]
                sh = (f"; shift {x['shift']:+.3f}, |{x['abs_shift']:.3f}|, 90th {x['abs_shift90']:.3f}" if "shift" in x else "")
                lines.append(f"    {h:9s}: RMS {x['rms']:.4f}; R^2 OQ {x['r2_oq']:.3f}, closing {x['r2_close']:.3f};"
                             f" timing {x['timing']:.3f}{sh}")
        lines.append("")

    def paired(tk, a, b, ca, cb, tag):
        """b against a: RMS gain (a - b, paired median), R^2 OQ gain (b - a), with bootstrap intervals."""
        x, y = res[tk][(a, ca)], res[tk][(b, cb)]
        m = np.isfinite(x["_r"]) & np.isfinite(y["_r"])
        d = (x["_r"] - y["_r"])[m]
        rng = np.random.default_rng([SEED, tag])
        bs, bo = [], []
        for _ in range(N_BOOT):
            j = rng.integers(0, len(d), len(d))
            bs.append(np.median(d[j]))
            bo.append(P._r2(oq_t[m][j], y["_oq"][m][j]) - P._r2(oq_t[m][j], x["_oq"][m][j]))
        q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
        return {"rms_gain": float(np.median(d)), "ci_rms": q(bs), "oq_gain": y["r2_oq"] - x["r2_oq"], "ci_oq": q(bo),
                "rms_worse": y["rms"] - x["rms"]}

    verdict = {}
    for t_i, tk in enumerate(TRUNKS):
        rob = paired(tk, "cur_ALL", "aug_ALL", "rand", "rand", 10 + t_i)
        gap = paired(tk, "aug_ALL", "aug_ALL2", "clean", "clean", 20 + t_i)
        clean = paired(tk, "cur_ALL", "aug_ALL", "clean", "clean", 30 + t_i)
        s_cur, s_aug = res[tk][("cur_ALL", "hp2_50")]["abs_shift"], res[tk][("aug_ALL", "hp2_50")]["abs_shift"]
        robust = rob["rms_gain"] > 0 and rob["ci_rms"][0] > 0 and s_aug <= 0.5 * s_cur
        thr = max(D_RMS, 2 * abs(gap["rms_gain"]))
        kept = clean["rms_worse"] <= thr and clean["oq_gain"] >= -D_OQ
        verdict[tk] = {"robust": robust, "kept": kept}
        lines += [f"{tk} rule:",
                  f"  robust: on randomly filtered clips aug_ALL against cur_ALL, RMS gain {rob['rms_gain']:+.4f} "
                  f"[{rob['ci_rms'][0]:+.4f}, {rob['ci_rms'][1]:+.4f}], R^2 OQ gain {rob['oq_gain']:+.3f} "
                  f"[{rob['ci_oq'][0]:+.3f}, {rob['ci_oq'][1]:+.3f}]; |OQ shift| at hp2_50 {s_aug:.3f} against {s_cur:.3f}"
                  f" (needs <= {0.5 * s_cur:.3f}): {'yes' if robust else 'no'}",
                  f"  kept on clean clips: RMS worse {clean['rms_worse']:+.4f} (threshold {thr:.4f}; seed gap "
                  f"{gap['rms_gain']:+.4f}), R^2 OQ {clean['oq_gain']:+.3f} (threshold -{D_OQ}): {'yes' if kept else 'no'}", ""]
    both = {k: all(v[k] for v in verdict.values()) for k in ("robust", "kept")}
    lines.append(f"Reading: robust on both trunks {'yes' if both['robust'] else 'no'}; kept on both {'yes' if both['kept'] else 'no'}.")
    txt = "\n".join(lines)
    (REP / "d237.txt").write_text(txt + "\n", encoding="utf-8")
    js = {tk: {f"{h}|{c}": {k: v for k, v in x.items() if not k.startswith("_")} for (h, c), x in res[tk].items()}
          for tk in TRUNKS}
    (REP / "d237.json").write_text(json.dumps({"rows": js, "verdict": verdict, "n_eval": int(len(ids))}, indent=1))
    print(txt)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "feats":
        feats(sys.argv[2])
    else:
        {"heads": heads, "report": report}[cmd]()
