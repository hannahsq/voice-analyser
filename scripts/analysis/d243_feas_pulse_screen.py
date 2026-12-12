"""D-243 check (i), A3 groundwork: which pulse output representations can re-render within D-223's bar?
Each clip's true area cycle at 512 points (phase-binned over the inversion window), represented as
  - points: the cycle at 512 / 256 / 128 / 64 points;
  - param: a 5-parameter pulse (opening start, closure time, rise and fall exponents, closed-phase gap), fitted
    to the cycle (area and its derivative), evaluated at 512 points;
  - hybrid: param + k principal components of the training residuals (k = 4, 8, 16);
  - pc: k principal components of the training cycles themselves (k = 8, 16), for comparison with D-240's check;
then re-rendered through the true tract at the true pressure and peak (as D-230 to D-235 score), misfit as D-223.
Train: 1,500 valid training clips (the PCA bases); eval: every third valid evaluation clip."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))
import d223_area_pulse_probe as P  # noqa: E402

OUT = Path(os.environ.get("A3_SCREEN", ROOT / "cache/d243/screen"))
N = 512
U = (np.arange(N) + 0.5) / N
KS_H = (4, 8, 16)
KS_PC = (8, 16)
NTRAIN = int(os.environ.get("A3_NTRAIN", 1500))
STEP = int(os.environ.get("A3_STEP", 3))


def cycle_fine(a, f0):
    """Period-synchronous average of the area over MEAS at N phase bins (a covers WIN), peak-rolled to the centre."""
    n0, n1 = int(P.MEAS[0] * P.FS), int(P.MEAS[1] * P.FS)
    x = a[n0 - int(P.WIN[0] * P.FS): n1 - int(P.WIN[0] * P.FS)]
    ph = (f0 * (np.arange(n0, n1) / P.FS)) % 1.0
    k = np.minimum((ph * N).astype(int), N - 1)
    cnt = np.bincount(k, None, N)
    c = np.bincount(k, x, N) / np.maximum(cnt, 1)
    if np.any(cnt == 0):  # fill empty bins circularly
        good = np.flatnonzero(cnt > 0)
        c = np.interp(np.arange(N), np.r_[good - N, good, good + N], np.r_[c[good], c[good], c[good]])
    c = np.maximum(c, 0)
    c = c / c.max()
    return np.roll(c, N // 2 - int(np.argmax(c)))


def param_pulse(p):
    """Peak at u = 0.5. p = (t_o, t_c, a, b, gap): rise from t_o, fall to t_c, closed (gap) elsewhere."""
    t_o, t_c, a, b, gap = p
    out = np.zeros(N)
    m = (U >= t_o) & (U <= 0.5)
    x = (U[m] - t_o) / max(0.5 - t_o, 1e-6)
    out[m] = ((1 - np.cos(np.pi * x)) / 2) ** a
    m = (U > 0.5) & (U <= t_c)
    y = (U[m] - 0.5) / max(t_c - 0.5, 1e-6)
    out[m] = np.cos(np.pi * y / 2) ** b
    return gap + (1 - gap) * out


def fit_param(c):
    from scipy.optimize import least_squares
    dc = np.diff(np.r_[c, c[0]])

    def res(p):
        q = param_pulse(p)
        return np.r_[q - c, 8.0 * (np.diff(np.r_[q, q[0]]) - dc)]
    lo, hi = [0.0, 0.5, 0.2, 0.2, 0.0], [0.4999, 1.0, 8.0, 8.0, 0.95]
    gap0 = float(np.clip(c.min(), 0, 0.9))
    best = None
    for t_o, t_c, a, b in ((0.1, 0.8, 1, 1), (0.25, 0.7, 1.5, 0.7), (0.05, 0.9, 0.8, 2.0), (0.3, 0.6, 2, 0.5)):
        r = least_squares(res, [t_o, t_c, a, b, gap0], bounds=(lo, hi), max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
    return best.x


def _clip(which, i):
    d9 = P._d9(P.SETS[which][0])
    d = d9._draw(i)
    area, y, resp, g, _ = d9.make_clip(d)
    sl = slice(int(P.WIN[0] * P.FS), int(P.WIN[1] * P.FS))
    return d, np.asarray(area, float), np.asarray(y, float), resp, g, cycle_fine(np.asarray(area, float)[sl], d["f0"])


def _train_one(i):
    f = OUT / "train" / f"{i:05d}.npz"
    if not f.exists():
        _, _, _, _, _, c = _clip("train", i)
        p = fit_param(c)
        np.savez(f, c=c, p=p)


def _resample(c, m):
    return np.interp(np.linspace(0, N, m, endpoint=False), np.arange(N + 1), np.r_[c, c[0]])


def _eval_one(args):
    i, B = args
    f = OUT / "eval" / f"{i:05d}.json"
    if f.exists():
        return
    d, area, y, resp, g, c = _clip("eval", i)
    n = len(y)
    peak = float(area[int(P.WIN[0] * P.FS):int(P.WIN[1] * P.FS)].max())
    p = fit_param(c)
    q = param_pulse(p)
    reps = {f"points{m}": _resample(c, m) for m in (512, 256, 128, 64)}
    reps["param"] = q
    for k in KS_H:
        V = B["res_V"][:k]
        reps[f"hybrid{k}"] = q + ((c - q) - B["res_mu"]) @ V.T @ V + B["res_mu"]
    for k in KS_PC:
        V = B["V"][:k]
        reps[f"pc{k}"] = (c - B["mu"]) @ V.T @ V + B["mu"]
    res = {"f0": d["f0"], "family": d["family"], "p": p.tolist(),
           "param_rms": float(np.sqrt(np.mean((q - c) ** 2)))}
    for k, r in reps.items():
        r = np.maximum(r, 0)
        res[k] = P.misfit(y, P.rerender(P.area_from(r, d["f0"], n, peak), resp, g, n), d["f0"])["all"]
    f.write_text(json.dumps(res))


def main():
    (OUT / "train").mkdir(parents=True, exist_ok=True)
    (OUT / "eval").mkdir(parents=True, exist_ok=True)
    tr = [int(i) for i in np.flatnonzero(P._meta("train")["valid"])][:NTRAIN]
    with ProcessPoolExecutor(16) as ex:
        list(ex.map(_train_one, tr, chunksize=8))
    Z = [np.load(OUT / "train" / f"{i:05d}.npz") for i in tr]
    C = np.stack([z["c"] for z in Z])
    R = C - np.stack([param_pulse(z["p"]) for z in Z])
    B = {}
    B["mu"] = C.mean(0)
    B["V"] = np.linalg.svd(C - B["mu"], full_matrices=False)[2][:max(KS_PC)]
    B["res_mu"] = R.mean(0)
    B["res_V"] = np.linalg.svd(R - B["res_mu"], full_matrices=False)[2][:max(KS_H)]
    print(f"train: {len(tr)} cycles; param fit RMS median {np.median(np.sqrt(np.mean(R ** 2, 1))):.4f}", flush=True)
    ev = [int(i) for i in np.flatnonzero(P._meta("eval")["valid"])][::STEP]
    with ProcessPoolExecutor(16) as ex:
        list(ex.map(_eval_one, [(i, B) for i in ev], chunksize=4))
    S = [json.loads((OUT / "eval" / f"{i:05d}.json").read_text()) for i in ev]
    f0 = np.array([s["f0"] for s in S])
    fam = np.array([s["family"] for s in S])
    th = np.quantile(f0, [1 / 3, 2 / 3])
    thirds = (f0 < th[0], (f0 >= th[0]) & (f0 < th[1]), f0 >= th[1])
    print(f"eval: {len(S)} clips; bar 2.74 dB; param fit RMS median {np.median([s['param_rms'] for s in S]):.4f}")
    keys = [k for k in S[0] if k not in ("f0", "family", "p", "param_rms")]
    for k in keys:
        m = np.array([s[k] for s in S])
        print(f"{k:9s}: median {np.median(m):.2f} dB (IQR {np.percentile(m, 25):.2f}-{np.percentile(m, 75):.2f}); "
              f"share under bar {np.mean(m <= 2.74):.2f}; f0 thirds " + " / ".join(f"{np.median(m[t]):.2f}" for t in thirds)
              + "; families " + ", ".join(f"{f} {np.median(m[fam == f]):.2f}" for f in sorted(set(fam))), flush=True)


if __name__ == "__main__":
    main()
