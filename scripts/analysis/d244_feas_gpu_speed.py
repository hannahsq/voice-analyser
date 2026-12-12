"""D-244 feasibility (cited as seen): same random-net batch, CPU (2 / 16 threads) vs GPU timing, cold and with warm starts."""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))


def timeit(dev, Z, X, threads, reps=4):
    import torch
    from vocal_analysis.train import harmonic_balance as hb
    torch.set_num_threads(threads)
    torch.manual_seed(243)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 256),
                              torch.nn.ReLU(), torch.nn.Linear(256, 256)).double().to(dev)
    t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(dev) for k, v in Z.items()}
    x = torch.from_numpy(X).to(dev)
    u0 = None
    out = []
    for r in range(reps):
        if dev != "cpu":
            torch.cuda.synchronize()
        t0 = time.time()
        c = torch.nn.functional.softplus(net(x))
        cn = c / c.amax(1, keepdim=True)
        u, ok = hb.solve(hb.pulse_to_area(cn, t["peak"], 256), t["Zk"], t["f0"], t["depth"], t["length"], t["p"], 16000.0, u0=u0)
        m = hb.misfit(hb.radiated_db(u, t["Hk"], t["f0"], 16000.0), t["tgt"], t["mask"])
        (m * ok.to(m.dtype)).sum().backward()
        if dev != "cpu":
            torch.cuda.synchronize()
        out.append(time.time() - t0)
        u0 = u.detach()
    return out


if __name__ == "__main__":
    import d243_a3_pulse_head as H
    z = np.load(ROOT / "cache/d243/truth_train.npz")
    X = np.nan_to_num(H._inputs("bi1", "stationary", "train"))
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    keys = ["area", "peak", "Zk", "Hk", "f0", "depth", "length", "p", "tgt", "mask"]
    ok = np.all(np.isfinite(z["area"]), 1) & np.isfinite(z["peak"])
    idx = np.where(ok)[0][64:128]
    Z = {k: np.nan_to_num(z[k][idx]) for k in keys}
    timeit("cuda", Z, X[idx], 2, 1)
    for dev, th in (("cpu", 2), ("cpu", 16), ("cuda", 2)):
        ts = timeit(dev, Z, X[idx], th)
        print(f"{dev} {th}: cold {ts[0]:.2f} s, warm {np.mean(ts[1:]):.2f} s per batch", flush=True)
