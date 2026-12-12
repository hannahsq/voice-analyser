"""D-244 feasibility (cited as seen): (a) CPU vs GPU agreement on one training batch through D-243's head
(misfit per clip, loss, gradients); (b) GPU throughput of one head's epoch-sized loop, alone."""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))


def batch(dev, Z, X, seed=243):
    import torch
    from vocal_analysis.train import harmonic_balance as hb
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 256),
                              torch.nn.ReLU(), torch.nn.Linear(256, 256)).double()
    net = net.to(dev)
    t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(dev) for k, v in Z.items()}
    x = torch.from_numpy(X).to(dev)
    c = torch.nn.functional.softplus(net(x))
    cn = c / c.amax(1, keepdim=True)
    a = hb.pulse_to_area(cn, t["peak"], 256)
    u, ok = hb.solve(a, t["Zk"], t["f0"], t["depth"], t["length"], t["p"], 16000.0)
    m = hb.misfit(hb.radiated_db(u, t["Hk"], t["f0"], 16000.0), t["tgt"], t["mask"])
    lab = ((cn - t["area"]) ** 2).mean()
    loss = lab / 0.0339 + (m * ok.to(m.dtype)).sum() / ok.sum() / 7.5
    loss.backward()
    g = torch.cat([p.grad.flatten() for p in net.parameters()]).cpu().numpy()
    return m.detach().cpu().numpy(), ok.cpu().numpy(), float(loss), g


if __name__ == "__main__":
    import torch
    import d243_a3_pulse_head as H
    z = np.load(ROOT / "cache/d243/truth_train.npz")
    X = np.nan_to_num(H._inputs("bi1", "stationary", "train"))
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    keys = ["area", "peak", "Zk", "Hk", "f0", "depth", "length", "p", "tgt", "mask"]
    ok = np.all(np.isfinite(z["area"]), 1) & np.isfinite(z["peak"])
    for start in (0, 64, 128):
        idx = np.where(ok)[0][start:start + 64]
        Z = {k: np.nan_to_num(z[k][idx]) for k in keys}
        mc, okc, lc, gc = batch("cpu", Z, X[idx])
        mg, okg, lg, gg = batch("cuda", Z, X[idx])
        both = okc & okg
        print(f"batch {start // 64}: converged cpu {okc.sum()} gpu {okg.sum()}; misfit max |diff| {np.max(np.abs(mc[both] - mg[both])):.2e} dB; "
              f"loss {lc:.10f} vs {lg:.10f}; grad rel diff {np.linalg.norm(gc - gg) / np.linalg.norm(gc):.2e}", flush=True)
    # (b) throughput: an epoch-sized loop (79 batches) of forward+solve+backward with warm starts
    idx = np.where(ok)[0][:64]
    Z = {k: np.nan_to_num(z[k][idx]) for k in keys}
    batch("cuda", Z, X[idx])
    t0 = time.time()
    for _ in range(20):
        batch("cuda", Z, X[idx])
    torch.cuda.synchronize()
    print(f"gpu: {(time.time() - t0) / 20:.3f} s per batch (cold solves, new net each time)", flush=True)
