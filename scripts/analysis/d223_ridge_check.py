"""D-223 result, an unregistered check: ridge from clip-mean h to OQ, closing slope and the labels' leading PC scores."""
import sys
import numpy as np
sys.path.insert(0, "scripts/analysis")
def cm(tk, which, n):
    z = dict(np.load(f"cache/d223/feat_{which}_{tk}.npz"))
    off = z["off"]
    return np.stack([z["h"][off[j]:off[j + 1]].astype(np.float32).mean(0) if off[j + 1] > off[j] else np.full(128, np.nan) for j in range(n)])
def main():
    import d223_area_pulse_probe as P
    mt, me = P._meta("train"), P._meta("eval")
    mu, V = P._pcs(mt)
    for tk in P.TRUNKS:
        Xt, Xe = cm(tk, "train", 6000), cm(tk, "eval", 1500)
        it = np.flatnonzero(mt["valid"] & np.isfinite(Xt[:, 0])); ie = np.flatnonzero(me["valid"] & np.isfinite(Xe[:, 0]))
        m, s = Xt[it].mean(0), Xt[it].std(0) + 1e-6
        A = np.c_[(Xt[it] - m) / s, np.ones(len(it))]; B = np.c_[(Xe[ie] - m) / s, np.ones(len(ie))]
        Yt = np.c_[mt["oq"][it], mt["close"][it], (mt["label"][it] - mu) @ V[:4].T, mt["f0"][it]]
        Ye = np.c_[me["oq"][ie], me["close"][ie], (me["label"][ie] - mu) @ V[:4].T, me["f0"][ie]]
        for lam in (1.0, 100.0):
            W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Yt)
            P_ = B @ W
            r2 = 1 - ((Ye - P_) ** 2).sum(0) / ((Ye - Ye.mean(0)) ** 2).sum(0)
            print(tk, lam, "R2 oq, close, pc1-4, f0:", r2.round(3))
        fam = me["family"][ie].astype(int)
        print("   oq by family (eval SD):", [me["oq"][ie][fam == k].std().round(3) for k in range(3)])
if __name__ == "__main__":
    main()
