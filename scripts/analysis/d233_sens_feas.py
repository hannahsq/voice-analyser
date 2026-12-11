"""D-233 feasibility (ii), not a record: PD's sensitivity to the f0 used to measure the harmonics. 300 training clips;
PD at the true f0 (checked against D-231's cached harmonics), at each trunk's estimate, and at fixed relative errors;
the per-clip RMS change against the between-clip spread of PD."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))


def pd_at(y, f0, K, D26, D31):
    k = int(min(K, np.floor(5000.0 / f0)))
    tc = np.zeros(K, complex)
    mask = np.zeros(K)
    tc[:k] = D26.audio_harm(y, f0, k)
    mask[:k] = 1
    return D31.phase_distortion(tc[None], mask[None])[0], mask


def main():
    import d223_area_pulse_probe as P
    import d225_hb_pulse_head as R
    import d226_phase_pulse_head as D26
    import d231_phase_feature_probe as D31
    meta = P._meta("train")
    D = np.load(R.CACHE / "prep_train.npz")
    F0 = np.load(ROOT / "cache/d233/f0_train.npz")
    tc_c = np.nan_to_num(np.load(ROOT / "cache/d226/tgtc_train.npy"))
    rng = np.random.default_rng(233)
    ok = np.flatnonzero(meta["valid"] & np.isfinite(F0["f0_bi1"]) & np.isfinite(F0["f0_bi2"]))
    idx = rng.choice(ok, 300, replace=False)
    K = R.KH
    base, chk = [], []
    rows = {}
    for i in idx:
        y = np.load(P.CACHE / "train" / f"{i:05d}.npz")["audio"].astype(np.float64)
        f0 = float(D["f0"][i])
        pd0, m0 = pd_at(y, f0, K, D26, D31)
        base.append(pd0)
        ref = D31.phase_distortion(tc_c[i][None], np.nan_to_num(D["mask"][i])[None])[0]
        chk.append(np.max(np.abs(ref - pd0)))
        for tag, fe in [("bi1", F0["f0_bi1"][i]), ("bi2", F0["f0_bi2"][i])] + \
                       [(f"{e:+.1%}", f0 * (1 + e)) for e in (0.001, 0.003, 0.01, -0.01)]:
            pde, _ = pd_at(y, float(fe), K, D26, D31)
            n = min(len(pde), len(pd0))
            rows.setdefault(tag, []).append(np.sqrt(np.mean((pde - pd0) ** 2)))
    base = np.array(base)
    perm = rng.permutation(len(base))
    spread = np.median(np.sqrt(np.mean((base - base[perm]) ** 2, 1)))
    print(f"check: PD at the true f0 against D-231's cached harmonics, max |difference| {max(chk):.2e}")
    print(f"between-clip spread of PD (median RMS distance of random pairs): {spread:.3f}")
    for tag, v in rows.items():
        v = np.array(v)
        print(f"  {tag:7s}: PD change median {np.median(v):.3f} (90 % {np.quantile(v, 0.9):.3f}); "
              f"median / spread {np.median(v) / spread:.2f}")


if __name__ == "__main__":
    main()
