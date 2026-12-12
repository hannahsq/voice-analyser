"""D-235 feasibility, not a record: RPS, ST and CC from short frames against D-231's long-window versions. On 300
training clips (D-234's sample): each set standardised by its long-window, true-f0 spread over the clips; the
distance of the short framing from the long window at the true f0 (information kept), and how far each framing moves
at each trunk's estimate (tolerance), against the between-clip spread."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))


def main():
    import d223_area_pulse_probe as P
    import d225_hb_pulse_head as R
    import d226_phase_pulse_head as D26
    import d231_phase_feature_probe as D31
    import d235_all_short_frames as S
    meta = P._meta("train")
    D = np.load(R.CACHE / "prep_train.npz")
    F0 = np.load(ROOT / "cache/d233/f0_train.npz")
    lag = float(np.load(D31.CACHE / "feat_train.npz")["lag"])
    rng = np.random.default_rng(234)
    ok = np.flatnonzero(meta["valid"] & np.isfinite(F0["f0_bi1"]) & np.isfinite(F0["f0_bi2"]))
    idx = rng.choice(ok, 300, replace=False)
    K = R.KH
    tags = ("true", "bi1", "bi2")
    sets = ("RPS", "ST", "CC")
    V = {(fr, t, s): [] for fr in ("long", "short") for t in tags for s in sets}
    nfail = 0
    for i in idx:
        y = np.load(P.CACHE / "train" / f"{i:05d}.npz")["audio"].astype(np.float64)
        f0t = float(D["f0"][i])
        for t, f0 in zip(tags, (f0t, float(F0["f0_bi1"][i]), float(F0["f0_bi2"][i]))):
            k = int(min(K, np.floor(P.FMAX / f0)))
            tc = np.zeros(K, complex)
            m = np.zeros(K)
            tc[:k] = D26.audio_harm(y, f0, k)
            m[:k] = 1
            st, g = D31.short_time(y, f0)
            cc = D31.cepstral(y, f0, (g - lag) % 1.0) if np.isfinite(g) else None
            rs, ss, cs = S.clip_short(y, f0, K, lag)
            nfail += (ss is None) + (cs is None) + (st is None) + (cc is None)
            for fr, vals in (("long", (D31.rel_phase(tc[None], m[None])[0][0], st, cc)), ("short", (rs, ss, cs))):
                for s, v in zip(sets, vals):
                    V[(fr, t, s)].append(v if v is not None else None)
    print(f"failed feature computations: {nfail}")
    perm = rng.permutation(300)
    for s in sets:
        good = [j for j in range(300) if all(V[(fr, t, s)][j] is not None for fr in ("long", "short") for t in tags)]
        A = {(fr, t): np.array([V[(fr, t, s)][j] for j in good]) for fr in ("long", "short") for t in tags}
        ref = A[("long", "true")]
        sd = ref.std(0)
        sd[sd < 1e-9] = np.inf
        z = {key: (a - ref.mean(0)) / sd for key, a in A.items()}
        rms = lambda a, b: np.median(np.sqrt(np.mean((a - b) ** 2, 1)))
        pr = perm[perm < len(good)] if len(good) < 300 else perm
        spread = rms(z[("long", "true")], z[("long", "true")][np.random.default_rng(1).permutation(len(good))])
        print(f"{s} ({len(good)} clips; standardised; between-clip spread {spread:.2f}): short vs long at true f0 "
              f"{rms(z[('short', 'true')], z[('long', 'true')]):.2f}")
        for fr in ("long", "short"):
            print(f"  {fr}: moved at bi1 {rms(z[(fr, 'bi1')], z[(fr, 'true')]):.2f}, bi2 "
                  f"{rms(z[(fr, 'bi2')], z[(fr, 'true')]):.2f}; distance from long at true f0: bi1 "
                  f"{rms(z[(fr, 'bi1')], z[('long', 'true')]):.2f}, bi2 {rms(z[(fr, 'bi2')], z[('long', 'true')]):.2f}")


if __name__ == "__main__":
    main()
