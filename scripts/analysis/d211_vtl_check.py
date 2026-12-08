# D-211 amendment 1's check. Moved from the scratchpad 2026-12-08. Run: python scripts/analysis/d211_vtl_check.py [N_CLIPS]
"""Check sampler.clip_tract (vtl_labels.py's source) against rendered D-211 clips: length, from-f0, tube; and frame
counts against the stored flat set."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    from d211_make_sets import SEED, configs, generate_d211
    from voice_analyser_synth.synth import sampler

    _, b, bi = configs()
    fo = np.load("data/synth/train_v3b/flat/frame_offsets.npy")
    n_bad = 0
    for name, cfg in (("b", b), ("bi", bi)):
        stats = dict(n=0, tube=0, src_guard=0, conv=0)
        for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 40):
            length, from_f0, tube = sampler.clip_tract(i, cfg, SEED)
            c = generate_d211(i, cfg, SEED)
            lab = np.asarray(c.labels["length_cm"])
            ok = np.allclose(lab, length) and (c.meta["tract"] == "tube") == tube
            if name == "b":
                ok &= len(lab) == fo[i + 1] - fo[i]
            d = c.meta.get("d211") or {}
            stats["n"] += 1
            stats["tube"] += tube
            stats["src_guard"] += d.get("source_length_cm") is not None
            stats["conv"] += bool((c.meta.get("tube") or {}).get("interactive"))
            if not ok:
                n_bad += 1
                print(name, i, "MISMATCH", length, from_f0, tube, lab[:3], c.meta["tract"])
        print(name, stats, flush=True)
    print("mismatches:", n_bad)


if __name__ == "__main__":
    main()
