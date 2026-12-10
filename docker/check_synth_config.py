"""Compare a rendered set's synth_config with train_v2's (docker/train_v2_synth_config.json): run_v2_conformer.sh.
Fields train_v2 recorded must match; fields added since (absent from its index, read as their pre-change values) are
listed with their values, to be checked against the synthesiser's frozen-contract defaults."""
import json
import sys


def main():
    got = json.load(open(sys.argv[1]))["synth_config"]
    want = json.load(open(sys.argv[2]))
    diff = sorted(k for k in want if got.get(k) != want[k])
    new = {k: got[k] for k in sorted(set(got) - set(want))}
    print("recorded fields: " + ("all match train_v2's" if not diff else f"DIFFER: {[(k, want[k], got.get(k)) for k in diff]}"))
    print(f"fields added since train_v2 ({len(new)}): {json.dumps(new)}")
    if diff:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
