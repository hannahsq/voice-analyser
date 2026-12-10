"""Compare a rendered set's synth_config with train_v2's (docker/train_v2_synth_config.json): run_v2_conformer.sh."""
import json
import sys


def main():
    got = json.load(open(sys.argv[1]))["synth_config"]
    want = json.load(open(sys.argv[2]))
    diff = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
    print("synth_config matches train_v2's" if not diff else f"synth_config differs from train_v2's: {diff}")


if __name__ == "__main__":
    main()
