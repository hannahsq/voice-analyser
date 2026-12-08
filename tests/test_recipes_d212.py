"""D-212: named training recipes. `--recipe 5b` must give the configs the chains' own commands gave: checked against
the config.json of real runs when their run directories are present (VA_RUNS, default runs/), else skipped."""
import json
import os
from dataclasses import asdict
from pathlib import Path

import pytest

from vocal_analysis.cli import RECIPES, build_parser, expand_recipe, teacher_configs

RUNS = Path(os.environ.get("VA_RUNS", "runs"))
IGNORE = {"out"}  # each run's own


def _configs(argv):
    return teacher_configs(build_parser().parse_args(expand_recipe(argv)))


def _compare(saved: dict, built: dict) -> list[str]:
    diff = []
    for k, v in saved.items():
        if k in IGNORE:
            continue
        if k not in built:
            diff.append(f"{k}: saved only")
            continue
        b = built[k]
        if json.loads(json.dumps(b)) != v:
            diff.append(f"{k}: saved {v!r}, built {b!r}")
    return diff


@pytest.mark.parametrize("run,extra", [
    ("d040_5b_s1", ["--train-set", "seed=1"]),
    ("d211_b_s1", ["--train-set", "seed=1", "--train-set", "synth_extra=data/synth/train_v3b",
                   "--train-set", "synth_extra_replace=true", "--train-set", "extra_acoustic_labels=true"]),
])
def test_recipe_reproduces_run(run, extra):
    cfg = RUNS / run / "config.json"
    if not cfg.exists():
        pytest.skip(f"{cfg} not here (set VA_RUNS)")
    saved = json.loads(cfg.read_text())
    tc, mc = _configs(["train", "teacher", "--recipe", "5b", "--out", f"runs/{run}", *extra])
    if tc.vtl:  # train() adds the VTL heads to the model config before saving it (teacher.py, D-036 / D-051)
        mc.vtl_head, mc.vtl_inst_head = True, mc.vtl_inst_head or tc.vtl_inst
    # fields added since the run was saved are absent from its config.json: only the saved ones are compared
    assert _compare(saved["train"], asdict(tc)) == []
    assert _compare(saved["model"], asdict(mc)) == []


def test_command_overrides_recipe():
    tc, mc = _configs(["train", "teacher", "--recipe", "5b", "--steps", "100", "--train-set", "lr=0.001",
                       "--train-set", "seed=7"])
    assert (tc.steps, tc.lr, tc.seed, tc.optimizer, tc.vtl) == (100, 0.001, 7, "muon_adan", "new")
    assert mc.temporal == "conformer"


def test_recipes_parse():
    for p in RECIPES.glob("*.json"):
        rec = json.loads(p.read_text())
        assert {"description", "args"} <= set(rec)
        _configs(["train", "teacher", "--recipe", p.stem])
    with pytest.raises(SystemExit):
        expand_recipe(["train", "teacher", "--recipe", "no_such_recipe"])
