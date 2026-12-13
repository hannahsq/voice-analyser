# AGENTS.md — voice-analyser

A voice analyser: f0, voicing, formants F1–F4 with bandwidths, and related measures, from a teacher model trained on synthetic and resynthesised speech and singing. Python package `vocal_analysis`, CLI `va`. Personal research project; the long-term aim is measuring voice-surgery outcomes on consented data.

## Layout

- `vocal_analysis/`: `resynth/` (`corpus.py`: tracking and resynthesising real corpora), `train/` (teacher training, data loading), `models/` (teacher, inference), `eval/` (`leakage.py`; the rest is in the bench), `features/` (VQT), `bench_adapter.py` (the bench's model adapter), `cli.py`.
- **The synthesisers live in `voice-analyser-synth`** (D-164; `C:\github\voice-analyser-synth`, package `voice_analyser_synth`): `synth/` (synthesiser, channel model, codecs), `resynth/`'s render path (render, tracks, inverse) and `backend/`. The old paths (`vocal_analysis.synth`, `vocal_analysis.backend`, `vocal_analysis.resynth.render` etc.) are aliases of the same modules (`vocal_analysis/__init__.py`), so older scripts run unchanged. Synthesis changes are made and tested in that repo.
- **The evaluation lives in `voice-analyser-bench`** (D-164; `C:\github\voice-analyser-bench`, package `voice_analyser_bench`): gold-set loaders, tiers, metrics, closed-phase references, probes and their thresholds, baselines, manifests, config and device setup, model scoring (`eval/model_eval.py`, formerly `teacher_eval.py`) and the milestone acceptance scorer (`accept.py`). It calls models through an adapter; importing `vocal_analysis` sets `VOICE_ANALYSER_BENCH_ADAPTER` to `vocal_analysis.bench_adapter`. Old paths (`vocal_analysis.eval.probes`, `vocal_analysis.baselines`, ...) are aliases. Reproducibility: GPU inference isn't bit-exact from run to run, so reproductions are judged to 3 significant figures (D-164 amendment 3). Both packages are public (github.com/hannahsq), MIT. `pip install -e .` pulls them from their tags. To use the local clones instead, install them one at a time, bench first: `pip install -e ../voice-analyser-bench`, then `pip install -e ../voice-analyser-synth`. In a single command pip refuses (ResolutionImpossible), because the bench pins the synth to its git tag. A venv with voice-analyser but without the synth fails on `vocal_analysis.synth` with ModuleNotFoundError.
- `docs/synthesisers.md`: the three synthesisers (cascade, interactive tube, KL) and how each treats the glottis.
- `docs/decisions.md`: the decision log (D-xxx). **Read the relevant entries before changing anything they cover.** `docs/roadmap.md` lists what's next; `docs/considering.md` holds unscheduled ideas; `docs/models.md` is the model register; `docs/architectures.md` describes each network layer by layer. `docs/f1_bias_register.md` indexes everything tried for the women's F1 overread; add a row when an entry tests a cause or fix. `docs/recon_loss_register.md` does the same for M4's reconstruction loss (its instrument, training arms and side effects).
- `docs/papers/`: `literature.md` (notes on prior work) and `outline.md` (paper outlines). `docs/synth_sets/` holds the training sets' indexes.
- `docker/`: the training image for rented GPUs (`docker/README.md`).
- `scripts/power_mode.py`: reads or sets the Windows power mode; ask before using it unless permission is already given.
- `scripts/analysis/`: one-off analyses and decision scripts; `scripts/analysis/chains/` holds the GPU job chains.
- `scripts/parakeet/`: the Parakeet probe, student distillation (D-033, D-034) and VTL probe scripts (D-035; the MRI midline scripts moved to the private repo `vtl-mri` on 2026-10-28); merged from the `parakeet-probe` worktree. They read `cache/` (feature and label caches) and `external_models/` (Parakeet weights), both uncommitted; `pip install -e .[parakeet]`.
- `reports/`: committed results (`reports/suite/` for whole-suite reports, `reports/analysis/` per study). `runs/`, `data/` and caches are not committed.
- `external/`: submodules. `voice-dataset-labeler` (TVLP tracker, pinned); `random-cafe` (background-scene augmentation, optional: `update = none`).

## Running

- Tests: `.venv/Scripts/python.exe -m pytest -q` (Windows venv; GPU via ROCm, `VA_DEVICE=cuda`). The default run is the full suite; `-m "not slow"` skips tests marked `@pytest.mark.slow` (over ~10 s each) for a quick loop.
- **Golden synthesiser tests** (in `voice-analyser-synth`: `tests/test_synth_golden.py`): hashes of 13+ clips across every engine and noise branch. Cascade and tube are a frozen contract (train_v1, train_v2 and suite_v1 were rendered from them): a synthesis change must leave their default cases identical. KL has never been used for training, so its cases record current behaviour and may be regenerated. Regenerate only on purpose, with a reason: `python tests/test_synth_golden.py write --reason "D-xxx: what changed"`, run in that repo.
- Training and evaluation: `va train teacher ...`, `va eval teacher ...`, `va baselines ...` (`--tiers`, dev by default).

## Rules that are not optional

- **Pre-register, then run.** Every experiment's arms, data, measures and decision rule go into `docs/decisions.md` before anything runs. Change one thing at a time. Amendments are recorded, with whether results had been seen.
- **Evaluation tiers.** Decide on dev speakers; use semi-private only to confirm, logging each use; lockbox only at milestone acceptance.
- **Evaluation sets are never trained on** and never fit synthesis priors: Hillenbrand, PTDB-TUG, ARCTIC, Birkholz 2019, OPENGLOT, MOCHA-TIMIT, Saarbrücken (also MIR-1K and MDB-stem-synth for f0).
- **Data handling.**
  - Never try to identify speakers.
  - Zeroth-Korean: numeric ids and recorded sex only, never names.
  - No unlicensed TIMIT.
  - Avoid Hugging Face downloads; fetch originals (OpenSLR, Zenodo, GitHub releases).
  - One scraped dataset must never be used here in any form.
  - Saarbrücken: birth and recording dates, free-text diagnosis notes and file-header timestamps never enter the repo.
- **Licences.** Code MIT. Weights take the most restrictive licence of their training data: CC BY 4.0 for the current pools, so no NC/SA data in training. Record every corpus in `ATTRIBUTION.md` before use.
- **Downloads are untrusted.** Each goes into its own new directory under `C:\github\datasets\`. Check archive sizes and paths before unpacking.

## Working conventions

- **GPU jobs run as chains** (`scripts/analysis/chains/`), copied before running so edits don't affect a running queue. They log to `runs/orchestrator.log` ("FAILED: ..." on failure). Every step skips if its output exists.
- **Stop whole process trees.** Orphaned loader workers can hold tens of GB.
- **Before moving or deleting a directory (worktrees especially), run `python scripts/links_into.py <dir>`.** We use junctions to share data between parallel worktrees: a junction pointing *into* the directory means another tree's files live there (main's `reports/analysis` once pointed into a worktree, and removing the worktree deleted them); one *inside* it can be followed by a recursive delete. Remove a junction with `rmdir`, which leaves its target.
- **Every script gets a main guard (`if __name__ == "__main__":`), throwaway ones included.** DataLoader workers and other multiprocessing re-import the script on Windows (spawn), so top-level code runs again in every worker: it has crashed loaders and hung a GPU check.
- **The iGPU drives the display.** Keep single GPU operations short: chunk big matmuls.
- **Prefer seed means over single seeds** (seed-to-seed variation on real voices is large), and paired comparisons with bootstrap intervals.
- **Check a hypothesis can hold before pre-registering it**: estimate the measure's noise floor (e.g. a shuffle null; a small effect seen once may be sampling noise), and trace the code path to confirm the proposed cause can reach what is measured.
- **Committed reports are immutable.** A correction or a new layout goes into a new file, with a dated note in the decision log or plan pointing to it; the original stays as the record of what was reported then (the git history is to be archived with a DOI).
- **Commit messages** say what changed and why, referencing D-xxx.
- **Decision titles** are short: the conceptual question, ideally without numbers (`## D-xxx: Which representation of the audio's phase makes the pulse readable without knowing the tract?`). The provenance (date, what prompted it, what was seen beforehand), the motivating numbers and the design go in the body. Quote Hannah's wording only when it matters, e.g. when she decides how to proceed after an unclear result; a sign-off needs no quote.
- **Search the literature before designing something new** (a loss, a feature, a measure, a reference method). Record what you find in `docs/papers/literature.md`, marked as read in **full text**, **abstract** only or **code**, including searches that found nothing. Don't rest a decision on a claim from an abstract without saying so. Cite by authors, journal and DOI, never by where a copy came from.
- **Python gotchas** are plentiful. Never run `python -`: it hangs in the agent shell and leaves stray processes. Write a script file and run it with `< /dev/null`.
- **Shell gotchas**: be careful with heredocs, as quoting can be temperamental.
- **Line endings are mixed**: most docs are CRLF, but `architectures.md` and `recon_loss_register.md` are LF. Check before a scripted edit.

## Sandboxed agents

Some agents run in a sandbox where every write or run outside the workspace needs an elevation request. For them:

- **`scratchpad/`** (in `.git/info/exclude`, so local only): working notes, handovers and throwaway checks. Nothing there is a record; a conclusion moves into `docs/decisions.md` (and any script a decision cites into `scripts/analysis/`).
- **Tests**: `-p no:cacheprovider --basetemp=scratchpad/pytest`, since the sandbox can't use the system temp folder (`tmp_path`) and strands undeletable `pytest-cache-files-*` folders. Don't use `--basetemp` from two sessions at once: pytest clears it at the start of each run.
- **No process pools**: `ProcessPoolExecutor` and other multiprocessing fail there (`WinError 5` creating the workers' pipes); run such scripts serially (e.g. `d064_level.py --serial`) or ask Hannah to run them.
- No `os.mkdir(..., 0o700)` or `tempfile.mkdtemp()` in tool-run Python.
- **Stay off the GPU while a chain is running** (`runs/orchestrator.log`), and never run GPU work after a permissions elevation: on 2026-11-01 that left every GPU process segfaulting until a reboot, and it stopped D-065.
