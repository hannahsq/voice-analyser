# Docker image for rented GPUs

The image holds code only: this repo at a commit, the synth and bench at their pinned tags, PyTorch 2.13.0 (CUDA 12.6,
or the CPU build for local tests) and a static ffmpeg 7.0.2. Data never goes into the image. Training sets are rendered
inside the container, or mounted at `/work`.

**Data rule.** Only code and synthetic data may leave this machine. Evaluation sets stay local, and so do the
resynthesised Zeroth and VocalSet pools until Hannah decides how they are handled. The first rented run is therefore
the synthetic-only Conformer (`run_v2_conformer.sh`).

## Build

Run this in WSL or on any Linux host with Docker. The ffmpeg tarball isn't committed, because it is a GPL binary.
Download it from johnvansickle.com, and the Dockerfile checks its SHA-256 at build time.

    docker/build.sh ~/downloads/ffmpeg-static-*/ffmpeg-release-amd64-static.tar.xz HEAD cpu     # local test image
    docker/build.sh ~/downloads/ffmpeg-static-*/ffmpeg-release-amd64-static.tar.xz HEAD cu126   # rented-GPU image

## Run

    docker run --rm --shm-size=8g -v "$PWD/work:/work" voice-analyser:<sha>-cpu bash -c "cd /app && python -m pytest -q -m 'not slow'"
    docker run --rm --gpus all --shm-size=8g -v "$PWD/work:/work" voice-analyser:<sha> docker/run_v2_conformer.sh 1

`run_v2_conformer.sh SEED` renders train_v2 (100,000 clips, seed 2) and checks its `synth_config` against train_v2's.
It then trains 16k steps under WSD and branches a 4k decay from step 16,000. Checkpoints and logs go to
`/work/runs/conformer_v2_s<SEED>_rented*`. Compare them with the local `conformer_v2_s<SEED>_d16k` to 3 significant
figures (D-164 amendment 3).

## Platform notes (2026-12-10, WSL Ubuntu 24.04)

- **Synthesiser output.** Cascade and KL renders match Windows to the 16-bit sample. The tube's fine structure differs
  (30-50 dB SNR against the Windows render), but its labels match to 1e-12 and its long-term spectra to a median
  0.01-0.17 dB. The golden hashes are Windows hashes.
- **Tests.** The quick suite passes on Linux with ffmpeg 7.
- **Data loading.** Linux starts DataLoader workers by fork, not spawn.

Shared memory: the data loader's workers pass batches through `/dev/shm`, which Docker limits to 64 MB by default; training fails at the first batch ("unable to allocate shared memory"). Pass `--shm-size=8g` (or `--ipc=host`). Rental templates often raise it already; `run_v2_conformer.sh` stops early with a message if it's under 1 GB.
