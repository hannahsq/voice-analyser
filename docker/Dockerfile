# voice-analyser on Linux for rented GPUs: code only, never data (data-handling rules; see docker/README.md).
# Build with docker/build.sh, which supplies the committed tree (git archive) and the verified ffmpeg tarball.
FROM python:3.12-slim-bookworm

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126
ARG TORCH_VERSION=2.13.0
# johnvansickle.com's static ffmpeg 7.0.2 (GPLv3; AMR-NB, AMR-WB, Opus, MP3 and AAC encoders, and -dec, which the
# channel augmentation's codecs need; Debian's packaged ffmpeg is too old for -dec)
ARG FFMPEG_SHA256=abda8d77ce8309141f83ab8edf0596834087c52467f6badf376a6a2a4c87cf67

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates xz-utils \
    && rm -rf /var/lib/apt/lists/*

COPY ffmpeg-static.tar.xz /tmp/ffmpeg.tar.xz
RUN echo "${FFMPEG_SHA256}  /tmp/ffmpeg.tar.xz" | sha256sum -c - \
    && mkdir -p /opt/ffmpeg \
    && tar -xJf /tmp/ffmpeg.tar.xz -C /opt/ffmpeg --strip-components=1 --wildcards '*/ffmpeg' '*/GPLv3.txt' \
    && rm /tmp/ffmpeg.tar.xz
ENV VA_FFMPEG=/opt/ffmpeg/ffmpeg

RUN pip install --no-cache-dir "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX}"

WORKDIR /app
COPY src/ /app/
# the synth and bench come from their git tags, pinned in pyproject.toml
RUN pip install --no-cache-dir -e ".[train,dev]"

RUN useradd -m -u 1000 va && mkdir -p /work && chown va /work /app
USER va
ENV VA_DEVICE=cuda PYTHONUNBUFFERED=1 VA_WORK=/work
CMD ["bash"]
