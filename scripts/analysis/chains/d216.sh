#!/usr/bin/env bash
# D-216: D-211's arms (B, B+I) on the low-f0 F1 probes (D-130, D-131) and the length-head probes (D-132 v2, D-134, D-135).
# Clips are already rendered; each probe's own score command; then the comparison against 5b.
set -u
cd /c/github/voice-analyser
LOG=runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d216 $*; stopping"; exit 1; }
export MIOPEN_FIND_MODE=FAST
PY=./.venv/Scripts/python.exe
say "d216: start (GPU scoring)"
for m in d211_b_s1_b20k d211_b_s2_b20k d211_bi_s1_b20k d211_bi_s2_b20k; do
  C=runs/$m/ckpt_last.pt
  [ -s reports/probes/vowelplane/${m}_raw.npz ] || VA_DEVICE=cuda $PY -I scripts/analysis/d130_sweep.py score $m $C >> runs/d216_score.log 2>&1 || fail "d130 $m"
  [ -s reports/probes/vowelplane_d131/${m}_w100_raw.npz ] || VA_DEVICE=cuda $PY -I scripts/analysis/d131_context.py score $m $C >> runs/d216_score.log 2>&1 || fail "d131 $m"
  [ -s reports/probes/length_f0_v2/${m}.npz ] || VA_DEVICE=cuda $PY -I scripts/analysis/d132_length_f0.py score $m $C >> runs/d216_score.log 2>&1 || fail "d132 $m"
  [ -s reports/probes/vowel_length_kl/${m}.npz ] || VA_DEVICE=cuda $PY -I scripts/analysis/d134_vowel_length.py score $m $C >> runs/d216_score.log 2>&1 || fail "d134 $m"
  [ -s reports/probes/chimera/${m}.npz ] || VA_DEVICE=cuda $PY -I scripts/analysis/d135_chimera.py score $m $C >> runs/d216_score.log 2>&1 || fail "d135 $m"
  say "d216: $m scored"
done
say "d216: GPU free"
[ -s reports/analysis/d216/d216.txt ] || $PY -I scripts/analysis/d216_probe_followup.py analyse > runs/d216_analyse.log 2>&1 || fail "analyse"
say "d216: done"
