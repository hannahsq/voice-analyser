#!/usr/bin/env bash
# D-164 phase 4: the reproduction gate. From clean clones of vocal-synth and voice-bench at v1.0.0rc1 and of
# voice-analyser's d164-split branch (for the adapter), re-score D-163 for its four checkpoints with
# `python -m voice_bench.accept`: the gold sets on dev and semi-private (a second semi-private use, for reproduction
# only: logged here and in D-164), the hard-case suite, every probe in the thresholds file, and the closed-phase columns
# (on the CPU alongside); then the reports, and scripts/analysis/d164_gate.py compares them with D-163's.
# Every step skips if its output exists.
#
# runs/d164_gate/work/data is a JUNCTION to this repo's data/ (the probes read data/probes and data/manifests from the
# working directory). The chain removes it at the end; if the chain stops early, remove it with `rmdir` (never a
# recursive delete) before deleting runs/d164_gate.
set -u
cd /c/github/voice-analyser
VA=/c/github/voice-analyser
LOG=$VA/runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d164 gate $*; stopping"; exit 1; }
export MIOPEN_FIND_MODE=FAST VA_DEVICE=cuda VOICE_BENCH_ADAPTER=vocal_analysis.bench_adapter
PY=$VA/.venv/Scripts/python.exe
G=$VA/runs/d164_gate
SRC=$G/src
W=$G/work
L=$G/logs
mkdir -p $SRC $W/reports $L

# 1. clean checkouts
[ -d $SRC/vocal-synth ] || git clone -q --branch v1.0.0rc1 /c/github/vocal-synth $SRC/vocal-synth || fail "clone vocal-synth"
[ -d $SRC/voice-bench ] || git clone -q --branch v1.0.0rc1 /c/github/voice-bench $SRC/voice-bench || fail "clone voice-bench"
[ -d $SRC/voice-analyser ] || git clone -q --depth 1 --branch d164-split file:///c/github/voice-analyser $SRC/voice-analyser \
  || fail "clone voice-analyser d164-split"
export PYTHONPATH="$(cygpath -w $SRC/vocal-synth);$(cygpath -w $SRC/voice-bench);$(cygpath -w $SRC/voice-analyser)"
cd $W  # not the repo root: Python puts the working directory first on sys.path, and main's vocal_analysis is there
for r in vocal-synth voice-bench voice-analyser; do echo "$r $(git -C $SRC/$r rev-parse --short HEAD)"; done > $L/commits.txt
$PY -c "
import sys, vocal_analysis, vocal_synth, voice_bench, voice_bench.accept, vocal_analysis.eval.teacher_eval as te
src = sys.argv[1].replace('/', '\\\\').lower()
for m in (vocal_analysis, vocal_synth, voice_bench, te):
    print(m.__name__, m.__file__)
    assert m.__file__.lower().startswith(src), m.__file__
" "$(cygpath -w $SRC)" >> $L/commits.txt 2>&1 || fail "imports do not come from the clean clones ($L/commits.txt)"

# 2. the working directory and the spec
[ -e $W/data ] || MSYS_NO_PATHCONV=1 cmd /c mklink /J "$(cygpath -w $W/data)" "$(cygpath -w $VA/data)" > /dev/null || fail "junction"
cat > $W/spec.json <<EOF
{"name": "D-163", "title": "M3's acceptance",
 "candidate": {"label": "teacher v3.1", "short": "v3.1",
               "models": {"d040_5b_s1_b20k": "$VA/runs/d040_5b_s1_b20k/ckpt_last.pt",
                          "d040_5b_s2_b20k": "$VA/runs/d040_5b_s2_b20k/ckpt_last.pt"}},
 "baseline": {"label": "teacher v2", "short": "v2",
              "models": {"teacher_v2_d16k": "$VA/runs/teacher_v2_d16k/ckpt_last.pt",
                         "teacher_v2s1_d16k": "$VA/runs/teacher_v2s1_d16k/ckpt_last.pt"}},
 "tagged": "d040_5b_s2_b20k", "seed": 163,
 "cache": "cache", "out": "out", "suite": "$VA/data/synth/suite_v1", "probes": "reports/probes",
 "closed_phase": {"reference": "$VA/cache/m3w/ptdb_egg_sub.npz", "audio_root": "$VA/data/ptdb_tug"},
 "config": ["data.root=$VA/data", "data.manifests=$SRC/voice-bench/data/manifests"]}
EOF
sed -i 's#/c/github/#C:/github/#g' $W/spec.json
A="$PY -u -m voice_bench.accept spec.json"
CK="$VA/runs/d040_5b_s1_b20k/ckpt_last.pt $VA/runs/d040_5b_s2_b20k/ckpt_last.pt $VA/runs/teacher_v2_d16k/ckpt_last.pt $VA/runs/teacher_v2s1_d16k/ckpt_last.pt"
say "d164 gate: start ($(tr '\n' ' ' < $L/commits.txt | cut -c1-120))"

# 3. closed phase on the CPU alongside
VA_DEVICE=cpu $A closed-phase > $L/closed_phase.log 2>&1 &
CPJ=$!

# 4. inference on the GPU
$A gold dev > $L/gold_dev.log 2>&1 || fail "gold dev"
say "d164 gate: semi-private use (reproduction only; logged in D-164)"
$A gold semi > $L/gold_semi.log 2>&1 || fail "gold semi"
$A suite > $L/suite.log 2>&1 || fail "suite"
for ck in $CK; do
  m=$(basename $(dirname $ck))
  for p in counterfactual bandwidth polezero chain articulation shift timing voice stretch bwhold gain valley; do
    [ -s reports/probes/$p/$m.json ] || $PY -m voice_bench.eval.probes.run score $p $ck >> $L/probes_$m.log 2>&1 || fail "probe $p $m"
  done
  [ -s reports/probes/channel/$m.json ] || $PY -m voice_bench.eval.probes.channel score $ck >> $L/probes_$m.log 2>&1 || fail "probe channel $m"
  [ -s reports/probes/scale/$m.json ] || $PY -m voice_bench.eval.probes.scale score $ck >> $L/probes_$m.log 2>&1 || fail "probe scale $m"
  [ -s reports/probes/reversal/$m.json ] || $PY -m voice_bench.eval.probes.reversal $ck >> $L/probes_$m.log 2>&1 || fail "probe reversal $m"
  say "d164 gate: probes scored for $m"
done
wait $CPJ || fail "closed phase ($L/closed_phase.log)"

# 5. the reports (CPU), then the comparison
export VA_DEVICE=cpu
for t in dev semi; do [ -s out/gold_$t.json ] || $A report $t > $L/report_$t.log 2>&1 || fail "report $t"; done
$A reading > $L/reading.log 2>&1 || fail "reading"
$A reported > $L/reported.log 2>&1 || fail "reported"
cd $VA
MSYS_NO_PATHCONV=1 cmd /c rmdir "$(cygpath -w $W/data)" || fail "removing the junction $W/data"
$PY scripts/analysis/d164_gate.py $G > $L/compare.log 2>&1 || fail "comparison"
say "d164 gate: done ($(grep '^Gate:' reports/analysis/d164/gate.txt))"
