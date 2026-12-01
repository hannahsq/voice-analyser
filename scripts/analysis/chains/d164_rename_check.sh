#!/usr/bin/env bash
# D-164 amendment 3, check 3: the renamed packages rebuild the gate's reports from the gate's cached predictions,
# byte-identical. CPU only, no inference: the cache is a hardlinked copy of the gate's, and the check fails if any cache
# file is added or rewritten (a missing key would mean re-scoring). Re-reads cached semi-private predictions: logged.
#
# runs/d164_rename/work/data is a JUNCTION to this repo's data/, removed at the end; if the script stops early, remove
# it with `rmdir` (never a recursive delete) before deleting runs/d164_rename.
set -u
cd /c/github/voice-analyser
VA=/c/github/voice-analyser
LOG=$VA/runs/orchestrator.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
fail() { say "FAILED: d164 rename check $*"; exit 1; }
PY=$VA/.venv/Scripts/python.exe
GW=$VA/runs/d164_gate/work
W=$VA/runs/d164_rename/work
[ -e $W ] && fail "$W exists"
mkdir -p $W/out
cp -al $GW/cache $W/cache && cp -al $GW/reports $W/reports && cp $GW/spec.json $W/spec.json || fail "copy"
MSYS_NO_PATHCONV=1 cmd /c mklink /J "$(cygpath -w $W/data)" "$(cygpath -w $VA/data)" > /dev/null || fail "junction"
export PYTHONPATH="$(cygpath -w /c/github/voice-analyser-split)" VA_DEVICE=cpu VOICE_ANALYSER_BENCH_ADAPTER=vocal_analysis.bench_adapter
cd $W
$PY -c "
import vocal_analysis, voice_analyser_bench.accept as a, voice_analyser_synth as s
for m in (vocal_analysis, a, s): print(m.__name__, m.__file__)
assert 'voice-analyser-split' in vocal_analysis.__file__ and 'voice-analyser-bench' in a.__file__ and 'voice-analyser-synth' in s.__file__
" > ../imports.txt 2>&1 || fail "imports (runs/d164_rename/imports.txt)"
(cd cache && find . -type f -printf '%p %s %T@\n' | sort) > ../cache_before.txt
say "d164 rename check: semi-private cached predictions re-read (reproduction only, no inference; logged in D-164)"
A="$PY -u -m voice_analyser_bench.accept spec.json"
for t in dev semi; do $A report $t > ../report_$t.log 2>&1 || fail "report $t"; done
$A reading > ../reading.log 2>&1 || fail "reading"
$A reported > ../reported.log 2>&1 || fail "reported"
(cd cache && find . -type f -printf '%p %s %T@\n' | sort) > ../cache_after.txt
cd $VA
MSYS_NO_PATHCONV=1 cmd /c rmdir "$(cygpath -w $W/data)" || fail "removing the junction"
cmp -s runs/d164_rename/cache_before.txt runs/d164_rename/cache_after.txt || fail "the cache changed (inference ran?)"
R=0
for f in $(cd $GW/out && ls); do
  if cmp -s $GW/out/$f $W/out/$f; then echo "identical  $f"; else echo "DIFFERS    $f"; R=1; fi
done > runs/d164_rename/compare.txt
for f in $(cd $W/out && ls); do [ -e $GW/out/$f ] || { echo "EXTRA      $f"; R=1; }; done >> runs/d164_rename/compare.txt
[ $R = 0 ] && say "d164 rename check: reports byte-identical" || fail "reports differ (runs/d164_rename/compare.txt)"
