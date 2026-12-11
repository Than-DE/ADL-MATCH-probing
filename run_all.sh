#!/bin/sh
# All 24 pretraining runs (8 folds x 3 seeds), one after another; finished runs are skipped,
# so it can be restarted. Logs: results/emb/logs/. First run only: sh run_all.sh 1 0
#   nohup sh run_all.sh > results/run_all.log 2>&1 &
cd "$(dirname "$0")/code" || exit 1
PY=${PY:-../.venv/bin/python}
mkdir -p ../results/emb/logs
for s in ${2:-0 1 2}; do for f in ${1:-1 2 3 4 5 6 7 8}; do
  [ -f ../results/emb/fold${f}_seed${s}.npz ] && continue
  echo "$(date '+%F %T') fold $f seed $s"
  caffeinate -i "$PY" mamp.py "$f" "$s" > ../results/emb/logs/fold${f}_seed${s}.log 2>&1 || echo "  failed, see log"
done; done
echo "$(date '+%F %T') done"
