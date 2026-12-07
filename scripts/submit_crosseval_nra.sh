#!/usr/bin/env bash
# QF_NRA cross-evaluation: run every strategy of a fixed set on every benchmark, as one Slurm chain.
# Run on a login node. The merged table goes to experiments/train-nra-x, so experiments/train-nra
# (which running trainings read) stays as it is.
#
#   plan -> crosseval (array, one task per block) -> merge -> stats
set -euo pipefail
cd ~/tactical-transformer
mkdir -p experiments/slurm
G=scripts/generate_data.sh
O=experiments/slurm/%x-%j.out

TASKS=data/stage1_tasks_nra.csv
MAX_TASK=$(( $(tail -n +2 "$TASKS" | wc -l) - 1 ))  # blocks without missing pairs exit at once

J1=$(sbatch --parsable -J nra-xplan -c 2 --mem-per-cpu=8G -t 0:30:00 --qos=2h -o $O $G crosseval-plan \
  --train experiments/train-nra --excluded data/excluded-nra.txt --tasks $TASKS \
  --out-set data/strategy-set-nra.txt --pairs-dir data/crosseval-nra)
# 8 z3 at a time, each capped at 4 GB by crosseval's --memory-mb default, inside 40 GB
J2=$(sbatch --parsable -J nra-xeval -d afterok:$J1 --array=0-$MAX_TASK%60 -c 8 --mem-per-cpu=5G -t 1:00:00 $G crosseval \
  --pairs-dir data/crosseval-nra --out-root experiments/crosseval-nra)
# afterany: a failed block only leaves its pairs missing; training counts them as unsolved
J3=$(sbatch --parsable -J nra-xmerge -d afterany:$J2 -c 2 --mem-per-cpu=8G -t 0:45:00 --qos=2h -o $O $G merge \
  --stage1-root experiments/stage1-nra --extra-root experiments/crosseval-nra --train experiments/train-nra-x)
J4=$(sbatch --parsable -J nra-xstats -d afterok:$J3 -c 1 --mem-per-cpu=8G -t 0:30:00 --qos=2h -o $O $G stats \
  --train experiments/train-nra-x --baseline-root experiments/baseline-nra)

echo "plan=$J1 crosseval=$J2 merge=$J3 stats=$J4" | tee experiments/slurm/chain-nra-crosseval.txt
