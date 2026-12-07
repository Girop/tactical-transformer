#!/usr/bin/env bash
# QF_NRA, every family: z3alpha MCTS data + plain-z3 baseline + per-family stats, as one Slurm dependency chain.
# Run on a login node. Outputs are kept apart from the multi-logic data (data/blocks, experiments/train, ...).
#
#   prepare  -> stage1 (array)   -> merge -> stats
#            -> baseline (array) --------/
set -euo pipefail
cd ~/tactical-transformer
mkdir -p experiments/slurm
G=scripts/generate_data.sh
O=experiments/slurm/%x-%j.out

TASKS=data/stage1_tasks_nra.csv
# ~12.2k benchmarks / 40 per block = ~304 tasks; indices past the end of $TASKS exit immediately.
MAX_TASK=399

FAMILIES="20161105-Sturm-MBO 20161105-Sturm-MGC 20170501-Heizmann-UltimateInvariantSynthesis
  20180501-Economics-Mulligan 2019-ezsmt 20200911-Pine 20211101-Geogebra 20220314-Uncu
  20240407-pPDA-Chiari-Pontiggia-Winkler LassoRanker UltimateAutomizer hong hycomp kissing
  meti-tarski zankl"

# The 2h QOS allows only 10 submitted jobs per user, so the arrays use the normal QOS.
J1=$(sbatch --parsable -J nra-prepare -c 4 --mem-per-cpu=2G -t 0:30:00 --qos=2h -o $O $G prepare \
  --logics QF_NRA --benchmarks $FAMILIES --seed 2 --blocks-dir data/blocks-nra --tasks $TASKS)
J2=$(sbatch --parsable -J nra-stage1 -d afterok:$J1 --array=0-$MAX_TASK%60 -c 8 --mem-per-cpu=3G -t 3:30:00 $G stage1 \
  --tasks $TASKS --out-root experiments/stage1-nra)
J3=$(sbatch --parsable -J nra-baseline -d afterok:$J1 --array=0-$MAX_TASK%40 -c 8 --mem-per-cpu=2G -t 1:00:00 $G baseline \
  --tasks $TASKS --out-root experiments/baseline-nra)
# afterany: a few failed array tasks should not block merge/stats.
J4=$(sbatch --parsable -J nra-merge -d afterany:$J2 -c 2 --mem-per-cpu=8G -t 0:45:00 --qos=2h -o $O $G merge \
  --stage1-root experiments/stage1-nra --train experiments/train-nra)
J5=$(sbatch --parsable -J nra-stats -d afterany:$J4:$J3 -c 1 --mem-per-cpu=8G -t 0:30:00 --qos=2h -o $O $G stats \
  --train experiments/train-nra --baseline-root experiments/baseline-nra)

echo "prepare=$J1 stage1=$J2 baseline=$J3 merge=$J4 stats=$J5" | tee experiments/slurm/chain-nra.txt
