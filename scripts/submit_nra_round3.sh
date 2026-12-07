#!/usr/bin/env bash
# QF_NRA round 3. Run on a login node.
#   1. set scores (log-probabilities of the 40 strategies per held-out benchmark) of the trained set
#      models, into experiments/scores/, for ensembles scored offline on the table and the rerun
#   2. soft-set with the hand-made whole-graph features as an extra input (graph_features), 3 seeds,
#      then their set scores too
set -euo pipefail
cd ~/tactical-transformer
mkdir -p experiments/slurm experiments/scores
D="--data experiments/train-nra-x/all.csv --excluded data/excluded-nra.txt"
out=""
for run in soft-set soft-set-s41 soft-set-s42 risk-set risk-set-s41 risk-set-s42 risk; do
  id=$(sbatch --parsable -J nra-score-$run -t 1:00:00 scripts/train.sbatch --experiment experiments/nra-$run.json $D \
    --skip-train --score-set experiments/scores/nra-$run.npz)
  out="$out score-$run=$id"
done
for run in soft-set-feat soft-set-feat-s41 soft-set-feat-s42; do
  id=$(sbatch --parsable -J nra-$run -t 8:00:00 scripts/train.sbatch --experiment experiments/nra-$run.json $D)
  sid=$(sbatch --parsable -J nra-score-$run -d afterok:$id -t 1:00:00 scripts/train.sbatch \
    --experiment experiments/nra-$run.json $D --skip-train --score-set experiments/scores/nra-$run.npz)
  out="$out nra-$run=$id score=$sid"
done
echo "$out" | tee experiments/slurm/chain-nra-round3.txt
