#!/usr/bin/env bash
# QF_NRA round 4: soft-set with the 50 ms runtime probe vectors (src/probe.py, experiments/probe-nra-50)
# as an extra input, 3 seeds, then their set scores for offline evaluation with the probe time charged.
set -euo pipefail
cd ~/tactical-transformer
mkdir -p experiments/slurm experiments/scores
D="--data experiments/train-nra-x/all.csv --excluded data/excluded-nra.txt"
out=""
for run in soft-set-probe soft-set-probe-s41 soft-set-probe-s42; do
  id=$(sbatch --parsable -J nra-$run -t 8:00:00 scripts/train.sbatch --experiment experiments/nra-$run.json $D)
  sid=$(sbatch --parsable -J nra-score-$run -d afterok:$id -t 1:00:00 scripts/train.sbatch \
    --experiment experiments/nra-$run.json $D --skip-train --score-set experiments/scores/nra-$run.npz)
  out="$out nra-$run=$id score=$sid"
done
echo "$out" | tee experiments/slurm/chain-nra-round4.txt
