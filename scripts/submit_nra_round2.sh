#!/usr/bin/env bash
# QF_NRA round 2: how much of the measured differences is noise. Run on a login node.
#   1. rerun: every strategy of the 40-strategy set on every held-out benchmark, a second time,
#      into experiments/rerun-nra (the honest ceiling: oracle picked on the table, scored on the rerun)
#   2. seeds: soft-set and risk-set with seeds 41 and 42 (seed 40 is already done)
set -euo pipefail
cd ~/tactical-transformer
mkdir -p experiments/slurm
G=scripts/generate_data.sh
O=experiments/slurm/%x-%j.out

J1=$(sbatch --parsable -J nra-rerun-plan -c 2 --mem-per-cpu=8G -t 0:30:00 --qos=2h -o $O $G rerun-plan \
  --data experiments/train-nra-x/all.csv --benchmarks data/excluded-nra.txt \
  --strategy-set data/strategy-set-nra.txt --pairs-dir data/rerun-nra --chunk 1600)
# 2408 x 40 = 96,320 pairs in 61 chunks; same per-node load as crosseval (8 z3 on 8 cores, 4 GB cap each)
J2=$(sbatch --parsable -J nra-rerun -d afterok:$J1 --array=0-60%60 -c 8 --mem-per-cpu=5G -t 1:30:00 $G crosseval \
  --pairs-dir data/rerun-nra --out-root experiments/rerun-nra)

T=""
for run in soft-set-s41 soft-set-s42 risk-set-s41 risk-set-s42; do
  id=$(sbatch --parsable -J nra-$run -t 8:00:00 scripts/train.sbatch --experiment experiments/nra-$run.json \
    --data experiments/train-nra-x/all.csv --excluded data/excluded-nra.txt)
  T="$T nra-$run=$id"
done
echo "rerun-plan=$J1 rerun=$J2$T" | tee experiments/slurm/chain-nra-round2.txt
