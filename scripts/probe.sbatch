#!/usr/bin/env bash
#SBATCH -J nra-probe
#SBATCH -p scc-cpu
#SBATCH -c 8
#SBATCH --mem-per-cpu=5G
#SBATCH -t 1:00:00
#SBATCH -o experiments/slurm/%x-%A_%a.out
set -euo pipefail
cd ~/tactical-transformer
source venv/bin/activate
python src/probe.py run --benchmarks data/benchmarks-nra.txt --task-id $SLURM_ARRAY_TASK_ID --chunk 500 --workers 8 --out-root experiments/probe-nra "$@"
