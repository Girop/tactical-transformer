#!/usr/bin/env bash
# z3alpha baseline for QF_NRA (published setup, see scripts/z3alpha_baseline.py). Run on a login node.
#   synth (one 64-core job) -> pairs + crosseval of the synthesized strategy on the held-out benchmarks
set -euo pipefail
cd ~/tactical-transformer
mkdir -p experiments/slurm experiments/z3alpha-nra
O=experiments/slurm/%x-%j.out
J1=$(sbatch --parsable -J nra-z3alpha-synth -p scc-cpu -c 64 --mem-per-cpu=5G -t 24:00:00 -o $O \
  --wrap "source venv/bin/activate && python scripts/z3alpha_baseline.py synth --workers 64")
J2=$(sbatch --parsable -J nra-z3alpha-eval -d afterok:$J1 -p scc-cpu -c 8 --mem-per-cpu=5G -t 2:00:00 -o $O \
  --wrap "source venv/bin/activate && python scripts/z3alpha_baseline.py pairs && python src/generate.py crosseval --task-id 0 --pairs-dir experiments/z3alpha-nra/pairs --out-root experiments/z3alpha-nra/eval --workers 8")
echo "synth=$J1 eval=$J2" | tee experiments/slurm/chain-nra-z3alpha.txt
