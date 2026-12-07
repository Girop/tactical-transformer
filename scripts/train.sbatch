#!/usr/bin/env bash
#SBATCH --job-name=train
#SBATCH --partition=scc-gpu
#SBATCH -G A100:1
#SBATCH --cpus-per-task=8
#SBATCH --time=2-00:00:00
#SBATCH --output=experiments/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

# Train + test the tactic transformer. Submit from the repo root: sbatch scripts/train.sbatch [--data DIR] [--sample-count N]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/..}"
source "${VENV:-venv}/bin/activate"
command -v z3 >/dev/null || { echo "z3 binary not found in PATH" >&2; exit 1; }
export PYTHONUNBUFFERED=1
nvidia-smi -L

# SQLite's WAL mode is unsafe on the shared filesystem, and several jobs use the cache at once:
# work on a node-local copy (graphs already parsed stay available; new entries are dropped at the end)
if [[ -n "${SLURM_JOB_ID:-}" && -f .cache.db ]]; then
    LOCAL_DIR=$(mktemp -d "${TMPDIR:-/tmp}/tt-${SLURM_JOB_ID}-XXXX")
    trap 'rm -rf "$LOCAL_DIR"' EXIT
    python -c 'import sqlite3, sys; src = sqlite3.connect(sys.argv[1]); dst = sqlite3.connect(sys.argv[2]); src.backup(dst); dst.close()' \
        .cache.db "$LOCAL_DIR/cache.db"
    export TT_CACHE="$LOCAL_DIR/cache.db"
    echo "Using node-local cache $TT_CACHE ($(du -h "$TT_CACHE" | cut -f1))"
fi
python src/main.py "$@"
