#!/usr/bin/env bash
# The whole pipeline for one more logic, as one Slurm dependency chain (what was done for QF_NRA in
# submit_nra.sh, submit_crosseval_nra.sh, rounds 2-3 and submit_z3alpha_nra.sh). Run on a login node.
#
#   scripts/submit_logic.sh QF_LIA lia            every benchmark of the logic
#   scripts/submit_logic.sh QF_NIA nia 4000       at most 4000 benchmarks per family
#   AFTER=<jobid> scripts/submit_logic.sh ...     the graph-cache job waits for that job (one cache writer at a time)
#
#   prepare (here) -> stage1 (array) -> merge -> split -> crosseval-plan -> crosseval (array) -> merge-x -> stats
#                  -> baseline (array) ----------------------------------------------------------------/
#   merge-x -> rerun-plan -> rerun (array)        the 40 strategies on the held-out benchmarks, a second time
#           -> graphs                             parse every formula into the shared cache
#           -> soft-set x 3 seeds -> set scores   the model
#           -> z3alpha synth -> eval              one synthesized strategy, published setup
set -euo pipefail
LOGIC=${1:?usage: $0 LOGIC TAG [MAX_PER_FAMILY]}
T=${2:?usage: $0 LOGIC TAG [MAX_PER_FAMILY]}
CAP=${3:-0}
cd ~/tactical-transformer
mkdir -p experiments/slurm experiments/scores
G=scripts/generate_data.sh
O=experiments/slurm/%x-%j.out
TASKS=data/stage1_tasks_$T.csv
TRAIN=experiments/train-$T
X=experiments/train-$T-x
EXCL=data/excluded-$T.txt
SET=data/strategy-set-$T.txt

# prepare runs here: the array sizes below depend on the number of blocks
source venv/bin/activate
python src/generate.py prepare --logics $LOGIC --benchmarks $(ls smtlib/non-incremental/$LOGIC) --seed 2 \
  --max-per-family $CAP --blocks-dir data/blocks-$T --tasks $TASKS
N=$(( $(tail -n +2 $TASKS | wc -l) ))
B=$(cat data/blocks-$T/block-*.txt | wc -l)
CHUNKS=$(( (B / 5 + 50) * 40 / 1600 + 1 ))   # held-out is ~20% of the benchmarks; spare tasks exit at once
echo "$LOGIC: $B benchmarks, $N blocks, up to $CHUNKS rerun chunks"

J1=$(sbatch --parsable -J $T-stage1 --array=0-$((N - 1))%60 -c 8 --mem-per-cpu=3G -t 4:00:00 $G stage1 \
  --tasks $TASKS --out-root experiments/stage1-$T)
J2=$(sbatch --parsable -J $T-baseline --array=0-$((N - 1))%40 -c 8 --mem-per-cpu=2G -t 1:00:00 $G baseline \
  --tasks $TASKS --out-root experiments/baseline-$T)
# afterany: a few failed array tasks should not block the rest
J3=$(sbatch --parsable -J $T-merge -d afterany:$J1 -c 2 --mem-per-cpu=8G -t 0:45:00 -o $O $G merge \
  --stage1-root experiments/stage1-$T --train $TRAIN)
J4=$(sbatch --parsable -J $T-split -d afterok:$J3 -p scc-cpu -c 2 --mem-per-cpu=8G -t 0:30:00 -o $O \
  --wrap "source venv/bin/activate && python src/generate.py split --train $TRAIN --out $EXCL")
J5=$(sbatch --parsable -J $T-xplan -d afterok:$J4 -c 2 --mem-per-cpu=8G -t 0:30:00 -o $O $G crosseval-plan \
  --train $TRAIN --excluded $EXCL --tasks $TASKS --out-set $SET --pairs-dir data/crosseval-$T)
J6=$(sbatch --parsable -J $T-xeval -d afterok:$J5 --array=0-$((N - 1))%60 -c 8 --mem-per-cpu=5G -t 1:30:00 $G crosseval \
  --pairs-dir data/crosseval-$T --out-root experiments/crosseval-$T)
J7=$(sbatch --parsable -J $T-xmerge -d afterany:$J6 -c 2 --mem-per-cpu=8G -t 0:45:00 -o $O $G merge \
  --stage1-root experiments/stage1-$T --extra-root experiments/crosseval-$T --train $X)
J8=$(sbatch --parsable -J $T-xstats -d afterok:$J7,afterany:$J2 -c 1 --mem-per-cpu=8G -t 0:30:00 -o $O $G stats \
  --train $X --baseline-root experiments/baseline-$T)

J9=$(sbatch --parsable -J $T-rerun-plan -d afterok:$J7 -c 2 --mem-per-cpu=8G -t 0:30:00 -o $O $G rerun-plan \
  --data $X/all.csv --benchmarks $EXCL --strategy-set $SET --pairs-dir data/rerun-$T --chunk 1600)
J10=$(sbatch --parsable -J $T-rerun -d afterok:$J9 --array=0-$((CHUNKS - 1))%60 -c 8 --mem-per-cpu=5G -t 1:30:00 $G crosseval \
  --pairs-dir data/rerun-$T --out-root experiments/rerun-$T)

# parse the formulas once into the shared cache; training jobs work on a node-local copy and would
# otherwise each parse them again
DEP="afterok:$J7"; [[ -n "${AFTER:-}" ]] && DEP="$DEP,afterany:$AFTER"
J11=$(sbatch --parsable -J $T-graphs -d $DEP -p scc-cpu -c 16 --mem-per-cpu=4G -t 12:00:00 -o $O \
  --wrap "source venv/bin/activate && python src/diagnose.py graphs --data $X/all.csv --excluded $EXCL --max-nodes 4096")

out="stage1=$J1 baseline=$J2 merge=$J3 split=$J4 xplan=$J5 xeval=$J6 xmerge=$J7 xstats=$J8 rerun-plan=$J9 rerun=$J10 graphs=$J11"
D="--data $X/all.csv --excluded $EXCL"
for seed in 40 41 42; do
  run=$T-soft-set; [[ $seed != 40 ]] && run=$run-s$seed
  python - "$run" "$seed" "$LOGIC" "$SET" <<'E'
import json, sys
name, seed, logic, strategy_set = sys.argv[1:]
c = json.load(open("experiments/nra-soft-set.json"))
c.update(name=name, seed=int(seed), train_logics=[logic], test_logics=[logic], strategy_set=strategy_set,
         train_size=20000, test_size=10000)   # caps: every benchmark of the logic is used
json.dump(c, open(f"experiments/{name}.json", "w"), indent=4)
E
  id=$(sbatch --parsable -J $run -d afterok:$J7,afterany:$J11 -t 12:00:00 scripts/train.sbatch --experiment experiments/$run.json $D)
  sid=$(sbatch --parsable -J $T-score-${run#$T-} -d afterok:$id -t 1:00:00 scripts/train.sbatch \
    --experiment experiments/$run.json $D --skip-train --score-set experiments/scores/$run.npz)
  out="$out $run=$id score=$sid"
done

Z="--logic $LOGIC --table $X/all.csv --excluded $EXCL --root experiments/z3alpha-$T"
J12=$(sbatch --parsable -J $T-z3alpha-synth -d afterok:$J7 -p scc-cpu -c 64 --mem-per-cpu=5G -t 24:00:00 -o $O \
  --wrap "source venv/bin/activate && python scripts/z3alpha_baseline.py synth --workers 64 $Z")
J13=$(sbatch --parsable -J $T-z3alpha-eval -d afterok:$J12 -p scc-cpu -c 8 --mem-per-cpu=5G -t 3:00:00 -o $O \
  --wrap "source venv/bin/activate && python scripts/z3alpha_baseline.py pairs $Z && python src/generate.py crosseval --task-id 0 --pairs-dir experiments/z3alpha-$T/pairs --out-root experiments/z3alpha-$T/eval --workers 8")
out="$out z3alpha-synth=$J12 z3alpha-eval=$J13"
echo "$out" | tee experiments/slurm/chain-$T.txt
