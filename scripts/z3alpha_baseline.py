"""z3alpha baseline (QF_NRA by default; --logic/--table/--excluded/--root for another logic) as in the IJCAI'24 setup: one branched strategy synthesized on 750
training benchmarks (10 s timeout, 800 MCTS simulations, 300,000 branched simulations, 20 linear
strategies), then timed on our held-out benchmarks. The 750 are sampled from the training side
only, so the held-out set stays unseen.

  python scripts/z3alpha_baseline.py synth --workers 64     # sample, write config, run z3alpha.synthesize
  python scripts/z3alpha_baseline.py pairs                  # held-out x synthesized strategy, for generate.py crosseval
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path("experiments/z3alpha-nra")
TABLE = Path("experiments/train-nra-x/all.csv")
EXCLUDED = Path("data/excluded-nra.txt")
LOGIC = "QF_NRA"


def table_benchmarks() -> dict[str, str]:
    fam = {}
    with open(TABLE) as fp:
        for r in csv.DictReader(fp):
            fam[r["benchmark"]] = r["family"]
    return fam


def cmd_synth(args):
    train_dir = ROOT / "train"
    if not train_dir.exists():
        excluded = set(EXCLUDED.read_text().splitlines())
        pool = sorted(b for b in table_benchmarks() if b not in excluded)
        sample = random.Random(args.seed).sample(pool, args.train_size)
        train_dir.mkdir(parents=True)
        for i, b in enumerate(sample):
            (train_dir / f"benchmark{i}.smt2").symlink_to(Path(b).resolve())
        (ROOT / "train.txt").write_text("\n".join(sample) + "\n")
    config = {"logic": LOGIC, "train_dir": str(train_dir), "timeout": 10, "mcts_sims": args.mcts_sims,
              "branched_sims": args.branched_sims, "max_ln_strategies": 20, "parent_log_dir": str(ROOT / "synth")}
    (ROOT / "synthesis.json").write_text(json.dumps(config, indent=2))

    # z3alpha reads its worker count from env_config.json in its repo; set it here without editing that file
    import z3alpha.synthesize as synth
    from z3alpha.config.env import EnvConfig
    synth.load_env_config = lambda *a, **k: EnvConfig(workers=args.workers, z3_path="z3", z3_version="4.16.0")
    sys.argv = ["z3alpha.synthesize", str(ROOT / "synthesis.json")]
    synth.main()


def cmd_pairs(args):
    runs = sorted((ROOT / "synth").glob("out-*/synthesized_strategy.txt"))
    if not runs:
        raise SystemExit(f"no synthesized_strategy.txt under {ROOT}/synth")
    strat = runs[-1].read_text().strip()
    fam = table_benchmarks()
    held = [b for b in EXCLUDED.read_text().splitlines() if b in fam]
    out = ROOT / "pairs"
    out.mkdir(exist_ok=True)
    with open(out / "pairs-000.csv", "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["benchmark", "strat", "logic", "family"])
        for b in held:
            w.writerow([b, strat, LOGIC, fam[b]])
    print(f"{len(held)} held-out benchmarks x strategy from {runs[-1]}:\n{strat}")


def main():
    global ROOT, TABLE, EXCLUDED, LOGIC
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["synth", "pairs"])
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--train-size", type=int, default=750)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mcts-sims", type=int, default=800)
    ap.add_argument("--branched-sims", type=int, default=300000)
    ap.add_argument("--root", type=Path, default=ROOT, help="output directory (another one for a smoke run)")
    ap.add_argument("--table", type=Path, default=TABLE, help="merged results table (all.csv)")
    ap.add_argument("--excluded", type=Path, default=EXCLUDED, help="held-out benchmarks")
    ap.add_argument("--logic", default=LOGIC)
    args = ap.parse_args()
    ROOT, TABLE, EXCLUDED, LOGIC = args.root, args.table, args.excluded, args.logic
    {"synth": cmd_synth, "pairs": cmd_pairs}[args.command](args)


if __name__ == "__main__":
    main()
