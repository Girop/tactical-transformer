"""Data-generation pipeline for the tactic transformer.

Subcommands (run in order):
  prepare   Discover SMT-LIB benchmarks, partition into blocks, write task table.
  stage1    Run one MCTS search per task (one Slurm array element each).
  baseline  Run plain z3 (no strategy) on one block of the task table (one Slurm array element each).
  merge     Merge stage-1 results, enrich with logic/family, write training CSVs.
  stats     Per-family comparison of z3alpha's best strategy per benchmark (VBS) with plain z3.
  split     Draw held-out test benchmarks per logic/family, write them to an exclusion list.
  crosseval-plan  Pick a fixed strategy set on the training benchmarks; list the (benchmark, strategy)
                  pairs not yet run, one file per block.
  crosseval       Run one block's missing pairs (one Slurm array element each), so that every
                  benchmark has a result for every strategy in the set. merge --extra-root adds them.
  rerun-plan      List every (benchmark, strategy) pair of a benchmark list x strategy set, shuffled into
                  chunks, for crosseval to run again: a second, independent measurement of timing noise.

See scripts/generate_data.sh for cluster and local invocation.
"""

import argparse
import csv
import json
import logging
import math
import random
import shutil
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from labels import Results, Tolerance
from utils import seed_everything
from z3alpha.config import setup_logging
from z3alpha.evaluator import SolverRunner
from z3alpha.mcts import LinearStrategySearchRun
from z3alpha.mcts.param_selection import ParamSelectionConfig
from z3alpha.mcts.run import MctsConfig
from z3alpha.tactics.logic_config import load_logic_config
from z3alpha.utils import create_benchmark_list

log = logging.getLogger(__name__)


LABEL_COLUMNS = ["strat", "logic", "family", "benchmark", "status", "time_s", "solved"]
STATUSES = {"sat", "unsat", "timeout", "unknown", "error"}
BASELINE_COLUMNS = ["benchmark", "logic", "family", "status", "time_s", "solved"]


def family_of(bench: str, root: str) -> str:
    return Path(bench).relative_to(root).parts[0]


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines))


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_blocks(benches: list[str], block_size: int) -> list[list[str]]:
    """Partition benchmarks into fixed-size blocks (in discovery order)."""
    blocks: list[list[str]] = []
    for i in range(0, len(benches), block_size):
        block = benches[i:i + block_size]
        if blocks and len(block) < block_size // 2:
            blocks[-1].extend(block)
        else:
            blocks.append(block)
    return blocks


def build_tasks(
    all_blocks: list[tuple[str, list[str]]], blocks_dir: Path, base_seed: int,
    c_uct_choices: list[float],
) -> list[dict]:
    """Assign MCTS hyperparameters to blocks."""
    tasks = []
    for b, (logic, _) in enumerate(all_blocks):
        tasks.append({
            "task_id": b,
            "block": str(blocks_dir / f"block-{b:03d}.txt"),
            "logic": logic,
            "seed": base_seed * 100_000 + b,
            "c_uct": random.choice(c_uct_choices),
        })
    return tasks


def cmd_prepare(args):
    seed_everything(args.seed)

    all_blocks: list[tuple[str, list[str]]] = []  # (logic, benches)

    for logic in args.logics:
        logic_dir = args.smtlib_root / logic
        if not logic_dir.exists():
            log.warning(f"Logic directory not found, skipping: {logic_dir}")
            continue
        benches = create_benchmark_list([str(logic_dir)])
        allowed = set(args.benchmarks)
        benches = [b for b in benches if family_of(b, str(logic_dir)) in allowed]
        if args.max_per_family:
            # cap dominant families with a seeded sample; file order is kept, so blocks stay family-local
            by_family: dict[str, list[str]] = defaultdict(list)
            for b in benches:
                by_family[family_of(b, str(logic_dir))].append(b)
            keep: set[str] = set()
            for family in sorted(by_family):
                members = by_family[family]
                if len(members) > args.max_per_family:
                    log.info(f"{logic}/{family}: sampling {args.max_per_family} of {len(members)}")
                    members = random.sample(members, args.max_per_family)
                keep.update(members)
            benches = [b for b in benches if b in keep]
        log.info(f"{logic}: {len(benches)} benchmarks")
        blocks = build_blocks(benches, args.block_size)
        log.info(f"  {len(blocks)} blocks of ~{args.block_size}")
        all_blocks.extend((logic, block) for block in blocks)

    if not all_blocks:
        log.error("No benchmarks found — check --smtlib-root and --logics")
        return

    tasks = build_tasks(all_blocks, args.blocks_dir, args.seed, args.c_uct)

    if args.blocks_dir.exists():
        for old in args.blocks_dir.glob("block-*.txt"):
            old.unlink()
    for i, (_, block) in enumerate(all_blocks):
        write_lines(args.blocks_dir / f"block-{i:03d}.txt", block)
    write_csv(args.tasks, list(tasks[0]), tasks)

    log.info(f"{len(all_blocks)} blocks, {len(tasks)} tasks written to {args.tasks}")
    log.info(f"Submit with: sbatch --array=0-{len(tasks) - 1} scripts/generate_data.sh stage1")


def load_task(args: argparse.Namespace) -> dict | None:
    """Resolve task from --task-id. Returns None if task_id is past end of table."""
    rows = read_csv(args.tasks)
    if args.task_id >= len(rows):
        return None
    row = rows[args.task_id]
    assert int(row["task_id"]) == args.task_id
    return {"block": Path(row["block"]), "logic": row["logic"], "seed": int(row["seed"]),
            "c_uct": float(row["c_uct"])}


def prepare_out_dir(out: Path) -> bool:
    """Return False if a finished run is already there; clear an unfinished one."""
    meta = out / "run.json"
    if meta.exists() and json.loads(meta.read_text()).get("finished"):
        return False
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    return True


def cmd_stage1(args):
    task = load_task(args)
    if task is None:
        log.info(f"Task {args.task_id} is past the end of {args.tasks}, nothing to do")
        return

    out = args.out_root / f"{Path(task['block']).stem}-s{task['seed']}"
    if not prepare_out_dir(out):
        log.info(f"{out} already finished, nothing to do")
        return

    benches = read_lines(task["block"])
    random.seed(task["seed"])
    config = MctsConfig(
        sim_num=args.sims, timeout=args.timeout, c_uct=task["c_uct"],
        random_seed=task["seed"], llm_prior=None,
        param_selector=ParamSelectionConfig(enabled=False),
    )
    run = LinearStrategySearchRun(
        config, benches, task["logic"], args.z3, "par2", out,
        batch_size=args.workers, logic_config=load_logic_config(task["logic"]),
    )
    if not args.debug_trace:
        run.trace_log.setLevel(logging.INFO)

    meta = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in task.items()},
        "benchmarks": len(benches), "sims": args.sims, "timeout": args.timeout,
        "workers": args.workers,
        "z3_version": subprocess.check_output([args.z3, "--version"], text=True).strip(),
        "finished": False,
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2))

    start = time.time()
    run.start()
    elapsed = time.time() - start

    meta.update(finished=True, sims_done=args.sims, distinct_strategies=len(run.res_database),
                elapsed_s=round(elapsed), best_strategy=run.get_best_strat())
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    log.info(f"Done: {len(run.res_database)} distinct strategies x {len(benches)} benchmarks "
             f"in {args.sims} simulations, {elapsed / 3600:.2f}h")


def cmd_baseline(args):
    task = load_task(args)
    if task is None:
        log.info(f"Task {args.task_id} is past the end of {args.tasks}, nothing to do")
        return

    out = args.out_root / f"{Path(task['block']).stem}.csv"
    if out.exists():
        log.info(f"{out} already finished, nothing to do")
        return

    benches = read_lines(task["block"])
    logic_root = str(args.smtlib_root / task["logic"])

    def run(item: tuple[int, str]) -> dict:
        idx, bench = item
        _, status, runtime, _ = SolverRunner(args.z3, bench, args.timeout, run_id=idx).execute()
        status = status if status in STATUSES else "error"
        return {"benchmark": bench, "logic": task["logic"], "family": family_of(bench, logic_root),
                "status": status, "time_s": runtime, "solved": status in ("sat", "unsat")}

    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, enumerate(benches)))

    # write to a temp name first: an existing file marks the block as finished
    tmp = out.with_suffix(".tmp")
    write_csv(tmp, BASELINE_COLUMNS, rows)
    tmp.rename(out)
    log.info(f"Done: plain z3 solved {sum(r['solved'] for r in rows)}/{len(rows)} in {time.time() - start:.0f}s")


def cmd_merge(args):
    rows: list[tuple] = []
    for run_dir in sorted(args.stage1_root.iterdir()):
        run_meta = run_dir / "run.json"
        results = run_dir / "linear_strategy_per_benchmark.csv"
        if not results.exists():
            continue
        logic = json.loads(run_meta.read_text())["logic"] if run_meta.exists() else ""
        smtlib_logic_root = str(args.smtlib_root / logic) if logic else ""
        for r in read_csv(results):
            bench = r["benchmark"]
            family = family_of(bench, smtlib_logic_root) if smtlib_logic_root else ""
            status = r["status"] if r["status"] in STATUSES else "error"
            rows.append((r["strat"], logic, family, bench, status,
                         float(r["time_s"]), status in ("sat", "unsat")))

    # cross-evaluation results fill pairs stage 1 never ran; a pair stage 1 did run keeps its result
    seen = {(r[0], r[3]) for r in rows}
    for root in args.extra_root:
        added = 0
        for path in sorted(Path(root).glob("block-*.csv")):
            for r in read_csv(path):
                if (r["strat"], r["benchmark"]) in seen:
                    continue
                seen.add((r["strat"], r["benchmark"]))
                status = r["status"] if r["status"] in STATUSES else "error"
                rows.append((r["strat"], r["logic"], r["family"], r["benchmark"], status,
                             float(r["time_s"]), status in ("sat", "unsat")))
                added += 1
        log.info(f"{root}: added {added} cross-evaluation results")

    if not rows:
        log.error("No results found")
        return

    args.train.mkdir(parents=True, exist_ok=True)
    with open(args.train / "all.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(LABEL_COLUMNS)
        writer.writerows(rows)

    # --- stats ---
    by_bench: dict[str, list] = defaultdict(list)
    for row in rows:
        by_bench[row[3]].append(row)
    per_bench = [len({r[0] for r in b}) for b in by_bench.values()]

    log.info(f"Rows: {len(rows)}")
    log.info(f"Status: {dict(Counter(r[4] for r in rows))}")
    log.info(f"Distinct strategies: {len({r[0] for r in rows})}, benchmarks: {len(by_bench)}")
    log.info(f"Strategies per benchmark: min {min(per_bench)}, median {statistics.median(per_bench):.0f}, max {max(per_bench)}")
    log.info(f"Benchmarks solved by at least one strategy: {sum(any(r[6] for r in b) for b in by_bench.values())}")

    log.info("Solve rate by family:")
    by_fam: dict[str, list] = defaultdict(list)
    for r in rows:
        by_fam[r[2] or "?"].append(r[6])
    for fam in sorted(by_fam):
        log.info(f"  {fam:40s} {statistics.mean(by_fam[fam]):.3f}  ({len(by_fam[fam])} rows)")

    log.info(f"Wrote {args.train / 'all.csv'}")


def _par2(time_s: float, solved: bool, timeout: float) -> float:
    return time_s if solved else 2 * timeout


def cmd_stats(args):
    all_csv = args.train / "all.csv"
    baseline_files = sorted(args.baseline_root.glob("block-*.csv"))
    if not all_csv.exists() or not baseline_files:
        log.error(f"Need {all_csv} (merge) and {args.baseline_root}/block-*.csv (baseline)")
        return

    # z3alpha: stream all.csv, keep the best solved time and the answers per benchmark
    family: dict[str, str] = {}
    best: dict[str, float] = {}
    answers: dict[str, set[str]] = defaultdict(set)
    strategies: dict[str, set[str]] = defaultdict(set)
    statuses: dict[str, Counter] = defaultdict(Counter)
    with open(all_csv, newline="") as f:
        for r in csv.DictReader(f):
            bench, fam = r["benchmark"], r["family"]
            family[bench] = fam
            strategies[fam].add(r["strat"])
            statuses[fam][r["status"]] += 1
            if r["solved"] == "True":
                answers[bench].add(r["status"])
                best[bench] = min(best.get(bench, math.inf), float(r["time_s"]))

    in_all = set(family)
    raw = {r["benchmark"]: r for path in baseline_files for r in read_csv(path)}
    for bench, r in raw.items():
        family.setdefault(bench, r["family"])

    by_family: dict[str, list[str]] = defaultdict(list)
    for bench, fam in family.items():
        by_family[fam].append(bench)

    def summarize(name: str, benches: list[str], fams: list[str]) -> dict:
        n = len(benches)
        raw_solved = {b for b in benches if b in raw and raw[b]["solved"] == "True"}
        vbs_solved = {b for b in benches if b in best}
        raw_time = lambda b: float(raw[b]["time_s"]) if b in raw else args.timeout
        conflicts = sum(
            len(answers[b] | ({raw[b]["status"]} if b in raw_solved else set())) > 1 for b in benches
        )
        status_mix = sum((statuses[f] for f in fams), Counter())
        return {
            "family": name,
            "benchmarks": n,
            "missing_z3alpha": sum(b not in in_all for b in benches),
            "missing_raw": sum(b not in raw for b in benches),
            "vbs_sr": round(len(vbs_solved) / n, 3),
            "vbs_par2": round(sum(best.get(b, 2 * args.timeout) for b in benches) / n, 3),
            "raw_sr": round(len(raw_solved) / n, 3),
            "raw_par2": round(sum(_par2(raw_time(b), b in raw_solved, args.timeout) for b in benches) / n, 3),
            "only_z3alpha": len(vbs_solved - raw_solved),
            "only_raw": len(raw_solved - vbs_solved),
            "answer_conflicts": conflicts,
            "strategies": len(set().union(*(strategies[f] for f in fams))),
            "median_best_s": round(statistics.median([best[b] for b in vbs_solved]), 3) if vbs_solved else "",
            **{f"rows_{s}": status_mix[s] for s in sorted(STATUSES)},
        }

    rows = [summarize(fam, by_family[fam], [fam]) for fam in sorted(by_family, key=lambda k: -len(by_family[k]))]
    rows.append(summarize("OVERALL", list(family), list(by_family)))
    out = args.out or args.train / "stats.csv"
    write_csv(out, list(rows[0]), rows)

    head = f"{'family':45} {'n':>6} {'VBS SR':>7} {'VBS P2':>7} {'z3 SR':>7} {'z3 P2':>7} {'+z3a':>5} {'+z3':>5} {'strats':>6}"
    log.info(head)
    for r in rows:
        log.info(f"{r['family']:45} {r['benchmarks']:6} {r['vbs_sr']:7.3f} {r['vbs_par2']:7.2f} {r['raw_sr']:7.3f} "
                 f"{r['raw_par2']:7.2f} {r['only_z3alpha']:5} {r['only_raw']:5} {r['strategies']:6}")
    conflicts = rows[-1]["answer_conflicts"]
    if conflicts:
        log.warning(f"{conflicts} benchmarks got both sat and unsat answers: solver bug or wrong strategy")
    log.info(f"Wrote {out}")


def cmd_split(args):
    all_csv = args.train / "all.csv"
    if not all_csv.exists():
        log.error(f"all.csv not found at {all_csv} — run merge first")
        return

    logic_families: dict[str, set[str]] = defaultdict(set)
    for r in read_csv(all_csv):
        logic_families[r["logic"]].add(r["family"])

    if not logic_families:
        log.error("No logic/family pairs found in all.csv")
        return

    seed_everything(args.seed)
    excluded: list[str] = []

    for logic, families in sorted(logic_families.items()):
        logic_dir = args.smtlib_root / logic
        if not logic_dir.exists():
            log.warning(f"Logic directory not found, skipping: {logic_dir}")
            continue
        benches = create_benchmark_list([str(logic_dir)])
        by_family: dict[str, list[str]] = defaultdict(list)
        for b in benches:
            family = family_of(b, str(logic_dir))
            if family in families:
                by_family[family].append(b)
        # Draw per family so small families still get test benchmarks.
        for family in sorted(by_family):
            members = by_family[family]
            k = max(1, round(len(members) * args.test_fraction))
            excluded.extend(random.sample(members, k))
            log.info(f"{logic}/{family}: {k} of {len(members)} held out")

    if not excluded:
        log.error("No benchmarks found — check --smtlib-root and --train")
        return

    write_lines(args.out, sorted(excluded))
    log.info(f"{len(excluded)} excluded benchmarks written to {args.out}")


def cmd_crosseval_plan(args):
    res = Results.from_csv(args.train / "all.csv", args.timeout)
    excluded = set(read_lines(args.excluded))
    train = [b for b in res.benchmarks() if b not in excluded]
    test = [b for b in res.benchmarks() if b in excluded]
    tol = Tolerance(args.tolerance, args.tolerance_s)

    # the set is chosen on training benchmarks only: strategies run on all of them, then the
    # most frequent canonical labels (near-best strategy, ties broken by how often it is near-best)
    universal = res.universal(train)
    scores = res.strategy_scores(train, tol)
    canon = Counter(res.canonical(b, tol, scores) for b in train if res.near_best(b, tol))
    extra = [s for s, _ in canon.most_common() if s not in universal][:max(0, args.set_size - len(universal))]
    if len(universal) > args.set_size:
        log.warning(f"{len(universal)} strategies were run on every training benchmark, more than --set-size "
                    f"{args.set_size}: keeping the {args.set_size} best by how often they are near-best")
        universal = sorted(universal, key=lambda s: (-scores[s], s))[:args.set_size]
    strategies = universal + extra
    if not strategies:
        log.error("No strategy to put in the set: none was run on every training benchmark and none is near-best")
        return
    write_lines(args.out_set, strategies)

    sr, p2, _ = res.score(res.vbs(test, strategies))
    vsr, vp2, _ = res.score(res.vbs(test))
    log.info(f"{len(strategies)} strategies ({len(universal)} run on every training benchmark, "
             f"{len(extra)} most frequent canonical labels) written to {args.out_set}")
    log.info(f"Held-out oracle over the set: SR {sr:.3f}, Par2 {p2:.2f} (oracle over everything: SR {vsr:.3f}, Par2 {vp2:.2f})")

    # one pairs file per block of the stage-1 task table; benchmarks not in all.csv are skipped
    if args.pairs_dir.exists():
        for old in args.pairs_dir.glob("pairs-*.csv"):
            old.unlink()
    total = 0
    for task in read_csv(args.tasks):
        pairs = [{"benchmark": b, "strat": s, "logic": res.logic[b], "family": res.family[b]}
                 for b in read_lines(task["block"]) if b in res
                 for s in strategies if res.lookup(b, s) is None]
        if pairs:
            write_csv(args.pairs_dir / f"pairs-{int(task['task_id']):03d}.csv",
                      ["benchmark", "strat", "logic", "family"], pairs)
        total += len(pairs)
    log.info(f"{total} missing (benchmark, strategy) pairs written to {args.pairs_dir}")


def cmd_rerun_plan(args):
    res = Results.from_csv(args.data, args.timeout)
    benches = [b for b in read_lines(args.benchmarks) if b in res]
    strategies = read_lines(args.strategy_set)
    pairs = [{"benchmark": b, "strat": s, "logic": res.logic[b], "family": res.family[b]}
             for b in benches for s in strategies]
    random.Random(args.seed).shuffle(pairs)  # spread slow benchmarks over the chunks
    if args.pairs_dir.exists():
        for old in args.pairs_dir.glob("pairs-*.csv"):
            old.unlink()
    args.pairs_dir.mkdir(parents=True, exist_ok=True)
    n = math.ceil(len(pairs) / args.chunk)
    for i in range(n):
        write_csv(args.pairs_dir / f"pairs-{i:03d}.csv", ["benchmark", "strat", "logic", "family"],
                  pairs[i * args.chunk:(i + 1) * args.chunk])
    log.info(f"{len(pairs)} pairs ({len(benches)} benchmarks x {len(strategies)} strategies) in {n} chunks "
             f"written to {args.pairs_dir}: run them with crosseval --array=0-{n - 1}")


def cmd_crosseval(args):
    pairs_file = args.pairs_dir / f"pairs-{args.task_id:03d}.csv"
    out = args.out_root / f"block-{args.task_id:03d}.csv"
    if not pairs_file.exists():
        log.info(f"No missing pairs for task {args.task_id}, nothing to do")
        return
    # the output only counts as finished for the pairs it holds: a replan with another set adds pairs
    done = read_csv(out) if out.exists() else []
    have = {(r["benchmark"], r["strat"]) for r in done}
    pairs = [p for p in read_csv(pairs_file) if (p["benchmark"], p["strat"]) not in have]
    if not pairs:
        log.info(f"{out} already has all {len(have)} pairs, nothing to do")
        return
    # cap each z3's memory: a run over it ends as an error (unsolved) instead of the job being OOM-killed
    extra = [f"memory_max_size={args.memory_mb}"] if args.memory_mb else []

    def run(item: tuple[int, dict]) -> dict:
        idx, p = item
        _, status, runtime, _ = SolverRunner(args.z3, p["benchmark"], args.timeout, run_id=idx,
                                             z3_strategy=p["strat"], z3_extra_params=extra).execute()
        status = status if status in STATUSES else "error"
        return {**p, "status": status, "time_s": runtime, "solved": status in ("sat", "unsat")}

    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, enumerate(pairs)))

    # write to a temp name first: an existing file marks the block as finished
    tmp = out.with_suffix(".tmp")
    write_csv(tmp, LABEL_COLUMNS, done + rows)
    tmp.rename(out)
    errors = sum(r["status"] == "error" for r in rows)
    log.info(f"Done: {len(rows)} runs, {sum(r['solved'] for r in rows)} solved, {errors} errors, "
             f"{time.time() - start:.0f}s")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    # --- prepare ---
    p = sub.add_parser("prepare", help="Discover benchmarks, partition into blocks, write task table")
    p.add_argument("--smtlib-root", type=Path, default=Path("smtlib/non-incremental"),
                    help="root directory containing one subdirectory per logic (e.g. smtlib/non-incremental/)")
    p.add_argument("--logics", nargs="+", required=True,
                    help="logic names to process (subdirectories of --smtlib-root)")
    p.add_argument("--benchmarks", nargs="+", required=True,
                    help="benchmark families to include (e.g. leipzig AproVE)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--block-size", type=int, default=40)
    p.add_argument("--max-per-family", type=int, default=0,
                    help="keep at most this many benchmarks of a family (seeded sample); 0 = all")
    p.add_argument("--c-uct", type=float, nargs="+", default=[0.5, 1, 2, 4])
    p.add_argument("--blocks-dir", type=Path, default=Path("data/blocks"))
    p.add_argument("--tasks", type=Path, default=Path("data/stage1_tasks.csv"))

    # --- stage1 ---
    p = sub.add_parser("stage1", help="Run one MCTS search per task")
    p.add_argument("--tasks", type=Path, default=Path("data/stage1_tasks.csv"))
    p.add_argument("--task-id", type=int, required=True, help="row of --tasks to run")
    p.add_argument("--sims", type=int, default=300)
    p.add_argument("--timeout", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--z3", default="z3")
    p.add_argument("--out-root", type=Path, default=Path("experiments/stage1"))
    p.add_argument("--debug-trace", action="store_true", help="keep z3alpha's per-step DEBUG trace")

    # --- baseline ---
    p = sub.add_parser("baseline", help="Run plain z3 on one block of the task table")
    p.add_argument("--tasks", type=Path, default=Path("data/stage1_tasks.csv"))
    p.add_argument("--task-id", type=int, required=True, help="row of --tasks to run")
    p.add_argument("--smtlib-root", type=Path, default=Path("smtlib/non-incremental"))
    p.add_argument("--timeout", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--z3", default="z3")
    p.add_argument("--out-root", type=Path, default=Path("experiments/baseline"))

    # --- merge ---
    p = sub.add_parser("merge", help="Merge stage-1 results, enrich with logic/family, write training CSVs")
    p.add_argument("--smtlib-root", type=Path, default=Path("smtlib/non-incremental"),
                    help="same --smtlib-root used in prepare (needed to derive family from benchmark paths)")
    p.add_argument("--stage1-root", type=Path, default=Path("experiments/stage1"))
    p.add_argument("--extra-root", type=Path, nargs="*", default=[],
                    help="crosseval output directories whose block-*.csv rows are added")
    p.add_argument("--train", type=Path, default=Path("experiments/train"))

    # --- stats ---
    p = sub.add_parser("stats", help="Per-family z3alpha VBS vs plain z3 statistics")
    p.add_argument("--train", type=Path, default=Path("experiments/train"),
                    help="directory containing all.csv produced by merge")
    p.add_argument("--baseline-root", type=Path, default=Path("experiments/baseline"))
    p.add_argument("--timeout", type=int, default=10)
    p.add_argument("--out", type=Path, default=None, help="default: <train>/stats.csv")

    # --- split ---
    p = sub.add_parser("split", help="Draw held-out test benchmarks, write them to an exclusion list")
    p.add_argument("--smtlib-root", type=Path, default=Path("smtlib/non-incremental"),
                    help="same --smtlib-root used in prepare, so paths match the benchmark column of all.csv")
    p.add_argument("--train", type=Path, default=Path("experiments/train"),
                    help="directory containing all.csv produced by merge")
    p.add_argument("--test-fraction", type=float, default=0.2,
                    help="fraction held out per logic/family (at least one benchmark each)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("data/excluded.txt"))

    # --- crosseval-plan ---
    p = sub.add_parser("crosseval-plan", help="Pick the strategy set and list the pairs still to run")
    p.add_argument("--train", type=Path, default=Path("experiments/train-nra"),
                    help="directory containing all.csv produced by merge")
    p.add_argument("--excluded", type=Path, default=Path("data/excluded-nra.txt"),
                    help="held-out benchmarks: never used to choose the set")
    p.add_argument("--tasks", type=Path, default=Path("data/stage1_tasks_nra.csv"),
                    help="stage-1 task table: one pairs file per block")
    p.add_argument("--set-size", type=int, default=40)
    p.add_argument("--tolerance", type=float, default=0.1)
    p.add_argument("--tolerance-s", type=float, default=0.05)
    p.add_argument("--timeout", type=int, default=10)
    p.add_argument("--out-set", type=Path, default=Path("data/strategy-set-nra.txt"))
    p.add_argument("--pairs-dir", type=Path, default=Path("data/crosseval-nra"))

    # --- rerun-plan ---
    p = sub.add_parser("rerun-plan", help="List benchmark x strategy-set pairs to run again, in chunks")
    p.add_argument("--data", type=Path, default=Path("experiments/train-nra-x/all.csv"))
    p.add_argument("--benchmarks", type=Path, default=Path("data/excluded-nra.txt"))
    p.add_argument("--strategy-set", type=Path, default=Path("data/strategy-set-nra.txt"))
    p.add_argument("--pairs-dir", type=Path, default=Path("data/rerun-nra"))
    p.add_argument("--chunk", type=int, default=1600, help="pairs per array task")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout", type=int, default=10)

    # --- crosseval ---
    p = sub.add_parser("crosseval", help="Run one block's missing (benchmark, strategy) pairs")
    p.add_argument("--task-id", type=int, required=True, help="block number (stage-1 task id)")
    p.add_argument("--pairs-dir", type=Path, default=Path("data/crosseval-nra"))
    p.add_argument("--out-root", type=Path, default=Path("experiments/crosseval-nra"))
    p.add_argument("--timeout", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--memory-mb", type=int, default=4096, help="per-z3 memory cap; 0 = none")
    p.add_argument("--z3", default="z3")

    return parser


def main():
    args = build_parser().parse_args()
    setup_logging()
    {"prepare": cmd_prepare, "stage1": cmd_stage1, "baseline": cmd_baseline,
     "merge": cmd_merge, "stats": cmd_stats, "split": cmd_split,
     "crosseval-plan": cmd_crosseval_plan, "crosseval": cmd_crosseval,
     "rerun-plan": cmd_rerun_plan}[args.command](args)


if __name__ == "__main__":
    main()
