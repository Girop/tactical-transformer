from __future__ import annotations

import csv
import json
import logging
import sqlite3
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from pydantic.dataclasses import dataclass
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader import Benchmark, Status
from graph_cache import cache_path
from labels import Results
from tactics import CATALOG
from transformer import TacticGenerator
from utils import ExperimentConfig, ModelConfig
from z3alpha.evaluator import SolverRunner

log = logging.getLogger(__name__)


def par2(time_s: float, solved: bool, timeout: float) -> float:
    return time_s if solved else timeout * 2


@dataclass(frozen=True)
class LogicStats:
    logic: str
    model_sr: float
    baseline_sr: float
    raw_sr: float
    model_par2: float
    baseline_par2: float
    raw_par2: float
    n: int

    @classmethod
    def from_benchmarks(cls, model_benchmarks: list[Benchmark], base_benchmarks: list[Benchmark], raw_benchmarks: list[Benchmark], logic: str, timeout: float) -> LogicStats:
        def sr_par2(benchmarks: list[Benchmark]):
            n = max(len(benchmarks), 1)
            return sum(b.solved for b in benchmarks) / n, sum(par2(b.time_s, b.solved, timeout) for b in benchmarks) / n
        m_sr, m_p2 = sr_par2(model_benchmarks)
        b_sr, b_p2 = sr_par2(base_benchmarks)
        r_sr, r_p2 = sr_par2(raw_benchmarks)
        return cls(logic=logic, model_sr=m_sr, baseline_sr=b_sr, raw_sr=r_sr, model_par2=m_p2, baseline_par2=b_p2, raw_par2=r_p2, n=len(model_benchmarks))


@dataclass(frozen=True)
class TestResults:
    overall: LogicStats
    per_logic: list[LogicStats]

    @staticmethod
    def __by_logic(benchmarks: list[Benchmark]):
        out: dict[str, list[Benchmark]] = defaultdict(list)
        for b in benchmarks:
            out[b.logic].append(b)
        return out


    @classmethod
    def from_benchmarks(cls, model_results: list[Benchmark], baseline: list[Benchmark], raw: list[Benchmark], timeout: float = 10.0) -> TestResults:
        overall = LogicStats.from_benchmarks(model_results, baseline, raw, "Overall", timeout)

        model_by_logic = cls.__by_logic(model_results)
        baseline_by_logic = cls.__by_logic(baseline)
        raw_by_logic = cls.__by_logic(raw)

        per_logic = [
            LogicStats.from_benchmarks(model_by_logic[logic], baseline_by_logic[logic], raw_by_logic[logic], logic, timeout)
            for logic in sorted(set(model_by_logic) | set(baseline_by_logic) | set(raw_by_logic))
        ]
        return cls(overall=overall, per_logic=per_logic)

    def display(self):
        rows = [self.overall, *self.per_logic]
        w = max((len(r.logic) for r in rows), default=10) + 2

        sr_header = f"  {'':>{w}} {'Model SR':>9} {'Base SR':>9} {'Raw SR':>9}  {'n':>4}"
        sep = "─" * len(sr_header)
        log.info(f"\nSolve Rate\n{sep}")
        log.info(sr_header)
        log.info(sep)
        for r in rows:
            log.info(f"  {r.logic:>{w}} {r.model_sr:>9.2f} {r.baseline_sr:>9.2f} {r.raw_sr:>9.2f}  {r.n:>4}")
        log.info(sep)

        p2_header = f"  {'':>{w}} {'Model P2':>9} {'Base P2':>9} {'Raw P2':>9}  {'n':>4}"
        sep = "─" * len(p2_header)
        log.info(f"\nPAR2\n{sep}")
        log.info(p2_header)
        log.info(sep)
        for r in rows:
            log.info(f"  {r.logic:>{w}} {r.model_par2:>9.2f} {r.baseline_par2:>9.2f} {r.raw_par2:>9.2f}  {r.n:>4}")
        log.info(sep)


    def to_json(self, path: Path, model: ModelConfig, experiment: ExperimentConfig):
        data = {
            "model": str(model),
            "experiment": str(experiment),
            "overall": asdict(self.overall),
            "per_logic": [asdict(r) for r in self.per_logic],
        }
        path.write_text(json.dumps(data, indent=2))


def generate_strategies(model: TacticGenerator, data: DataLoader) -> list[tuple[Path, str]]:
    device = model.device
    strats = []
    for smt, _, bench in tqdm(data, desc="Generating"):
        ids = model.generate(smt.to(device)).tolist()
        strats.extend((b.benchmark, CATALOG.tactics_to_text(id_)) for b, id_ in zip(bench, ids))
    return strats


def run_solver_on_benchmarks(benchmarks: list[tuple[Path, str | None]], z3path: Path | str, timeout=10.0, cache: Path | None = None) -> list[Benchmark]:
    """
        Cache by: (benchmark, strategy, timeout), values: (status, runtime)
        strategy=None means raw z3, no tactic override.
    """
    with sqlite3.connect(cache or cache_path(), timeout=30) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, status TEXT, runtime REAL)")
        conn.execute("PRAGMA journal_mode=WAL")

        results = []
        for idx, (bench_path, strategy) in enumerate(tqdm(benchmarks, desc="Testing")):
            key = f"{bench_path}|{strategy}|{timeout}"
            row = conn.execute("SELECT status, runtime FROM cache WHERE key = ?", (key,)).fetchone()
            if row:
                status, runtime = row
            else:
                _, status, runtime, _ = SolverRunner(
                    z3path,
                    str(bench_path),
                    timeout,
                    run_id=idx,
                    z3_strategy=strategy
                ).execute()
                conn.execute("INSERT OR IGNORE INTO cache VALUES (?, ?, ?)", (key, status, runtime))
                conn.commit()
            results.append(Benchmark(strategy or "", bench_path, Status[status], float(runtime), status in ("sat", "unsat")))
    return results


def run_raw_baseline(benchmarks: list[Benchmark], z3path: Path | str, timeout: float = 10.0) -> list[Benchmark]:
    """Plain z3 on each benchmark, no tactic strategy chosen."""
    return run_solver_on_benchmarks([(b.benchmark, None) for b in benchmarks], z3path, timeout)


def run_test(model: TacticGenerator, test: DataLoader, z3path: Path | str, timeout: float = 10.0
             ) -> tuple[TestResults, list[tuple[Path, str]], list[Benchmark], list[Benchmark], list[Benchmark]]:
    """-> (totals, model's (benchmark, strategy), model results, VBS labels, plain z3 results), all in test order."""
    baseline = test.dataset.bench_data
    assert len(baseline) == len(set(b.benchmark for b in baseline))
    strat_bench = generate_strategies(model, test)
    model_results = run_solver_on_benchmarks(strat_bench, z3path, timeout)
    raw_results = run_raw_baseline(baseline, z3path, timeout)
    totals = TestResults.from_benchmarks(model_results, baseline, raw_results, timeout)
    return totals, strat_bench, model_results, baseline, raw_results


PREDICTION_COLUMNS = [
    "benchmark", "family", "strategy", "status", "time_s", "solved", "par2", "in_set", "in_table", "table_par2",
    "set_best_strategy", "set_best_par2", "vbs_strategy", "vbs_par2", "raw_status", "raw_time_s", "raw_par2",
]


def prediction_rows(strat_bench, model_results, baseline, raw_results, timeout: float,
                    results: Results | None = None, strategy_set: list[str] | None = None) -> list[dict]:
    """One row per test benchmark: the model's strategy and its z3 result next to the set's best, the VBS
    and plain z3. Columns that need the results table or the strategy set stay empty without them."""
    in_set = set(strategy_set or [])
    rows = []
    for (bench, strat), m, v, r in zip(strat_bench, model_results, baseline, raw_results):
        assert m.benchmark == v.benchmark == r.benchmark == bench
        b = str(bench)
        row = {
            "benchmark": b, "family": results.family.get(b, "") if results else "", "strategy": strat,
            "status": m.status.name, "time_s": round(m.time_s, 4), "solved": m.solved,
            "par2": round(par2(m.time_s, m.solved, timeout), 4),
            "in_set": (strat in in_set) if strategy_set else "",
            "vbs_strategy": v.strat, "vbs_par2": round(par2(v.time_s, v.solved, timeout), 4),
            "raw_status": r.status.name, "raw_time_s": round(r.time_s, 4),
            "raw_par2": round(par2(r.time_s, r.solved, timeout), 4),
            "in_table": "", "table_par2": "", "set_best_strategy": "", "set_best_par2": "",
        }
        if results is not None and b in results:
            seen = results.lookup(b, strat)
            row["in_table"] = seen is not None
            row["table_par2"] = round(results.p2(b, strat), 4) if seen else ""
            if strategy_set:
                best = results.vbs([b], strategy_set)[b]
                row["set_best_strategy"] = best
                row["set_best_par2"] = round(results.p2(b, best), 4)
        rows.append(row)
    return rows


def test(model: TacticGenerator, test: DataLoader, z3: Path, model_config, experiment,
         results: Results | None = None, strategy_set: list[str] | None = None, timeout: float = 10.0):
    totals, strat_bench, model_results, baseline, raw_results = run_test(model, test, z3, timeout)
    totals.display()
    out_dir = Path("experiments")
    out_dir.mkdir(exist_ok=True)
    totals.to_json(out_dir / f"{experiment.name}-out.json", model_config, experiment)

    rows = prediction_rows(strat_bench, model_results, baseline, raw_results, timeout, results, strategy_set)
    path = out_dir / f"{experiment.name}-predictions.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    log.info(f"Wrote {len(rows)} per-benchmark predictions to {path}")
