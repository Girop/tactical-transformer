"""Per-benchmark strategy results from all.csv, and the labels / weights derived from them.

Every strategy the data generation ran on a benchmark is kept, so the quality of any
predicted strategy can be looked up without running z3 again.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

Outcome = tuple[bool, float]  # (solved, time_s)


def par2(solved: bool, time_s: float, timeout: float) -> float:
    return time_s if solved else 2 * timeout


@dataclass(frozen=True)
class Tolerance:
    """A strategy is near-best when its Par2 is within ``rel`` of the best or ``abs_s`` seconds of it."""
    rel: float = 0.1
    abs_s: float = 0.05

    def bound(self, best: float) -> float:
        return max(best * (1 + self.rel), best + self.abs_s)


class Results:
    """benchmark -> {strategy -> (solved, time_s)}, plus family and logic per benchmark."""

    def __init__(self, timeout: float = 10.0):
        self.timeout = timeout
        self.runs: dict[str, dict[str, Outcome]] = defaultdict(dict)
        self.family: dict[str, str] = {}
        self.logic: dict[str, str] = {}

    @classmethod
    def from_csv(cls, path: Path, timeout: float = 10.0) -> Results:
        res = cls(timeout)
        with open(path, newline="") as fp:
            for row in csv.DictReader(fp):
                b = row["benchmark"]
                res.runs[b][row["strat"]] = (row["solved"] == "True", float(row["time_s"]))
                res.family[b] = row.get("family", "")
                res.logic[b] = row.get("logic") or Path(b).parts[2]
        return res

    def __contains__(self, bench) -> bool:
        return str(bench) in self.runs

    def benchmarks(self) -> list[str]:
        return list(self.runs)

    def lookup(self, bench, strat: str) -> Outcome | None:
        """Outcome of a strategy on a benchmark, or None when it was never run there."""
        return self.runs.get(str(bench), {}).get(strat)

    def p2(self, bench, strat: str) -> float:
        """Par2 of a strategy; a strategy never run on the benchmark counts as unsolved."""
        o = self.lookup(bench, strat)
        return par2(*o, self.timeout) if o else 2 * self.timeout

    def best_p2(self, bench) -> float:
        return min((par2(*o, self.timeout) for o in self.runs[str(bench)].values()), default=2 * self.timeout)

    def near_best(self, bench, tol: Tolerance) -> list[str]:
        """Solved strategies within tolerance of the fastest one."""
        runs = self.runs[str(bench)]
        bound = tol.bound(self.best_p2(bench))
        return [s for s, (ok, t) in runs.items() if ok and par2(ok, t, self.timeout) <= bound]

    def universal(self, benches: Iterable[str] | None = None) -> list[str]:
        """Strategies run on every benchmark given (default: all)."""
        benches = list(benches if benches is not None else self.runs)
        counts = Counter(s for b in benches for s in self.runs[b])
        return sorted(s for s, c in counts.items() if c == len(benches))

    def candidates(self, benches: Iterable[str] | None = None, min_share: float = 0.5) -> list[str]:
        """Strategies to compare benchmarks on: those run on every benchmark, or, when there are none
        (each block ran its own search), those run on at least ``min_share`` of them. May be empty."""
        benches = list(benches if benches is not None else self.runs)
        universal = self.universal(benches)
        if universal or not benches:
            return universal
        counts = Counter(s for b in benches for s in self.runs[b])
        return sorted(s for s, c in counts.items() if c >= min_share * len(benches))

    def strategy_scores(self, benches: Iterable[str], tol: Tolerance) -> Counter:
        """How many of the benchmarks each strategy is near-best on: the global tie-break order."""
        score: Counter = Counter()
        for b in benches:
            score.update(self.near_best(b, tol))
        return score

    def canonical(self, bench, tol: Tolerance, scores: Counter) -> str | None:
        """Among the near-best strategies, the one near-best on the most benchmarks
        (ties: the shorter, then alphabetical). None when nothing solves the benchmark."""
        good = self.near_best(bench, tol)
        return min(good, key=lambda s: (-scores[s], len(s), s)) if good else None

    def choice_cost(self, bench, label: str, candidates: list[str]) -> float:
        """Mean Par2 lost by picking one of ``candidates`` instead of ``label``: how much the choice matters."""
        if not candidates:
            return 0.0
        ref = self.p2(bench, label)
        return sum(max(0.0, self.p2(bench, s) - ref) for s in candidates) / len(candidates)

    def sbs(self, benches: Iterable[str], candidates: list[str]) -> str:
        """Single best strategy: lowest total Par2 over the benchmarks."""
        benches = list(benches)
        return min(candidates, key=lambda s: (sum(self.p2(b, s) for b in benches), s))

    def score(self, picks: dict[str, str]) -> tuple[float, float, int]:
        """(SR, Par2, strategies never run on their benchmark) of one strategy per benchmark."""
        n = max(len(picks), 1)
        sr = p = 0.0
        unseen = 0
        for b, s in picks.items():
            o = self.lookup(b, s)
            unseen += o is None
            ok, t = o if o else (False, self.timeout)
            sr += ok
            p += par2(ok, t, self.timeout)
        return sr / n, p / n, unseen

    def vbs(self, benches: Iterable[str], candidates: list[str] | None = None) -> dict[str, str]:
        """Oracle pick per benchmark, over all strategies run there or only ``candidates``."""
        out = {}
        for b in benches:
            pool = candidates if candidates is not None else list(self.runs[b])
            out[b] = min(pool, key=lambda s: (self.p2(b, s), s))
        return out
