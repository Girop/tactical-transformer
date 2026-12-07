import logging
import warnings
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from random import shuffle

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from gnn import GraphBatch
from graph_features import features
from probe import load_probe_features
from graph_cache import GraphCache
from smt_graph import SmtGraph
from tactics import CATALOG
from transformer import ModelConfig, SpecialTacticsTokens
from labels import Results, Tolerance
from z3alpha.parser import parse_linear_strategy

log = logging.getLogger(__name__)


class Status(Enum):
    sat = auto()
    unsat = auto()
    timeout = auto()
    unknown = auto()
    error = auto()

    def is_solved(self):
        return self in (Status.sat, Status.unsat)


@dataclass
class Benchmark:
    strat: str
    benchmark: Path
    status: Status
    time_s: float
    solved: bool
    family: str = ""
    weight: float = 1.0  # how much the strategy choice matters on this benchmark (regret loss)
    costs: list[float] | None = None  # Par2 of each strategy in the set (expected-Par2 loss)

    @property
    def logic(self) -> str:
        return self.benchmark.parts[2]


def encode_strats(contents: str, max_length: int):
    strats = [
        CATALOG.name_to_id(name) for (name, _params)
        in parse_linear_strategy(contents)
        if name in CATALOG.valid_tactic_names
    ]
    strats = [SpecialTacticsTokens.BOS_ID.value, *strats, SpecialTacticsTokens.EOS_ID.value]
    if len(strats) > max_length:
        warnings.warn(f"Strategy of length {len(strats)} truncated to {max_length}, strategy: {contents}")
        strats = strats[:max_length]
        strats[-1] = SpecialTacticsTokens.EOS_ID.value
    repr = torch.tensor(strats, dtype=torch.long)
    return F.pad(repr, (0, max_length - len(strats)), value=SpecialTacticsTokens.PAD_ID.value)


def fastest_label(results: Results, bench: str) -> Benchmark:
    """The fastest solving strategy; if none solves, the fastest failing one (marked unsolved)."""
    runs = results.runs[bench]
    solved = [(t, s) for s, (ok, t) in runs.items() if ok]
    # min over (time, csv order): the first of equally fast strategies, as before
    order = {s: i for i, s in enumerate(runs)}
    if solved:
        t, s = min(solved, key=lambda x: (x[0], order[x[1]]))
        return Benchmark(s, Path(bench), Status.sat, t, True, results.family.get(bench, ""))
    if not runs:
        return Benchmark("", Path(bench), Status.timeout, results.timeout, False, results.family.get(bench, ""))
    s = min(runs, key=lambda x: (runs[x][1], order[x]))
    return Benchmark(s, Path(bench), Status.timeout, runs[s][1], False, results.family.get(bench, ""))


class TacticExample(Dataset):

    def __init__(self, smt_encodings: dict[Path, SmtGraph], benchmarks: list[Benchmark], config: ModelConfig):
        self.smt = [smt_encodings[b.benchmark] for b in benchmarks]
        self.strat = [encode_strats(b.strat, config.max_strat_len) for b in benchmarks]
        self.bench_data = benchmarks
        # whole-graph features are computed once here, not per batch (multiplication nesting is a graph walk)
        parts = []
        if config.hand_features:
            parts.append([features(g) for g in self.smt])
        if config.probe_features:
            probe, names = load_probe_features(config.probe_features)
            zero = np.zeros(len(names), dtype=np.float32)
            missing = sum(str(b.benchmark) not in probe for b in benchmarks)
            if missing:
                log.warning(f"{missing} benchmarks have no probe features: zeros")
            parts.append([probe.get(str(b.benchmark), zero) for b in benchmarks])
        self.feats = [np.concatenate(p) for p in zip(*parts)] if parts else [None] * len(self.smt)

    def __len__(self):
        assert len(self.smt) == len(self.strat) == len(self.bench_data)
        return len(self.smt)

    def __getitem__(self, idx):
        return self.smt[idx], self.strat[idx], self.bench_data[idx], self.feats[idx]

    @staticmethod
    def collate_fn(batch: list[tuple]) -> tuple[GraphBatch, torch.Tensor, list[Benchmark]]:
        smts, strats, bench_data, feats = zip(*batch)
        feats = list(feats) if feats[0] is not None else None
        return GraphBatch.from_graphs(list(smts), feats), torch.stack(strats), list(bench_data)


class Data:

    def __init__(self, allcsv: Path, config: ModelConfig, batch_size: int = 16, timeout: float = 10.0,
                 strategy_set: list[str] | None = None):
        assert allcsv.is_file(), 'Expected single all.csv file'
        self.allcsv = allcsv
        self.config = config
        self.batch_size = batch_size
        self.embedder = GraphCache(max_nodes=config.max_nodes)
        self.timeout = timeout
        self.results = Results.from_csv(allcsv, timeout)
        self.strategy_set = strategy_set
        if strategy_set:
            ids = [encode_strats(s, config.max_strat_len) for s in strategy_set]
            texts = [CATALOG.tactics_to_text(i.tolist()) for i in ids]
            lost = [s for s, t in zip(strategy_set, texts) if s != t]
            assert not lost, f"strategies the model cannot write back exactly: {lost}"
            self.set_ids = torch.stack(ids)  # [k, max_strat_len]

    def allowed_next(self) -> dict[tuple[int, ...], list[int]]:
        """Prefix trie of the strategy set, for decoding restricted to it."""
        trie: dict[tuple[int, ...], set[int]] = defaultdict(set)
        pad = SpecialTacticsTokens.PAD_ID.value
        for row in self.set_ids.tolist():
            row = [t for t in row if t != pad]
            for i in range(1, len(row)):
                trie[tuple(row[:i])].add(row[i])
        return {k: sorted(v) for k, v in trie.items()}

    def __pool(self, keep) -> list[str]:
        return [b for b in self.results.benchmarks() if keep(b)]

    def __embed(self, pool: list[Benchmark], needed: int) -> dict[Path, SmtGraph]:
        processed = 0
        embeddings: dict[Path, SmtGraph] = {}
        pbar = tqdm(total=needed, desc="SMT graph encoding")

        while len(embeddings) < needed:
            # ask for roughly the remaining deficit, so the parse pool is not restarted per tiny batch
            chunk = max(self.batch_size, min(needed - len(embeddings), 512))
            batch = pool[processed:processed + chunk]
            if len(batch) == 0:
                break
            batch_emb = self.embedder.embed({b.benchmark for b in batch})
            embeddings.update(batch_emb)
            processed += len(batch)
            pbar.update(len(batch_emb))
        pbar.close()
        return embeddings

    def training_labels(self, benches: list[str], selection: str, tol: Tolerance) -> list[Benchmark]:
        """One label per solved benchmark. ``fastest``: the fastest strategy (as before).
        ``canonical``: among near-best strategies, the one near-best on most of ``benches``.
        Each label carries its choice cost (mean Par2 lost by a strategy run on all of ``benches``)."""
        if selection == "fastest":
            labels = [fastest_label(self.results, b) for b in benches]
            labels = [l for l in labels if l.solved]
        elif selection == "canonical":
            scores = self.results.strategy_scores(benches, tol)
            labels = []
            for b in benches:
                s = self.results.canonical(b, tol, scores)
                if s is not None:
                    ok, t = self.results.lookup(b, s)
                    labels.append(Benchmark(s, Path(b), Status.sat, t, ok, self.results.family.get(b, "")))
        else:
            raise ValueError(f"Unknown label selection: {selection}")

        if self.strategy_set:
            missing = 0
            for l in labels:
                b = str(l.benchmark)
                missing += sum(self.results.lookup(b, s) is None for s in self.strategy_set)
                l.costs = [self.results.p2(b, s) for s in self.strategy_set]
            if missing:
                warnings.warn(f"{missing} (benchmark, strategy) results missing from the set table; counted as unsolved")

        candidates = self.results.candidates(benches)
        costs = [self.results.choice_cost(str(l.benchmark), l.strat, candidates) for l in labels]
        mean = sum(costs) / max(len(costs), 1)
        if not mean:
            # no strategy was run on most benchmarks, so there is nothing to compare a label with
            warnings.warn("No strategies shared across the training benchmarks: every regret weight is 1")
            return labels
        floor = 0.05 * mean  # choices that never matter still teach the model a little
        for l, c in zip(labels, costs):
            l.weight = (c + floor) / (mean + floor)
        return labels

    def train_splits(self, train_size: int, validation: float, excluded: set[str], logics: list[str] = [],
                     label_selection: str = "fastest", tolerance: Tolerance = Tolerance()) -> tuple[DataLoader, DataLoader]:
        benches = self.__pool(lambda b: b not in excluded and (not logics or self.results.logic[b] in logics))
        pool = self.training_labels(benches, label_selection, tolerance)

        shuffle(pool)
        total_needed = int(train_size + train_size * validation)
        embeddings = self.__embed(pool, total_needed)
        pool = [p for p in pool if p.benchmark in embeddings.keys()]
        if len(pool) < total_needed:
            warnings.warn(f"Only {len(pool)}/{total_needed} samples survived graph encoding")

        # one label per benchmark, so splitting the shuffled pool splits by benchmark
        n_val = int(len(pool) * validation / (1 + validation))
        val_benchmarks = pool[:n_val][:int(train_size * validation)]
        train_benchmarks = pool[n_val:][:train_size]
        assert not {str(b.benchmark) for b in train_benchmarks + val_benchmarks} & excluded, "held-out benchmark in training data"

        train_ds = TacticExample(embeddings, train_benchmarks, self.config)
        val_ds = TacticExample(embeddings, val_benchmarks, self.config)

        return (
            DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, pin_memory=True, collate_fn=TacticExample.collate_fn),
            DataLoader(val_ds, batch_size=self.batch_size, shuffle=False, pin_memory=True, collate_fn=TacticExample.collate_fn)
        )

    def test_split(self, size: int, excluded: set[str], logics: list[str] = [], batch_size: int = 16) -> DataLoader:
        """Held-out benchmarks, labelled with their fastest strategy (the VBS reference)."""
        pool = [fastest_label(self.results, b) for b in self.__pool(
            lambda b: b in excluded and (not logics or self.results.logic[b] in logics))]
        shuffle(pool)
        embeddings = self.__embed(pool, size)
        pool = [p for p in pool if p.benchmark in embeddings]
        if len(pool) < size:
            warnings.warn(f"Only {len(pool)}/{size} test samples survived graph encoding")

        dataset = TacticExample(embeddings, pool[:size], self.config)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            pin_memory=True,
            collate_fn=TacticExample.collate_fn
        )
