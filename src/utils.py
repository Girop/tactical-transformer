from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
from pydantic import TypeAdapter
from pydantic.dataclasses import dataclass

from tactics import CATALOG


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.elapsed = time.perf_counter() - self.start
        return False

    @property
    def ms_elasped(self) -> float:
        return round(self.elapsed / 1000, 3)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    epochs: int
    train_size: int
    test_size: int
    lr: float
    seed: int
    decay: float
    train_logics: list[str]
    test_logics: list[str]
    loss: str
    max_nodes: int = 1024  # SMT term-DAG nodes kept per file
    architecture: str = "enc-dec"  # "enc-dec" | "dec" | "llm-lora"
    label_smoothing: float = 0.0
    scheduler: str = "cosine"
    warmup_steps: int = 0
    pretrained_model_name: str = "Qwen/Qwen2.5-0.5B"  # llm-lora only
    label_selection: str = "fastest"  # "fastest" | "canonical" (near-best strategy most often near-best overall)
    label_tolerance: float = 0.1      # canonical: near-best = within this fraction of the best Par2 ...
    label_tolerance_s: float = 0.05   # ... or within this many seconds of it
    select_by: str = "loss"           # checkpoint by validation "loss" or by validation "par2" (looked up, no z3 runs)
    batch_size: int = 16
    strategy_set: str | None = None   # file, one strategy per line, run on every benchmark (expected_par2 loss)
    risk_temperature: float = 1.0     # expected_par2: softmax temperature over the set
    risk_ce_weight: float = 0.1       # expected_par2: weight of the best strategy's cross-entropy
    soft_temperature: float = 0.5     # soft_ce: seconds of Par2 regret that cut a strategy's target weight by e
    decode: str = "free"              # "free" greedy decoding, or "set": only strategies in strategy_set
    graph_features: bool = False      # enc-dec: add the hand-made whole-graph features (graph_features.py) as input
    probe_features: str | None = None  # enc-dec: directory of probe.py output, its vectors as input (with graph_features: both)
    # model size; None keeps the ModelConfig default
    layers: int | None = None
    model_dimension: int | None = None
    feedforward: int | None = None
    attention_heads: int | None = None
    gnn_layers: int | None = None
    gnn_dimension: int | None = None

    def model_overrides(self) -> dict:
        names = ("layers", "model_dimension", "feedforward", "attention_heads", "gnn_layers", "gnn_dimension")
        return {n: getattr(self, n) for n in names if getattr(self, n) is not None}

    @classmethod
    def from_json(cls, config_path: Path) -> ExperimentConfig:
        assert config_path.is_file(), "Experiment config file required"
        return TypeAdapter(cls).validate_json(config_path.read_text())


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    model_dimension: int
    max_strat_len: int
    attention_heads: int
    layers: int
    feedforward: int
    architecture: str = "enc-dec"  # "enc-dec" | "dec" | "llm-lora"
    pretrained_model_name: str = "Qwen/Qwen2.5-0.5B"  # llm-lora only
    max_nodes: int = 1024        # SMT term-DAG nodes kept per file
    gnn_dimension: int = 256
    gnn_layers: int = 6
    src_prefix_tokens: int = 8   # dec / llm-lora: graph summary tokens prepended to the tactics
    graph_features: int = 0      # enc-dec: size of the feature vector given as one extra memory token; 0 = off
    hand_features: bool = False  # the feature vector holds the hand-made graph features (graph_features.py)
    probe_features: str | None = None  # ... and/or the probe vectors from this directory (probe.py)

    @classmethod
    def default(cls, architecture: str, **overrides):
        values = dict(
            vocab_size=CATALOG.vocab_size(),
            model_dimension=512,
            max_strat_len=101,
            attention_heads=8,
            layers=12,
            feedforward=1028,
            architecture=architecture,
        )
        return cls(**(values | overrides))

