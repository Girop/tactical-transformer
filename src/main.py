from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import argparse
import logging
from pathlib import Path
from test import test

import numpy as np
import torch
from torch import nn

from dataloader import Data
from graph_features import FEATURE_DIM
from probe import load_probe_features
from labels import Tolerance
from train import Trainer
from transformer import ModelConfig, build_model
from utils import ExperimentConfig, seed_everything
from z3alpha.config import setup_logging

log = logging.getLogger(__name__)


def get_args() -> argparse.Namespace:
    arg = argparse.ArgumentParser()
    arg.add_argument('--experiment', type=Path, required=True)
    arg.add_argument('--data', type=Path, default=Path("experiments/train/all.csv"))
    arg.add_argument('--excluded', type=Path, default=Path("data/excluded.txt"))
    arg.add_argument('--skip-train', action="store_true")
    arg.add_argument('--z3', type=str, default="z3")
    arg.add_argument('--compile', action="store_true", help="torch.compile the model")
    arg.add_argument('--score-set', type=Path,
                     help="instead of the z3 test: save the model's log-probabilities of every strategy in the set "
                          "for every test benchmark to this .npz (for ensembles; use with --skip-train)")
    return arg.parse_args()


def score_set(model: nn.Module, test_loader, set_ids: torch.Tensor, strategies: list[str], out: Path) -> None:
    """Log-probability of each set strategy, renormalised over the set, per test benchmark."""
    benches, rows = [], []
    with torch.no_grad():
        for smt, _, bench in test_loader:
            logp, _ = model.sequence_logprobs(smt.to(model.device), set_ids.to(model.device))
            rows.append(torch.log_softmax(logp.float(), dim=-1).cpu().numpy())
            benches += [str(b.benchmark) for b in bench]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, benchmarks=np.array(benches), strategies=np.array(strategies), logp=np.concatenate(rows))
    log.info(f"Set scores of {len(benches)} test benchmarks x {len(strategies)} strategies written to {out}")


def load_model(config: ModelConfig, name: str) -> nn.Module:
    model = build_model(config)
    model.load_state_dict(torch.load(f'models/{name}.pt', weights_only=True))
    model.eval()
    return model


def testing_set(excluded: Path) -> set[str]:
    return set(excluded.read_text().splitlines()) if excluded.exists() else set()


def main():
    setup_logging()
    args = get_args()
    experiment = ExperimentConfig.from_json(args.experiment)
    log.info(f"Training model: {experiment.name}")
    seed_everything(experiment.seed)
    model_config = ModelConfig.default(
        architecture=experiment.architecture,
        pretrained_model_name=experiment.pretrained_model_name,
        max_nodes=experiment.max_nodes,
        graph_features=(FEATURE_DIM if experiment.graph_features else 0)
        + (len(load_probe_features(experiment.probe_features)[1]) if experiment.probe_features else 0),
        hand_features=experiment.graph_features,
        probe_features=experiment.probe_features,
        **experiment.model_overrides(),
    )
    excluded = testing_set(args.excluded)
    if not excluded:
        raise SystemExit(f"No held-out benchmarks in {args.excluded}: create it with `python src/generate.py split`")
    log.info("Loading train data...")
    strategy_set = Path(experiment.strategy_set).read_text().split("\n") if experiment.strategy_set else None
    strategy_set = [l for l in strategy_set if l.strip()] if strategy_set else None
    if experiment.decode == "set" and not strategy_set:
        raise SystemExit("decode=set needs strategy_set")
    loader = Data(args.data, model_config, batch_size=experiment.batch_size, strategy_set=strategy_set)
    allowed = loader.allowed_next() if experiment.decode == "set" else None
    train, val = loader.train_splits(
        experiment.train_size, 0.15, excluded, experiment.train_logics,
        label_selection=experiment.label_selection,
        tolerance=Tolerance(experiment.label_tolerance, experiment.label_tolerance_s),
    )
    log.info("Loading test data...")
    test_loader = loader.test_split(experiment.test_size, excluded, experiment.test_logics)
    log.info(f"Loaded samples: {len(train.dataset)} train, {len(val.dataset)} validation, {len(test_loader.dataset)} test")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_config).to(device)
    model.allowed_next = allowed
    if args.compile:
        model = torch.compile(model)
    if not args.skip_train:
        Trainer(model, train, val, experiment, results=loader.results,
                set_ids=loader.set_ids if strategy_set else None).execute()
    model = load_model(model_config, experiment.name).to(device)
    model.allowed_next = allowed
    if args.score_set:
        if not strategy_set:
            raise SystemExit("--score-set needs a strategy_set in the experiment config")
        score_set(model, test_loader, loader.set_ids, strategy_set, args.score_set)
        return
    test(model, test_loader, args.z3, model_config, experiment, results=loader.results, strategy_set=strategy_set)


if __name__ == '__main__':
    main()
