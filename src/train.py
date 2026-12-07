import logging
from math import inf
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from labels import Results
from tactics import CATALOG, SpecialTacticsTokens
from utils import ExperimentConfig

log = logging.getLogger(__name__)


def masked_mean(values: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Mean over the kept rows; 0 (still connected to the graph) when none is kept."""
    if not keep.any():
        return values.sum() * 0.0
    return values[keep].mean()


class Par2Loss(nn.Module):
    def __init__(self, timeout: float, pad_id: int, label_smoothing: float = 0.0):
        super().__init__()
        self.timeout = timeout
        self.pad_id = pad_id
        self.ce = nn.CrossEntropyLoss(ignore_index=pad_id, reduction='none', label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, benchmarks: list) -> torch.Tensor:
        tokens = (targets != self.pad_id).sum(dim=1).clamp(min=1)
        per_sample = self.ce(logits.transpose(1, 2), targets).sum(dim=1) / tokens
        weights = torch.tensor([max(0.0, 1.0 - b.time_s / self.timeout) if b.solved else 0.0 for b in benchmarks], device=logits.device)
        return (per_sample * weights).mean()


class RegretLoss(nn.Module):
    """Cross-entropy weighted per benchmark by how much the strategy choice matters there
    (``Benchmark.weight``, mean 1 over the training set)."""
    def __init__(self, pad_id: int, label_smoothing: float = 0.0):
        super().__init__()
        self.pad_id = pad_id
        self.ce = nn.CrossEntropyLoss(ignore_index=pad_id, reduction='none', label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, benchmarks: list) -> torch.Tensor:
        tokens = (targets != self.pad_id).sum(dim=1).clamp(min=1)
        per_sample = self.ce(logits.transpose(1, 2), targets).sum(dim=1) / tokens
        weights = torch.tensor([b.weight for b in benchmarks], device=logits.device, dtype=per_sample.dtype)
        return (per_sample * weights).mean()


class ExpectedPar2Loss(nn.Module):
    """Minimum-risk training over a strategy set run on every benchmark.

    q = softmax(log p(s | graph) / temperature) over the set; the loss is the expected Par2 regret
    under q, plus ``ce_weight`` x the token-mean cross-entropy of the set's best strategy, which keeps
    the model's probability mass on sequences in the set."""
    def __init__(self, timeout: float, set_ids: torch.Tensor, temperature: float = 1.0, ce_weight: float = 0.1):
        super().__init__()
        self.timeout = timeout
        self.temperature = temperature
        self.ce_weight = ce_weight
        self.register_buffer("set_ids", set_ids)

    def forward(self, model, smt, benchmarks: list) -> torch.Tensor:
        logp, tokens = model.sequence_logprobs(smt, self.set_ids.to(smt.device))  # [B, k], [k]
        costs = torch.tensor([b.costs for b in benchmarks], device=logp.device, dtype=logp.dtype)
        # a benchmark no strategy in the set solves has no best strategy to learn: argmin would
        # just pick the set's first strategy, so such rows are left out
        solvable = costs.min(dim=1).values < 2 * self.timeout
        regret = (costs - costs.min(dim=1, keepdim=True).values) / self.timeout
        risk = (torch.softmax(logp / self.temperature, dim=1) * regret).sum(dim=1)
        best = costs.argmin(dim=1)
        ce = -logp.gather(1, best.unsqueeze(1)).squeeze(1) / tokens[best]
        return masked_mean(risk + self.ce_weight * ce, solvable)


class SoftTargetLoss(nn.Module):
    """Cross-entropy against a soft target over a strategy set run on every benchmark.

    target(s) is proportional to exp(-regret(s) / temperature), regret in seconds of Par2 against the
    benchmark's best strategy in the set: near-ties share the credit, slow or failing strategies get
    almost none. Each strategy's term is its token-mean negative log-likelihood, as in plain CE, so
    probability mass is also pulled into the set."""
    def __init__(self, set_ids: torch.Tensor, temperature: float = 0.5, timeout: float = 10.0):
        super().__init__()
        self.temperature = temperature
        self.timeout = timeout
        self.register_buffer("set_ids", set_ids)

    def forward(self, model, smt, benchmarks: list) -> torch.Tensor:
        logp, tokens = model.sequence_logprobs(smt, self.set_ids.to(smt.device))  # [B, k], [k]
        costs = torch.tensor([b.costs for b in benchmarks], device=logp.device, dtype=logp.dtype)
        regret = costs - costs.min(dim=1, keepdim=True).values
        target = torch.softmax(-regret / self.temperature, dim=1)
        # with nothing in the set solving it, every strategy ties and the target would be uniform
        solvable = costs.min(dim=1).values < 2 * self.timeout
        return masked_mean((target * (-logp / tokens)).sum(dim=1), solvable)


class CELoss(nn.Module):
    def __init__(self, pad_id: int, label_smoothing: float = 0.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, benchmarks: list) -> torch.Tensor:
        return self.ce(logits.transpose(1, 2), targets)


class Trainer:

    def __init__(
        self,
        model: nn.Module,
        train: DataLoader,
        validation: DataLoader,
        config: ExperimentConfig,
        timeout: float = 10.0,
        model_storage: Path = Path("models"),
        results: Results | None = None,
        set_ids: torch.Tensor | None = None,
    ) -> None:
        self.model = model
        self.device = model.device
        self.train = train
        self.validation = validation
        self.config = config
        self.timeout = timeout
        self.model_storage = model_storage
        self.results = results
        self.set_ids = set_ids
        if config.select_by == "par2" and results is None:
            raise ValueError("select_by=par2 needs the results table")
        model_storage.mkdir(exist_ok=True)


    @torch.no_grad()
    def __validation_loss(self, criterion) -> float:
        self.model.eval()
        total = 0
        for smt, strat, bench in self.validation:
            total += self.__loss(criterion, smt, strat, bench)
        return total / max(len(self.validation), 1)

    def __loss(self, criterion, smt, strat, bench) -> torch.Tensor:
        smt, strat = smt.to(self.device), strat.to(self.device)
        if isinstance(criterion, (ExpectedPar2Loss, SoftTargetLoss)):
            return criterion(self.model, smt, bench)
        return criterion(self.model(smt, strat[:, :-1]), strat[:, 1:], bench)


    @torch.no_grad()
    def __validation_decisions(self) -> tuple[float, float, int]:
        """Greedy-decode the validation set and look the strategies up in the results table:
        (SR, Par2, strategies never run on their benchmark, counted as unsolved)."""
        picks = {}
        for smt, _, bench in self.validation:
            ids = self.model.generate(smt.to(self.device)).tolist()
            picks.update((str(b.benchmark), CATALOG.tactics_to_text(i)) for b, i in zip(bench, ids))
        return self.results.score(picks)


    def __criterion(self):
        pad_id, ls = SpecialTacticsTokens.PAD_ID, self.config.label_smoothing
        if self.config.loss == "par2":
            return Par2Loss(self.timeout, pad_id, ls)
        if self.config.loss == "expected_par2":
            if self.set_ids is None:
                raise ValueError("loss expected_par2 needs strategy_set in the experiment config")
            return ExpectedPar2Loss(self.timeout, self.set_ids, self.config.risk_temperature, self.config.risk_ce_weight)
        if self.config.loss == "soft_ce":
            if self.set_ids is None:
                raise ValueError("loss soft_ce needs strategy_set in the experiment config")
            return SoftTargetLoss(self.set_ids, self.config.soft_temperature, self.timeout)
        if self.config.loss == "regret":
            return RegretLoss(pad_id, ls)
        if self.config.loss == "ce":
            return CELoss(pad_id, ls)
        raise ValueError(f"Unknown loss function: {self.config.loss}")


    def __scheduler(self, optimizer):
        total_steps = self.config.epochs * len(self.train)
        warmup_steps = self.config.warmup_steps
        if warmup_steps >= total_steps:
            raise ValueError(f"warmup_steps ({warmup_steps}) must be less than total steps ({total_steps})")

        if self.config.scheduler == "onecycle":
            kwargs = {"pct_start": warmup_steps / total_steps} if warmup_steps > 0 else {}
            return torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=self.config.lr,
                total_steps=total_steps,
                **kwargs,
            )

        if self.config.scheduler != "cosine":
            raise ValueError(f"Unknown scheduler: {self.config.scheduler}")

        main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_steps - warmup_steps,
        )
        if warmup_steps == 0:
            return main_scheduler

        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1e-3,
            total_iters=warmup_steps,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, main_scheduler],
            milestones=[warmup_steps],
        )


    def __train(self):
        trainable = filter(lambda p: p.requires_grad, self.model.parameters())
        opt = torch.optim.AdamW(trainable, lr=self.config.lr, weight_decay=self.config.decay)
        criterion = self.__criterion()
        scheduler = self.__scheduler(opt)
        best = inf

        for epoch in range(self.config.epochs):
            self.model.train()
            train_loss = 0.0

            for smt, strat, bench in tqdm(self.train, desc=f"Epoch {epoch}"):
                opt.zero_grad()
                loss = self.__loss(criterion, smt, strat, bench)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                scheduler.step()
                train_loss += loss.item()

            val_loss = float(self.__validation_loss(criterion))
            msg = f"Epoch {epoch}: train loss - {train_loss / len(self.train):.4f}, validation loss - {val_loss:.4f}"
            metric = val_loss
            if self.results is not None:
                sr, p2, unseen = self.__validation_decisions()
                msg += f", validation SR - {sr:.3f}, Par2 - {p2:.3f}, unseen strategies - {unseen}"
                if self.config.select_by == "par2":
                    metric = p2
            log.info(f"{msg}, lr - {scheduler.get_last_lr()[0]:.6f}")
            if metric < best:
                torch.save(self.__state_dict(), self.model_storage / f'{self.config.name}.pt')
                best = metric
        torch.save(self.__state_dict(), self.model_storage / f'{self.config.name}-final.pt')

    def __state_dict(self):
        # torch.compile wraps the model and prefixes every key with "_orig_mod."
        return getattr(self.model, "_orig_mod", self.model).state_dict()

    def execute(self):
        self.__train()

