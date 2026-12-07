from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from gnn import GraphBatch, GraphPrefix, SmtGNN, to_dense
from tactics import SpecialTacticsTokens
from utils import ModelConfig


def causal_mask(size: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones(size, size, dtype=torch.bool, device=device), diagonal=1)


def packed_mask(k: int, t: int, device: torch.device) -> torch.Tensor:
    """Attention mask for k candidate sequences of length t packed into one: each position sees
    only earlier positions of its own candidate. True = masked. [k*t, k*t]"""
    i = torch.arange(k * t, device=device)
    same = (i[:, None] // t) == (i[None, :] // t)
    return ~(same & ((i[None, :] % t) <= (i[:, None] % t)))


class TacticGenerator(ABC, nn.Module):
    config: ModelConfig
    # decode="set": next-token whitelist per prefix (tuple of ids), so every output is in the set
    allowed_next: dict[tuple[int, ...], list[int]] | None = None

    @property
    @abstractmethod
    def device(self) -> torch.device:
        ...

    @abstractmethod
    def _encode(self, smt: GraphBatch) -> Any:
        """Build the initial `memory` passed to `_decode_step` at every generation step."""
        ...

    @abstractmethod
    def _decode_step(self, ys: torch.Tensor, memory: Any) -> torch.Tensor:
        """Single decoder step, returns logits for the last position. [B, vocab_size]"""
        ...

    def _packed_logits(self, memory: Any, inp: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits for k candidates at once. inp [k, t] -> [B, k, t, vocab]."""
        raise NotImplementedError(f"{type(self).__name__} cannot score a strategy set")

    def sequence_logprobs(self, smt: GraphBatch, candidates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """log p(candidate | graph) for every graph and candidate, and each candidate's token count.
        candidates: [k, L] encoded strategies (BOS ... EOS PAD...). -> ([B, k], [k])"""
        pad = SpecialTacticsTokens.PAD_ID.value
        length = int((candidates != pad).sum(dim=1).max())
        candidates = candidates[:, :length]
        inp, out = candidates[:, :-1], candidates[:, 1:]
        logits = self._packed_logits(self._encode(smt), inp)                  # [B, k, t, V]
        logp = logits.log_softmax(-1).gather(-1, out.expand(logits.shape[:3]).unsqueeze(-1)).squeeze(-1)
        real = out != pad
        return (logp * real).sum(-1), real.sum(-1)

    def _mask_to_set(self, logits: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
        allowed = torch.full_like(logits, float("-inf"))
        for row, prefix in enumerate(ys.tolist()):
            nxt = self.allowed_next.get(tuple(prefix))
            if nxt:  # a finished row has no entry; its pick is replaced by PAD anyway
                allowed[row, nxt] = 0.0
            else:
                allowed[row] = 0.0
        return logits + allowed

    @torch.no_grad()
    def generate(self, smt: GraphBatch) -> torch.Tensor:
        """Greedy decode: one tactic id at a time, until every row has emitted EOS.
        With ``allowed_next`` set, only continuations of a strategy in the set are allowed."""
        self.eval()
        batch = smt.num_graphs
        memory = self._encode(smt)

        ys = torch.full((batch, 1), SpecialTacticsTokens.BOS_ID, dtype=torch.long, device=smt.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=smt.device)
        for _ in range(self.config.max_strat_len - 1):
            logits = self._decode_step(ys, memory)
            if self.allowed_next is not None:
                logits = self._mask_to_set(logits, ys)
            next_ids = logits.argmax(dim=-1)
            next_ids = next_ids.masked_fill(finished, SpecialTacticsTokens.PAD_ID)
            ys = torch.cat([ys, next_ids.unsqueeze(1)], dim=1)
            finished |= next_ids == SpecialTacticsTokens.EOS_ID
            if finished.all():
                break
        return ys


class TacticTransformer(TacticGenerator):
    """GNN encoder over the SMT term DAG; the tactic decoder cross-attends over all node states."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.gnn = SmtGNN(config.gnn_dimension, config.gnn_layers)
        self.src_projection = nn.Linear(config.gnn_dimension, config.model_dimension)
        # hand-made whole-graph features -> one extra memory token; batch norm because their scales differ
        self.feat_encoder = nn.Sequential(
            nn.BatchNorm1d(config.graph_features),
            nn.Linear(config.graph_features, config.model_dimension), nn.GELU(),
            nn.Linear(config.model_dimension, config.model_dimension),
        ) if config.graph_features else None

        self.tgt_embedding = nn.Embedding(config.vocab_size, config.model_dimension)
        self.tgt_pos_embedding = nn.Embedding(config.max_strat_len, config.model_dimension)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.model_dimension,
            nhead=config.attention_heads,
            dim_feedforward=config.feedforward,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=config.layers)
        self.out_projection = nn.Linear(config.model_dimension, config.vocab_size)

    @property
    def device(self):
        return next(self.decoder.parameters()).device

    def _tactic_embed(self, ids: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(ids.size(1), device=ids.device)
        return self.tgt_embedding(ids) + self.tgt_pos_embedding(pos)

    def _encode(self, smt: GraphBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (memory [B, N_max, model_dim], memory padding mask [B, N_max])"""
        dense, pad_mask = to_dense(self.gnn(smt), smt)
        mem = self.src_projection(dense)
        if self.feat_encoder is not None:
            assert smt.feats.size(1) == self.config.graph_features, "graph_features set but the batch has no features"
            mem = torch.cat([self.feat_encoder(smt.feats)[:, None], mem], dim=1)
            pad_mask = torch.cat([pad_mask.new_zeros(pad_mask.size(0), 1), pad_mask], dim=1)
        return mem, pad_mask

    def _decode(self, tgt_ids: torch.Tensor, memory: tuple[torch.Tensor, torch.Tensor], tgt_pad: torch.Tensor | None = None) -> torch.Tensor:
        mem, mem_pad = memory
        return self.decoder(
            self._tactic_embed(tgt_ids), mem,
            tgt_mask=causal_mask(tgt_ids.size(1), tgt_ids.device),
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=mem_pad,
        )

    def forward(self, smt: GraphBatch, tgt_ids: torch.Tensor):
        tgt_pad = tgt_ids == SpecialTacticsTokens.PAD_ID.value
        return self.out_projection(self._decode(tgt_ids, self._encode(smt), tgt_pad))

    def _decode_step(self, ys: torch.Tensor, memory: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Single decoder step, returns logits for the last position. [B, vocab_size]"""
        return self.out_projection(self._decode(ys, memory)[:, -1])

    def _packed_logits(self, memory: tuple[torch.Tensor, torch.Tensor], inp: torch.Tensor) -> torch.Tensor:
        mem, mem_pad = memory
        k, t = inp.shape
        pos = torch.arange(t, device=inp.device).repeat(k)
        x = (self.tgt_embedding(inp.reshape(-1)) + self.tgt_pos_embedding(pos)).expand(mem.size(0), -1, -1)
        tgt_pad = (inp == SpecialTacticsTokens.PAD_ID.value).reshape(1, -1).expand(mem.size(0), -1)
        out = self.decoder(x, mem, tgt_mask=packed_mask(k, t, inp.device),
                           tgt_key_padding_mask=tgt_pad, memory_key_padding_mask=mem_pad)
        return self.out_projection(out).view(mem.size(0), k, t, -1)


class DecoderOnlyTacticTransformer(TacticGenerator):
    """GNN graph summary prefix + causal decoder. The k summary tokens of the SMT graph
    occupy positions 0..k-1; tactic tokens follow."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.gnn = SmtGNN(config.gnn_dimension, config.gnn_layers)
        self.graph_prefix = GraphPrefix(config.gnn_dimension, config.src_prefix_tokens)
        self.src_projection = nn.Linear(config.gnn_dimension, config.model_dimension)
        self.tgt_embedding = nn.Embedding(config.vocab_size, config.model_dimension)
        self.tgt_pos_embedding = nn.Embedding(config.max_strat_len, config.model_dimension)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.model_dimension,
            nhead=config.attention_heads,
            dim_feedforward=config.feedforward,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=config.layers)
        self.out_projection = nn.Linear(config.model_dimension, config.vocab_size)

    @property
    def device(self):
        return next(self.decoder.parameters()).device

    def _prefix(self, smt: GraphBatch) -> torch.Tensor:
        """-> [B, k, model_dim]"""
        return self.src_projection(self.graph_prefix(self.gnn(smt), smt))

    def _tactic_embed(self, ids: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(ids.size(1), device=ids.device)
        return self.tgt_embedding(ids) + self.tgt_pos_embedding(pos)

    def _forward_seq(self, seq: torch.Tensor, mask: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        # TransformerDecoder without cross-attention: pass dummy memory of shape [B, 0, d]
        dummy_memory = seq.new_zeros(seq.size(0), 0, seq.size(2))
        return self.decoder(seq, dummy_memory, tgt_mask=mask, tgt_key_padding_mask=pad_mask)

    def _encode(self, smt: GraphBatch) -> torch.Tensor:
        return self._prefix(smt)

    def forward(self, smt: GraphBatch, tgt_ids: torch.Tensor):
        prefix = self._prefix(smt)                          # [B, k, d]
        tactic = self._tactic_embed(tgt_ids)                # [B, S, d]
        seq = torch.cat([prefix, tactic], dim=1)            # [B, k+S, d]
        k = prefix.size(1)

        mask = causal_mask(seq.size(1), seq.device)

        # Padding mask: prefix is never padded
        tactic_pad = tgt_ids == SpecialTacticsTokens.PAD_ID.value
        pad_mask = torch.cat([tactic_pad.new_zeros(tactic_pad.size(0), k), tactic_pad], dim=1)

        out = self._forward_seq(seq, mask, pad_mask)
        return self.out_projection(out[:, k:])

    def _decode_step(self, ys: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """Single decoder step, returns logits for the last position. [B, vocab_size]"""
        tactic = self._tactic_embed(ys)
        seq = torch.cat([memory, tactic], dim=1)
        mask = causal_mask(seq.size(1), seq.device)
        out = self._forward_seq(seq, mask)
        return self.out_projection(out[:, -1])

    def _packed_logits(self, memory: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        b, p = memory.size(0), memory.size(1)
        k, t = inp.shape
        pos = torch.arange(t, device=inp.device).repeat(k)
        x = (self.tgt_embedding(inp.reshape(-1)) + self.tgt_pos_embedding(pos)).expand(b, -1, -1)
        seq = torch.cat([memory, x], dim=1)
        # the prefix sees itself causally; each candidate sees the whole prefix and its own past
        mask = causal_mask(p + k * t, inp.device)
        mask[p:, p:] = packed_mask(k, t, inp.device)
        pad = (inp == SpecialTacticsTokens.PAD_ID.value).reshape(1, -1).expand(b, -1)
        pad = torch.cat([pad.new_zeros(b, p), pad], dim=1)
        out = self._forward_seq(seq, mask, pad)
        return self.out_projection(out[:, p:]).view(b, k, t, -1)


class LoRATacticGenerator(TacticGenerator):

    LORA_R = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05
    LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    LORA_MODULES_TO_SAVE = ["embed_tokens", "lm_head"]

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        hf_config = AutoConfig.from_pretrained(config.pretrained_model_name)
        hf_config.tie_word_embeddings = False
        # Match the new (float32) embedding/head/projection layers below; the checkpoint
        # may default to bf16, and this codebase doesn't use mixed-precision training.
        llm = AutoModelForCausalLM.from_pretrained(config.pretrained_model_name, config=hf_config, dtype=torch.float32)
        self.model_dimension = llm.config.hidden_size

        llm.set_input_embeddings(nn.Embedding(config.vocab_size, self.model_dimension))
        llm.set_output_embeddings(nn.Linear(self.model_dimension, config.vocab_size, bias=False))

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.LORA_R,
            lora_alpha=self.LORA_ALPHA,
            lora_dropout=self.LORA_DROPOUT,
            target_modules=self.LORA_TARGET_MODULES,
            modules_to_save=self.LORA_MODULES_TO_SAVE,
        )
        self.llm = get_peft_model(llm, lora_config)

        self.gnn = SmtGNN(config.gnn_dimension, config.gnn_layers)
        self.graph_prefix = GraphPrefix(config.gnn_dimension, config.src_prefix_tokens)
        self.src_projection = nn.Linear(config.gnn_dimension, self.model_dimension)

    @property
    def device(self) -> torch.device:
        return next(self.llm.parameters()).device

    def _tactic_embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.llm.get_input_embeddings()(ids)

    def _prefix(self, smt: GraphBatch) -> torch.Tensor:
        """-> [B, k, model_dim]"""
        return self.src_projection(self.graph_prefix(self.gnn(smt), smt))

    def _encode(self, smt: GraphBatch) -> torch.Tensor:
        return self._prefix(smt)

    def forward(self, smt: GraphBatch, tgt_ids: torch.Tensor):
        prefix = self._prefix(smt)                          # [B, k, d]
        tactic = self._tactic_embed(tgt_ids)                # [B, S, d]
        seq = torch.cat([prefix, tactic], dim=1)            # [B, k+S, d]
        k = prefix.size(1)

        # Padding mask: prefix is never padded. Causal masking is applied internally by the backbone.
        attended = tgt_ids != SpecialTacticsTokens.PAD_ID.value
        attention_mask = torch.cat([attended.new_ones(attended.size(0), k), attended], dim=1)

        out = self.llm(inputs_embeds=seq, attention_mask=attention_mask).logits
        return out[:, k:]

    def _decode_step(self, ys: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """Single decoder step, returns logits for the last position. [B, vocab_size]"""
        tactic = self._tactic_embed(ys)
        seq = torch.cat([memory, tactic], dim=1)
        out = self.llm(inputs_embeds=seq).logits
        return out[:, -1]

    def _packed_logits(self, memory: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        # prefix and strategies are short (8 + ~7 tokens), so each (graph, candidate) pair is simply
        # its own sequence; this keeps the backbone's own causal masking and positions
        b, p = memory.size(0), memory.size(1)
        k, t = inp.shape
        prefix = memory.repeat_interleave(k, dim=0)                           # [b*k, p, d]
        tactic = self._tactic_embed(inp).repeat(b, 1, 1)                      # [b*k, t, d]
        attended = (inp != SpecialTacticsTokens.PAD_ID.value).repeat(b, 1)
        mask = torch.cat([attended.new_ones(b * k, p), attended], dim=1)
        out = self.llm(inputs_embeds=torch.cat([prefix, tactic], dim=1), attention_mask=mask).logits
        return out[:, p:].reshape(b, k, t, -1)


def build_model(config: ModelConfig) -> nn.Module:
    if config.graph_features and config.architecture != "enc-dec":
        raise ValueError("graph_features is only implemented for the enc-dec architecture")
    if config.architecture == "dec":
        return DecoderOnlyTacticTransformer(config)
    if config.architecture == "enc-dec":
        return TacticTransformer(config)
    if config.architecture == "llm-lora":
        return LoRATacticGenerator(config)
    raise ValueError(f"Unknown architecture: {config.architecture}")
