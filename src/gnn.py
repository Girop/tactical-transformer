"""Message-passing GNN over SMT term DAGs (plain PyTorch)."""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from smt_graph import NUM_OPS, NUM_SORTS, SmtGraph

MAX_DEPTH = 63       # deeper nodes share the last depth bucket
PARENT_BUCKETS = 12  # log2 buckets of how many terms share a node
MAX_ARG = 31         # argument positions >= MAX_ARG share one edge type

# vocabulary size of each column of GraphBatch.x: op, sort, depth, parents, truncated
FEATURE_SIZES = (NUM_OPS, NUM_SORTS, MAX_DEPTH + 1, PARENT_BUCKETS, 2)
NUM_EDGE_TYPES = 2 * (MAX_ARG + 1)  # argument position x direction (parent->child, child->parent)


@dataclass
class GraphBatch:
    """Disjoint union of a batch of graphs. Node i of graph b sits at row sum(sizes[:b]) + i."""
    x: torch.Tensor           # [ΣN, 5] long, categorical node features (see FEATURE_SIZES)
    value: torch.Tensor       # [ΣN] float, numeral magnitude
    edge_index: torch.Tensor  # [2, 2E] long, (source, target) in both directions
    edge_type: torch.Tensor   # [2E] long
    sizes: torch.Tensor       # [B] long, nodes per graph
    feats: torch.Tensor       # [B, F] float, whole-graph features (F = 0 when unused)

    @property
    def num_graphs(self) -> int:
        return self.sizes.numel()

    @property
    def device(self) -> torch.device:
        return self.x.device

    def to(self, device, non_blocking: bool = False) -> GraphBatch:
        return GraphBatch(*(getattr(self, f.name).to(device, non_blocking=non_blocking) for f in fields(self)))

    def pin_memory(self) -> GraphBatch:
        return GraphBatch(*(getattr(self, f.name).pin_memory() for f in fields(self)))

    @classmethod
    def from_graphs(cls, graphs: list[SmtGraph], feats: list[np.ndarray] | None = None) -> GraphBatch:
        cat = lambda name: np.concatenate([getattr(g, name) for g in graphs]).astype(np.int64)
        offsets = np.cumsum([0] + [g.num_nodes for g in graphs[:-1]])
        parent, child = np.concatenate([g.edges + off for g, off in zip(graphs, offsets)]).astype(np.int64).T
        arg = np.minimum(cat("arg"), MAX_ARG)
        x = np.stack([
            cat("op"),
            cat("sort"),
            np.minimum(cat("depth"), MAX_DEPTH),
            np.minimum(np.ceil(np.log2(cat("n_parents") + 1)), PARENT_BUCKETS - 1),  # 0, 1, 2-3, 4-7, ...
            cat("truncated"),
        ], axis=1)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64))
        return cls(
            x=t(x),
            value=torch.from_numpy(np.concatenate([g.value for g in graphs])),
            edge_index=t([np.concatenate([parent, child]), np.concatenate([child, parent])]),
            edge_type=t(np.concatenate([arg, arg + MAX_ARG + 1])),
            sizes=t([g.num_nodes for g in graphs]),
            feats=torch.from_numpy(np.stack(feats).astype(np.float32)) if feats else torch.zeros(len(graphs), 0),
        )


class GNNLayer(nn.Module):
    """GINE layer: h' = LN(h + MLP((1+eps) h + sum_j ReLU(h_j + e_ji) / sqrt(deg)))."""

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.edge = nn.Embedding(NUM_EDGE_TYPES, dim)
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, g: GraphBatch) -> torch.Tensor:
        src, dst = g.edge_index
        messages = torch.relu(h[src] + self.edge(g.edge_type))
        agg = torch.zeros_like(h).index_add_(0, dst, messages)
        # scale by 1/sqrt(in-degree) so hubs (ROOT, shared variables) stay in range
        deg = torch.bincount(dst, minlength=h.size(0)).clamp(min=1).to(h.dtype)
        agg = agg * deg.rsqrt().unsqueeze(1)
        return self.norm(h + self.mlp((1 + self.eps) * h + agg))


class SmtGNN(nn.Module):
    """Node states for every node of every graph in the batch: [ΣN, dim]."""

    def __init__(self, dim: int, layers: int, dropout: float = 0.1):
        super().__init__()
        self.features = nn.ModuleList(nn.Embedding(n, dim) for n in FEATURE_SIZES)
        self.value = nn.Linear(1, dim)
        self.input_norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(GNNLayer(dim, dropout) for _ in range(layers))

    def forward(self, g: GraphBatch) -> torch.Tensor:
        h = self.value(g.value.unsqueeze(1))
        for i, emb in enumerate(self.features):
            h = h + emb(g.x[:, i])
        h = self.input_norm(h)
        for layer in self.layers:
            h = layer(h, g)
        return h


def to_dense(h: torch.Tensor, g: GraphBatch) -> tuple[torch.Tensor, torch.Tensor]:
    """[ΣN, d] -> ([B, N_max, d], pad_mask [B, N_max], True = padding)."""
    dense = pad_sequence(list(torch.split(h, g.sizes.tolist())), batch_first=True)
    pad_mask = torch.arange(dense.size(1), device=h.device) >= g.sizes.unsqueeze(1)
    return dense, pad_mask


class GraphPrefix(nn.Module):
    """k summary tokens per graph: learned queries attending over the node states."""

    def __init__(self, dim: int, k: int, heads: int = 8):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(k, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, g: GraphBatch) -> torch.Tensor:
        dense, pad_mask = to_dense(h, g)
        q = self.queries.expand(g.num_graphs, -1, -1)
        pooled, _ = self.attn(q, dense, dense, key_padding_mask=pad_mask, need_weights=False)
        return self.norm(pooled)  # [B, k, d]
