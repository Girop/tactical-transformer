"""Hand-made whole-graph features of an SMT term DAG: operator and sort counts, size, depth,
sharing, numerals and multiplication nesting. Used by the xgboost selector (diagnose.py) and,
with graph_features=true, as an extra input token of the model."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from z3 import z3consts

from smt_graph import NUM_OPS, NUM_SORTS, OP_KINDS, SmtGraph

_OP = {k: v for k, v in vars(z3consts).items() if k.startswith("Z3_OP_")}
_MUL = {OP_KINDS.index(_OP[k]) for k in ("Z3_OP_MUL", "Z3_OP_POWER") if _OP.get(k) in OP_KINDS}


def mul_nesting(g: SmtGraph) -> int:
    """Most multiplications/powers on one root-to-leaf path: a proxy for polynomial degree."""
    children = defaultdict(list)
    for p, c in g.edges.tolist():
        children[p].append(c)
    memo: dict[int, int] = {}
    stack = [(0, False)]
    while stack:
        node, done = stack.pop()
        if node in memo:
            continue
        if done:
            memo[node] = (int(g.op[node]) in _MUL) + max((memo[c] for c in children[node] if c in memo), default=0)
            continue
        stack.append((node, True))
        stack.extend((c, False) for c in children[node] if c not in memo)
    return memo.get(0, 0)


def features(g: SmtGraph) -> np.ndarray:
    ops = np.bincount(g.op.astype(int), minlength=NUM_OPS).astype(float)
    sorts = np.bincount(g.sort.astype(int) + 0, minlength=NUM_SORTS).astype(float)
    nz = np.abs(g.value[g.value != 0])
    n = g.num_nodes
    scalars = [n, len(g.edges), g.depth.max(), g.depth.mean(), g.n_parents.max(), (g.n_parents > 1).mean(),
               int(g.truncated.any()), len(nz), nz.max() if len(nz) else 0, nz.mean() if len(nz) else 0,
               mul_nesting(g)]
    return np.concatenate([np.log1p(ops), ops / n, np.log1p(sorts), np.log1p(np.asarray(scalars, dtype=float))])


FEATURE_DIM = 2 * NUM_OPS + NUM_SORTS + 11
