"""SMT-LIB file -> term DAG with per-node / per-edge features for the GNN.

The id spaces are fixed and logic-agnostic: every z3 operator kind and sort kind,
plus a few special node kinds. Symbol names are deliberately not encoded.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass, fields
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import z3
from z3 import z3consts

OP_KINDS = sorted({v for k, v in vars(z3consts).items() if k.startswith("Z3_OP_")})
SORT_KINDS = sorted({v for k, v in vars(z3consts).items() if k.startswith("Z3_") and k.endswith("_SORT")})

OP_ROOT = len(OP_KINDS)
OP_QUANTIFIER = OP_ROOT + 1
OP_BOUND_VAR = OP_ROOT + 2
OP_UNK = OP_ROOT + 3
NUM_OPS = OP_ROOT + 4

SORT_UNK = len(SORT_KINDS)
NUM_SORTS = SORT_UNK + 1

_OP_INDEX = {k: i for i, k in enumerate(OP_KINDS)}
_SORT_INDEX = {k: i for i, k in enumerate(SORT_KINDS)}


@dataclass
class SmtGraph:
    op: np.ndarray         # [N] int16 operator id
    sort: np.ndarray       # [N] int8  sort id
    depth: np.ndarray      # [N] int32 BFS distance from the root
    n_parents: np.ndarray  # [N] int32 number of incoming edges (term sharing)
    value: np.ndarray      # [N] float32 numerals: sign * log(1 + |v|), else 0
    truncated: np.ndarray  # [N] int8  1 if some children were dropped by max_nodes
    edges: np.ndarray      # [E, 2] int32 (parent, child)
    arg: np.ndarray        # [E] int32 argument position of the child in the parent

    @property
    def num_nodes(self) -> int:
        return len(self.op)

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez_compressed(buf, **{f.name: getattr(self, f.name) for f in fields(self)})
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, blob: bytes) -> SmtGraph:
        with np.load(io.BytesIO(blob)) as d:
            return cls(**{f.name: d[f.name] for f in fields(cls)})


def _signed_log(v: Fraction) -> float:
    if v == 0:
        return 0.0
    a = abs(v)
    # math.log handles arbitrarily large ints; avoid float overflow on huge rationals
    mag = math.log(a.numerator) - math.log(a.denominator) if a > 1e300 else math.log1p(float(a))
    return math.copysign(mag, v)


def _value(e: Any) -> float:
    if z3.is_int_value(e) or z3.is_bv_value(e):
        return _signed_log(Fraction(e.as_long()))
    if z3.is_rational_value(e):
        return _signed_log(Fraction(e.numerator_as_long(), e.denominator_as_long()))
    return 0.0


def _kind(e: Any) -> int:
    if z3.is_quantifier(e):
        return OP_QUANTIFIER
    if z3.is_var(e):
        return OP_BOUND_VAR
    if z3.is_app(e):
        return _OP_INDEX.get(e.decl().kind(), OP_UNK)
    return OP_UNK


def _sort(e: Any) -> int:
    try:
        return _SORT_INDEX.get(e.sort().kind(), SORT_UNK)
    except z3.Z3Exception:
        return SORT_UNK


def _children(e: Any) -> list[Any]:
    if z3.is_quantifier(e):
        return [e.body()]
    if z3.is_app(e):
        return e.children()
    return []


def parse(path: str | Path, max_nodes: int = 1024) -> SmtGraph:
    """Term DAG of an SMT-LIB file, walked breadth-first from a virtual root over the assertions.

    Shared subterms become one node. Once ``max_nodes`` nodes exist, new children are
    dropped and their parent is flagged ``truncated``; edges to existing nodes are kept.
    """
    ctx = z3.Context()  # fresh per file, so z3's term table does not grow across files
    vec = z3.parse_smt2_file(str(path), ctx=ctx)
    assertions = [vec[i] for i in range(len(vec))]

    index: dict[int, int] = {}
    op, sort, depth, value, truncated = [OP_ROOT], [SORT_UNK], [0], [0.0], [0]
    n_parents = [0]
    edges: list[tuple[int, int]] = []
    arg: list[int] = []

    frontier = [(0, i, a) for i, a in enumerate(assertions)]
    while frontier:
        nxt = []
        for parent, pos, e in frontier:
            node = index.get(e.get_id())
            if node is None:
                if len(op) >= max_nodes:
                    truncated[parent] = 1
                    continue
                node = index[e.get_id()] = len(op)
                op.append(_kind(e))
                sort.append(_sort(e))
                depth.append(depth[parent] + 1)
                value.append(_value(e))
                truncated.append(0)
                n_parents.append(0)
                nxt.extend((node, i, c) for i, c in enumerate(_children(e)))
            edges.append((parent, node))
            arg.append(pos)
            n_parents[node] += 1
        frontier = nxt

    return SmtGraph(
        op=np.asarray(op, dtype=np.int16),
        sort=np.asarray(sort, dtype=np.int8),
        depth=np.asarray(depth, dtype=np.int32),
        n_parents=np.asarray(n_parents, dtype=np.int32),
        value=np.asarray(value, dtype=np.float32),
        truncated=np.asarray(truncated, dtype=np.int8),
        edges=np.asarray(edges, dtype=np.int32).reshape(-1, 2),
        arg=np.asarray(arg, dtype=np.int32),
    )


_OP_NAMES = {v: k[len("Z3_OP_"):].lower() for k, v in vars(z3consts).items() if k.startswith("Z3_OP_")}
_OP_NAMES.update({z3consts.Z3_OP_UNINTERPRETED: "var", z3consts.Z3_OP_ANUM: "num"})


def node_label(g: SmtGraph, i: int) -> str:
    o = int(g.op[i])
    special = {OP_ROOT: "ROOT", OP_QUANTIFIER: "quantifier", OP_BOUND_VAR: "bvar", OP_UNK: "?"}
    name = special.get(o) or _OP_NAMES.get(OP_KINDS[o], "?")
    if g.value[i]:
        name += f" {g.value[i]:+.2f}"
    return name + (" ..." if g.truncated[i] else "")


def to_text(g: SmtGraph) -> str:
    """Indented tree; a shared node is expanded once and later shown as ``-> #id``."""
    children: dict[int, list[tuple[int, int]]] = {}
    for (p, c), a in zip(g.edges.tolist(), g.arg.tolist()):
        children.setdefault(p, []).append((a, c))
    lines, seen, stack = [], set(), [(0, 0)]
    while stack:
        node, level = stack.pop()
        pad = "  " * level
        if node in seen:
            lines.append(f"{pad}-> #{node} {node_label(g, node)}")
            continue
        seen.add(node)
        lines.append(f"{pad}#{node} {node_label(g, node)}")
        stack.extend((c, level + 1) for _, c in sorted(children.get(node, []), reverse=True))
    return "\n".join(lines)


if __name__ == "__main__":  # python src/smt_graph.py FILE.smt2 [--max-nodes N]
    import argparse

    ap = argparse.ArgumentParser(description="Print the term DAG of an SMT-LIB file")
    ap.add_argument("file")
    ap.add_argument("--max-nodes", type=int, default=1024)
    args = ap.parse_args()
    graph = parse(args.file, args.max_nodes)
    print(to_text(graph))
    print(f"\n{graph.num_nodes} nodes, {len(graph.edges)} edges")
