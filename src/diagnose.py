"""Can the task be learned, and does the graph encoder see the difference? Read-only checks.

  labels  baseline ladder (SBS, per-family SBS, oracles), label ties, canonical labels
  graphs  graph sizes, truncation and collisions (exact and 6-round Weisfeiler-Lehman)
  probe   xgboost on hand-made graph features, scored on held-out benchmarks by lookup
  select  xgboost Par2 regression per strategy of a fixed set: a classical algorithm selector

  python src/diagnose.py labels --data experiments/train-nra/all.csv
  python src/diagnose.py graphs --data experiments/train-nra/all.csv --max-nodes 1024 4096
  python src/diagnose.py probe  --data experiments/train-nra/all.csv --excluded data/excluded-nra.txt
  python src/diagnose.py select --data experiments/train-nra-x/all.csv --max-nodes 4096
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from gnn import MAX_ARG, MAX_DEPTH, PARENT_BUCKETS
from graph_cache import GraphCache
from graph_features import features
from labels import Results, Tolerance
from smt_graph import NUM_OPS, NUM_SORTS, OP_KINDS, SmtGraph
from tactics import CATALOG
from dataloader import encode_strats
from z3 import z3consts

log = logging.getLogger("diagnose")


def table(rows: list[list], header: list[str]) -> str:
    cells = [header] + [[f"{c:.3f}" if isinstance(c, float) else str(c) for c in r] for r in rows]
    w = [max(len(r[i]) for r in cells) for i in range(len(header))]
    line = lambda r: "  ".join(c.ljust(w[0]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(r))
    return "\n".join([line(cells[0]), "-" * len(line(cells[0])), *map(line, cells[1:])])


def by_family(res: Results, benches) -> dict[str, list[str]]:
    out = defaultdict(list)
    for b in benches:
        out[res.family[b]].append(b)
    return dict(sorted(out.items(), key=lambda kv: -len(kv[1])))


def ladder(res: Results, fit: list[str], evaluate: list[str], tol: Tolerance) -> list[list]:
    """SR / Par2 on ``evaluate`` of selectors fitted on ``fit`` (pass the same list for in-sample numbers)."""
    universal = res.candidates(fit + evaluate)
    scores = res.strategy_scores(fit, tol)
    selectors = []
    if universal:
        sbs = res.sbs(fit, universal)
        fam_fit = by_family(res, fit)
        fam_sbs = {f: res.sbs(bs, universal) for f, bs in fam_fit.items()}
        selectors += [
            (f"single best strategy ({sbs})", {b: sbs for b in evaluate}),
            ("best strategy per family", {b: fam_sbs.get(res.family[b], sbs) for b in evaluate}),
            (f"oracle over the {len(universal)} shared strategies", res.vbs(evaluate, universal)),
        ]
    else:
        log.warning("No strategy was run on most benchmarks: single-best-strategy rows left out")
    canon = {b: res.canonical(b, tol, scores) or "" for b in evaluate}
    rows = []
    for name, picks in selectors + [
        ("oracle over canonical labels", canon),
        ("oracle over everything (VBS)", res.vbs(evaluate)),
    ]:
        sr, p2, _ = res.score(picks)
        rows.append([name, sr, p2])
    return rows


def cmd_labels(args):
    res = Results.from_csv(args.data, args.timeout)
    tol = Tolerance(args.tolerance, args.tolerance_s)
    benches = res.benchmarks()
    log.info(f"{len(benches)} benchmarks, {sum(len(v) for v in res.runs.values())} runs, "
             f"{len(res.universal())} strategies run on every benchmark\n")
    log.info("Selectors, in-sample (fitted and scored on every benchmark):\n" +
             table(ladder(res, benches, benches, tol), ["selector", "SR", "Par2"]))

    # label ambiguity
    solved = [b for b in benches if res.near_best(b, tol)]
    ties = [len(res.near_best(b, tol)) for b in solved]
    fastest = Counter(min(((t, s) for s, (ok, t) in res.runs[b].items() if ok))[1] for b in solved)
    scores = res.strategy_scores(solved, tol)
    canon = Counter(res.canonical(b, tol, scores) for b in solved)
    log.info(f"\nSolved: {len(solved)}. Near-best strategies per benchmark (within {tol.rel:.0%} or {tol.abs_s}s): "
             f"median {statistics.median(ties)}, >=5 on {sum(t >= 5 for t in ties) / len(ties):.1%}")
    log.info(f"Distinct labels: fastest {len(fastest)}, canonical {len(canon)} "
             f"({sum(c >= 20 for c in canon.values())} with >=20 examples)")
    log.info("Most common canonical labels:\n" + table(
        [[s, c, c / len(solved)] for s, c in canon.most_common(12)], ["strategy", "benchmarks", "share"]))

    # strategies the model cannot write back exactly lose their meaning as labels
    lost = [s for s in canon if s and CATALOG.tactics_to_text(encode_strats(s, 101).tolist()) != s]
    if lost:
        log.warning(f"{len(lost)} canonical labels do not survive encode/decode, e.g. {lost[:3]}")

    # per family
    rows = []
    universal = res.candidates()
    for f, bs in by_family(res, benches).items():
        fam_sbs = res.sbs(bs, universal) if universal else ""
        f_canon = Counter(res.canonical(b, tol, scores) for b in bs if res.near_best(b, tol))
        rows.append([f, len(bs), res.score({b: fam_sbs for b in bs})[1] if fam_sbs else float("nan"), res.score(res.vbs(bs))[1],
                     len(f_canon), f_canon.most_common(1)[0][1] / max(sum(f_canon.values()), 1) if f_canon else 0.0])
    log.info("\nPer family (Par2 of its best fixed strategy vs its oracle; canonical label spread):\n" + table(
        rows, ["family", "n", "fam-SBS P2", "VBS P2", "labels", "top label share"]))


def load_graphs(res: Results, max_nodes: int) -> dict[str, SmtGraph]:
    graphs = GraphCache(max_nodes=max_nodes).embed(res.benchmarks())
    return {str(p): g for p, g in graphs.items()}


def exact_hash(g: SmtGraph) -> str:
    h = hashlib.sha1()
    for a in (g.op, g.sort, g.depth, g.n_parents, g.value, g.truncated, g.edges, g.arg):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def wl_hash(g: SmtGraph, rounds: int) -> str:
    """Weisfeiler-Lehman hash on the features GraphBatch.from_graphs gives the GNN.
    Graphs with equal hashes look the same to a ``rounds``-layer message-passing GNN."""
    n = g.num_nodes
    depth = np.minimum(g.depth, MAX_DEPTH)
    parents = np.minimum(np.ceil(np.log2(g.n_parents + 1)), PARENT_BUCKETS - 1).astype(int)
    label = [hash((int(g.op[i]), int(g.sort[i]), int(depth[i]), int(parents[i]), int(g.truncated[i]),
                   round(float(g.value[i]), 4))) for i in range(n)]
    nbrs: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for (p, c), a in zip(g.edges.tolist(), g.arg.tolist()):
        a = min(a, MAX_ARG)
        nbrs[c].append((a, p))                # parent -> child message
        nbrs[p].append((a + MAX_ARG + 1, c))  # child -> parent message
    for _ in range(rounds):
        label = [hash((label[i], tuple(sorted((t, label[j]) for t, j in nbrs[i])))) for i in range(n)]
    return hashlib.sha1(repr(sorted(label)).encode()).hexdigest()


def collisions(res: Results, graphs: dict[str, SmtGraph], key, tol: Tolerance) -> tuple[int, int, int]:
    """(benchmarks sharing a hash with another benchmark, of those: in groups whose canonical
    labels disagree, benchmarks the group's majority label cannot get right)."""
    scores = res.strategy_scores(list(graphs), tol)
    groups = defaultdict(list)
    for b, g in graphs.items():
        groups[key(g)].append(b)
    shared = conflicted = floor = 0
    for bs in groups.values():
        if len(bs) < 2:
            continue
        shared += len(bs)
        labels = Counter(res.canonical(b, tol, scores) for b in bs)
        if len(labels) > 1:
            conflicted += len(bs)
            floor += len(bs) - labels.most_common(1)[0][1]
    return shared, conflicted, floor


def cmd_graphs(args):
    res = Results.from_csv(args.data, args.timeout)
    tol = Tolerance(args.tolerance, args.tolerance_s)
    fams = by_family(res, res.benchmarks())
    for max_nodes in args.max_nodes:
        graphs = load_graphs(res, max_nodes)
        rows = []
        for f, bs in fams.items():
            gs = [graphs[b] for b in bs if b in graphs]
            sizes = sorted(g.num_nodes for g in gs) or [0]
            rows.append([f, len(bs), len(bs) - len(gs), int(np.median(sizes)), int(np.percentile(sizes, 90)),
                         sizes[-1], sum(bool(g.truncated.any()) for g in gs) / max(len(gs), 1)])
        log.info(f"\nmax_nodes={max_nodes}: {len(graphs)}/{len(res.runs)} parsed\n" + table(
            rows, ["family", "n", "failed", "nodes med", "p90", "max", "truncated"]))

        for name, key in [("identical graphs", exact_hash),
                          (f"{args.wl_rounds}-round WL-equal graphs", lambda g: wl_hash(g, args.wl_rounds))]:
            shared, conflicted, floor = collisions(res, graphs, key, tol)
            log.info(f"{name}: {shared} benchmarks share a graph with another; {conflicted} of them in groups "
                     f"with different labels; {floor} ({floor / max(len(graphs), 1):.1%}) can't be labelled right")


# --- probe ----------------------------------------------------------------------

def cmd_probe(args):
    import xgboost as xgb

    res = Results.from_csv(args.data, args.timeout)
    tol = Tolerance(args.tolerance, args.tolerance_s)
    excluded = set(args.excluded.read_text().splitlines())
    graphs = load_graphs(res, args.max_nodes[0])
    train = [b for b in res.benchmarks() if b not in excluded and b in graphs]
    test = [b for b in res.benchmarks() if b in excluded and b in graphs]
    log.info(f"{len(train)} train / {len(test)} held-out benchmarks with graphs")

    feats = {b: features(graphs[b]) for b in train + test}
    X = lambda bs: np.stack([feats[b] for b in bs])

    # family: does the graph tell the families apart?
    fam_ids = {f: i for i, f in enumerate(sorted({res.family[b] for b in train + test}))}
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, n_jobs=args.jobs)
    clf.fit(X(train), [fam_ids[res.family[b]] for b in train])
    acc = (clf.predict(X(test)) == np.array([fam_ids[res.family[b]] for b in test])).mean()
    log.info(f"Family from graph features: {acc:.3f} accuracy on held-out "
             f"(majority family: {Counter(res.family[b] for b in test).most_common(1)[0][1] / len(test):.3f})")

    # strategy: canonical label fitted on train only, weighted by how much the choice matters
    scores = res.strategy_scores(train, tol)
    universal = res.candidates(train + test)
    labelled = [(b, res.canonical(b, tol, scores)) for b in train]
    labelled = [(b, s) for b, s in labelled if s is not None]
    classes = sorted({s for _, s in labelled})
    cid = {s: i for i, s in enumerate(classes)}
    weights = np.array([res.choice_cost(b, s, universal) for b, s in labelled])
    if weights.mean() > 0:
        weights = (weights + 0.05 * weights.mean()) / (weights.mean() * 1.05)
    else:
        log.warning("No strategies shared across benchmarks: every sample weight is 1")
        weights = np.ones(len(labelled))
    clf = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, n_jobs=args.jobs)
    clf.fit(X([b for b, _ in labelled]), [cid[s] for _, s in labelled], sample_weight=weights)
    pred = clf.predict(X(test))
    picks = {b: classes[int(i)] for b, i in zip(test, pred)}

    rows = ladder(res, train, test, tol)
    sr, p2, unseen = res.score(picks)
    rows.insert(2, ["xgboost on graph features (canonical labels)", sr, p2])
    log.info(f"\nHeld-out benchmarks, selectors fitted on the training benchmarks "
             f"({len(classes)} label classes; {unseen} picks were never run on their benchmark):\n" +
             table(rows, ["selector", "SR", "Par2"]))

    fam_rows = []
    fam_universal = res.candidates(train + test)
    for f, bs in by_family(res, test).items():
        fsbs = res.sbs([b for b in train if res.family[b] == f] or bs, fam_universal) if fam_universal else None
        fam_rows.append([f, len(bs), res.score({b: fsbs for b in bs})[1] if fsbs else float("nan"),
                         res.score({b: picks[b] for b in bs})[1], res.score(res.vbs(bs))[1]])
    log.info("\nHeld-out Par2 per family:\n" + table(fam_rows, ["family", "n", "fam-SBS", "probe", "VBS"]))


def cmd_select(args):
    """Classical algorithm selection over a fixed strategy set: one xgboost regressor per strategy
    predicts its log Par2 from the graph features, and the strategy with the lowest prediction is picked."""
    import csv
    import xgboost as xgb

    res = Results.from_csv(args.data, args.timeout)
    tol = Tolerance(args.tolerance, args.tolerance_s)
    strategies = [s for s in args.strategy_set.read_text().splitlines() if s.strip()]
    excluded = set(args.excluded.read_text().splitlines())
    graphs = load_graphs(res, args.max_nodes[0])
    train = [b for b in res.benchmarks() if b not in excluded and b in graphs]
    test = [b for b in res.benchmarks() if b in excluded and b in graphs]
    missing = sum(res.lookup(b, s) is None for b in train for s in strategies)
    log.info(f"{len(train)} train / {len(test)} held-out benchmarks, {len(strategies)} strategies "
             f"({missing} training pairs never run, counted as unsolved)")

    feats = {b: features(graphs[b]) for b in train + test}
    Xtr, Xte = np.stack([feats[b] for b in train]), np.stack([feats[b] for b in test])
    pred = np.zeros((len(test), len(strategies)))
    for j, s in enumerate(strategies):
        y = np.log([res.p2(b, s) + 0.01 for b in train])
        reg = xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                               colsample_bytree=0.8, n_jobs=args.jobs)
        reg.fit(Xtr, y)
        pred[:, j] = reg.predict(Xte)
    picks = {b: strategies[int(i)] for b, i in zip(test, pred.argmin(1))}

    rows = ladder(res, train, test, tol)
    sr, p2, unseen = res.score(picks)
    rows.insert(2, [f"xgboost Par2 regression over the {len(strategies)}-strategy set", sr, p2])
    set_oracle = {b: min(strategies, key=lambda s: (res.p2(b, s), s)) for b in test}
    log.info(f"\nHeld-out benchmarks ({unseen} picks never run on their benchmark):\n" +
             table(rows, ["selector", "SR", "Par2"]))

    fam_rows = []
    for f, bs in by_family(res, test).items():
        fit = [b for b in train if res.family[b] == f] or bs
        fsbs = res.sbs(fit, strategies)
        fam_rows.append([f, len(bs), res.score({b: fsbs for b in bs})[1], res.score({b: picks[b] for b in bs})[1],
                         res.score({b: set_oracle[b] for b in bs})[1]])
    log.info("\nHeld-out Par2 per family:\n" + table(fam_rows, ["family", "n", "fam-best", "xgboost", "set oracle"]))
    log.info(f"{len(set(picks.values()))} different strategies picked")

    if args.out:
        with open(args.out, "w", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["benchmark", "family", "strategy", "table_par2"])
            for b in test:
                w.writerow([b, res.family[b], picks[b], res.p2(b, picks[b])])
        log.info(f"Picks written to {args.out}")
        # predicted log Par2 of every strategy, for ensembles with the model's set scores
        np.savez(args.out.with_suffix(".npz"), benchmarks=np.array(test), strategies=np.array(strategies),
                 log_par2=pred)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["labels", "graphs", "probe", "select"])
    ap.add_argument("--data", type=Path, default=Path("experiments/train-nra/all.csv"))
    ap.add_argument("--excluded", type=Path, default=Path("data/excluded-nra.txt"))
    ap.add_argument("--max-nodes", type=int, nargs="+", default=[1024], help="probe uses the first")
    ap.add_argument("--wl-rounds", type=int, default=6, help="match the GNN's gnn_layers")
    ap.add_argument("--tolerance", type=float, default=0.1)
    ap.add_argument("--tolerance-s", type=float, default=0.05)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--strategy-set", type=Path, default=Path("data/strategy-set-nra.txt"), help="select: the strategies to choose from")
    ap.add_argument("--out", type=Path, help="select: write the held-out picks to this CSV")
    args = ap.parse_args()
    {"labels": cmd_labels, "graphs": cmd_graphs, "probe": cmd_probe, "select": cmd_select}[args.command](args)


if __name__ == "__main__":
    main()
