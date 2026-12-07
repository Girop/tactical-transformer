"""Runtime probe features: run z3 briefly on each benchmark and record what happens.

For each benchmark, in its own subprocess (killed if it overruns):
  static    z3's goal probes on the parsed formula (size, depth, degrees, ...)
  pre       the same probes after simplify; propagate-values; solve-eqs; elim-uncnstr (bounded by try-for)
  nlsat     qfnra-nlsat for --budget-ms: result and search statistics
  smt       the smt tactic for --budget-ms: result and search statistics
Every phase's wall time is recorded, so an evaluation can charge the probe to the selector and
count benchmarks the probe already solved.

  python src/probe.py run --benchmarks list.txt --task-id 3 --chunk 500 --out-root experiments/probe-nra
  python src/probe.py one path.smt2          # one benchmark, JSON on stdout (the worker)
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROBES = ["size", "depth", "num-exprs", "num-consts", "num-bool-consts", "num-arith-consts",
          "arith-max-deg", "arith-avg-deg", "arith-max-bw", "arith-avg-bw", "is-unbounded",
          "is-qfnra", "is-qflra", "is-propositional"]


def goal_probes(z3, g) -> dict:
    return {p: float(z3.Probe(p)(g)) for p in PROBES}


def decided(g) -> str:
    """sat/unsat if preprocessing alone settled the goal."""
    if g.inconsistent():
        return "unsat"
    return "sat" if len(g) == 0 else "unknown"


def probe_one(path: str, budget_ms: int, pre_ms: int) -> dict:
    import z3
    z3.set_param("memory_max_size", 4096)
    out = {}
    t0 = time.perf_counter()
    fs = z3.parse_smt2_file(path)
    g = z3.Goal()
    g.add(fs)
    out["parse_s"] = time.perf_counter() - t0
    out.update({f"static.{k}": v for k, v in goal_probes(z3, g).items()})

    t0 = time.perf_counter()
    pre = z3.TryFor(z3.Then("simplify", "propagate-values", "solve-eqs", "elim-uncnstr"), pre_ms)
    try:
        sub = pre(g)
        pg = sub[0] if len(sub) == 1 else None
        if len(sub) == 0:
            out["pre.result"] = "unsat"
        elif pg is not None:
            out["pre.result"] = decided(pg)
            out.update({f"pre.{k}": v for k, v in goal_probes(z3, pg).items()})
            out["pre.num_formulas"] = float(len(pg))
        else:
            out["pre.result"] = "unknown"
    except z3.Z3Exception:
        out["pre.result"] = "timeout"
    out["pre_s"] = time.perf_counter() - t0
    out["static.num_formulas"] = float(len(g))

    for name, tactic in (("nlsat", "qfnra-nlsat"), ("smt", "smt")):
        s = z3.Tactic(tactic).solver()
        s.set("timeout", budget_ms)
        s.add(fs)
        t0 = time.perf_counter()
        try:
            r = str(s.check())
        except z3.Z3Exception:
            r = "error"
        out[f"{name}_s"] = time.perf_counter() - t0
        out[f"{name}.result"] = r
        st = s.statistics()
        for k in st.keys():
            v = st.get_key_value(k)
            if isinstance(v, (int, float)) and k not in ("num allocs", "memory", "time"):
                out[f"{name}.{k}"] = float(v)
    return out


RESULTS = ("sat", "unsat", "unknown")


def load_probe_features(root: str | Path, phases=("nlsat", "smt"), min_cover: float = 0.01):
    """Probe output -> one fixed-length vector per benchmark, for a model input.

    Uses the search phases only (preprocessing statistics did not help selection): every numeric
    statistic seen on at least ``min_cover`` of the benchmarks as sign(x)·log1p(|x|) (0 when absent),
    the phase's time, and its result one-hot. Benchmarks whose probe failed get zeros.
    Returns ({benchmark: float32 vector}, feature names); the names are sorted, so the same probe
    files always give the same layout."""
    import numpy as np
    rows = [json.loads(l) for f in sorted(Path(root).glob("probe-*.jsonl")) for l in open(f) if l.strip()]
    count: dict[str, int] = {}
    for r in rows:
        for k, v in r.items():
            if k.split(".")[0] in phases and isinstance(v, float):
                count[k] = count.get(k, 0) + 1
    stats = sorted(k for k, c in count.items() if c >= min_cover * len(rows))
    names = stats + [f"{p}_s" for p in phases] + [f"{p}.is_{x}" for p in phases for x in RESULTS]
    out = {}
    for r in rows:
        v = [r.get(k, 0.0) for k in stats] + [r.get(f"{p}_s", 0.0) for p in phases]
        v = list(np.sign(v) * np.log1p(np.abs(v)))
        v += [float(r.get(f"{p}.result") == x) for p in phases for x in RESULTS]
        out[r["benchmark"]] = np.array(v, dtype=np.float32)
    return out, names


def cmd_one(args):
    print(json.dumps(probe_one(args.path, args.budget_ms, args.pre_ms)))


def cmd_run(args):
    benches = [b for b in args.benchmarks.read_text().splitlines() if b.strip()]
    chunk = benches[args.task_id * args.chunk:(args.task_id + 1) * args.chunk]
    out = args.out_root / f"probe-{args.task_id:03d}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["benchmark"] for l in out.read_text().splitlines() if l.strip()}
    todo = [b for b in chunk if b not in done]
    args.out_root.mkdir(parents=True, exist_ok=True)
    print(f"task {args.task_id}: {len(chunk)} benchmarks, {len(todo)} to probe", flush=True)

    def run(b: str) -> dict:
        cmd = [sys.executable, __file__, "one", b, "--budget-ms", str(args.budget_ms), "--pre-ms", str(args.pre_ms)]
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.hard_timeout)
            row = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 and p.stdout.strip() else {"error": p.stderr[-300:]}
        except subprocess.TimeoutExpired:
            row = {"error": "hard timeout"}
        except (json.JSONDecodeError, IndexError) as e:
            row = {"error": str(e)}
        return {"benchmark": b, "wall_s": time.perf_counter() - t0, **row}

    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool, open(out, "a") as fp:
        for row in pool.map(run, todo):
            fp.write(json.dumps(row) + "\n")
            fp.flush()
    print(f"done in {time.time() - start:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("one")
    p.add_argument("path")
    for q in (p, r := sub.add_parser("run")):
        q.add_argument("--budget-ms", type=int, default=200, help="per search probe (nlsat, smt)")
        q.add_argument("--pre-ms", type=int, default=500, help="preprocessing bound")
    r.add_argument("--benchmarks", type=Path, required=True)
    r.add_argument("--task-id", type=int, required=True)
    r.add_argument("--chunk", type=int, default=500)
    r.add_argument("--out-root", type=Path, default=Path("experiments/probe-nra"))
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--hard-timeout", type=float, default=30)
    args = ap.parse_args()
    {"one": cmd_one, "run": cmd_run}[args.command](args)


if __name__ == "__main__":
    main()
