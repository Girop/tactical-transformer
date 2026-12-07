import logging
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from smt_graph import SmtGraph, parse

log = logging.getLogger(__name__)


def cache_path() -> Path:
    """The sqlite cache of parsed graphs and solver results. TT_CACHE overrides the default
    .cache.db, e.g. with a node-local copy: SQLite's WAL mode is unsafe on a network filesystem."""
    return Path(os.environ.get("TT_CACHE", ".cache.db"))


def _parse_to_bytes(args: tuple[Path, int]) -> bytes | None:
    path, max_nodes = args
    try:
        return parse(path, max_nodes).to_bytes()
    except Exception:
        return None


class GraphCache:
    """Parses SMT files into ``SmtGraph``s, cached in sqlite by (path, max_nodes)."""

    def __init__(self, max_nodes: int, cache: Path | None = None):
        self.max_nodes = max_nodes
        self._db_path = cache or cache_path()
        with sqlite3.connect(str(self._db_path), timeout=30) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS graphs ("
                "path TEXT NOT NULL, max_nodes INTEGER NOT NULL, graph BLOB, "
                "PRIMARY KEY (path, max_nodes))"
            )

    def embed(self, paths) -> dict[Path, SmtGraph]:
        """Graph per path; files z3 cannot parse are left out."""
        paths = sorted(set(map(Path, paths)))
        if not paths:
            return {}

        with sqlite3.connect(str(self._db_path), timeout=30) as conn:
            placeholders = ",".join("?" * len(paths))
            blobs: dict[Path, bytes | None] = {
                Path(p): blob for p, blob in conn.execute(
                    f"SELECT path, graph FROM graphs WHERE max_nodes = ? AND path IN ({placeholders})",
                    [self.max_nodes, *map(str, paths)],
                )
            }

            todo = [p for p in paths if p not in blobs]
            missing = [p for p in todo if not p.is_file()]
            if missing:
                # not cached: a wrong working directory must not poison the cache
                log.warning(f"{len(missing)} SMT files do not exist, e.g. {missing[0]}")
                todo = [p for p in todo if p.is_file()]
            if todo:
                with ProcessPoolExecutor(max_workers=min(len(todo), os.cpu_count() or 1)) as pool:
                    futures = {pool.submit(_parse_to_bytes, (p, self.max_nodes)): p for p in todo}
                    for future in as_completed(futures):
                        p = futures[future]
                        blobs[p] = future.result()
                        conn.execute(
                            "INSERT OR REPLACE INTO graphs VALUES (?, ?, ?)",
                            (str(p), self.max_nodes, blobs[p]),
                        )
                conn.commit()
                failed = sum(blobs[p] is None for p in todo)
                if failed:
                    log.warning(f"{failed}/{len(todo)} SMT files could not be parsed")

        return {p: SmtGraph.from_bytes(blob) for p, blob in blobs.items() if blob is not None}
