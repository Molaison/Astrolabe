from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional


SCHEMA_VERSION = 4

_RECORD_IDENTITY_KEYS = frozenset({"task", "run", "step", "oligo", "source_row"})


def _json_dumps_compact(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _compact_record_metrics(record: Dict[str, Any]) -> Dict[str, Any]:
    metrics = record.get("metrics") or {}
    if not isinstance(metrics, dict):
        return {}
    compact = dict(metrics)
    for key in _RECORD_IDENTITY_KEYS:
        if key not in compact:
            continue
        if str(compact.get(key)) == str(record.get(key)):
            compact.pop(key, None)
    return compact


def open_db(path: str | Path, *, assessment_rows: bool = False) -> sqlite3.Connection:
    db_path = Path(path).expanduser().resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.row_factory = sqlite3.Row
        _init_schema(conn, assessment_rows=assessment_rows)
    except BaseException as exc:
        _close_db(conn, error=exc)
        raise
    return conn


def database_paths(db_path: Path) -> tuple[Path, ...]:
    """Include SQLite sidecars that may appear while the database is open."""
    return tuple(
        db_path.with_name(db_path.name + suffix)
        for suffix in ("", "-wal", "-shm", "-journal")
    )


def _close_db(conn: sqlite3.Connection, *, error: BaseException | None = None) -> None:
    try:
        conn.close()
    except BaseException as cleanup_error:
        if error is None:
            raise
        error.add_note(f"Posthoc DB close failed: {type(cleanup_error).__name__}: {cleanup_error}")


@contextmanager
def owned_db(path: str | Path, *, assessment_rows: bool = False) -> Iterator[sqlite3.Connection]:
    conn = open_db(path, assessment_rows=assessment_rows)
    error = None
    try:
        yield conn
    except BaseException as exc:
        error = exc
        raise
    finally:
        _close_db(conn, error=error)


def set_meta(conn: sqlite3.Connection, *, key: str, value: str) -> None:
    conn.execute(
        """
        INSERT INTO meta(key, value)
        VALUES(?, ?)
        ON CONFLICT(key) DO UPDATE SET value=excluded.value;
        """,
        (str(key), str(value)),
    )
    conn.commit()


def get_meta(conn: sqlite3.Connection, *, key: str) -> Optional[str]:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (str(key),)).fetchone()
    if row is None:
        return None
    return str(row["value"])


def require_record_schema(conn: sqlite3.Connection) -> None:
    if get_meta(conn, key="schema_version") != str(SCHEMA_VERSION):
        raise ValueError(
            "Posthoc schema 3 stores only the last assessment per step; lost CSV rows "
            "cannot be recovered from that database. Keep the existing database and "
            "run posthoc collect --assessment-rows from the original outputs with a NEW --db path. "
            "No implicit database migration is performed."
        )


def require_csv_assessments(conn: sqlite3.Connection) -> None:
    require_record_schema(conn)
    if get_meta(conn, key="record_granularity") != "csv_assessment_rows":
        raise ValueError(
            "This database contains a legacy step projection, not all CSV assessments. "
            "Collect the original outputs with --assessment-rows into a NEW --db path before selecting stage maxima."
        )
    if conn.execute("SELECT 1 FROM records WHERE source_row <= 0 LIMIT 1").fetchone():
        raise ValueError("CSV assessment source rows are missing; recollect with --assessment-rows into a new database.")


def get_out_roots(conn: sqlite3.Connection) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()

    raw_json = get_meta(conn, key="out_roots_json")
    if raw_json:
        try:
            parsed = json.loads(raw_json)
        except Exception:
            parsed = []
        if isinstance(parsed, list):
            for item in parsed:
                root = str(item or "").strip()
                if not root or root in seen:
                    continue
                seen.add(root)
                ordered.append(root)

    explicit = str(get_meta(conn, key="out_root") or "").strip()
    if explicit and explicit not in seen:
        seen.add(explicit)
        ordered.append(explicit)
    return ordered


def set_out_roots(conn: sqlite3.Connection, *, roots: Iterable[str]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for item in roots:
        root = str(item or "").strip()
        if not root or root in seen:
            continue
        seen.add(root)
        ordered.append(root)
    set_meta(conn, key="out_roots_json", value=json.dumps(ordered, ensure_ascii=False))
    set_meta(conn, key="out_root", value=ordered[0] if len(ordered) == 1 else "")
    return ordered


def merge_out_roots(conn: sqlite3.Connection, *, roots: Iterable[str]) -> list[str]:
    merged = get_out_roots(conn)
    seen = set(merged)
    for item in roots:
        root = str(item or "").strip()
        if not root or root in seen:
            continue
        seen.add(root)
        merged.append(root)
    return set_out_roots(conn, roots=merged)


def _infer_out_root_from_run_dir(run_dir: Path) -> Path:
    candidate = run_dir.parent.parent
    if candidate.name in {"03_runs", "runs"}:
        return candidate.parent
    return candidate


def infer_db_out_root(conn: sqlite3.Connection) -> Optional[str]:
    explicit = get_meta(conn, key="out_root")
    if explicit:
        return explicit

    known_roots = get_out_roots(conn)
    if len(known_roots) == 1:
        return known_roots[0]
    if len(known_roots) > 1:
        common = Path(os.path.commonpath(known_roots))
        if str(common) == os.path.sep:
            return None
        return str(common)

    run_dirs = [
        Path(str(row["run_dir"])).expanduser().resolve()
        for row in conn.execute("SELECT run_dir FROM runs ORDER BY run_dir")
    ]
    if not run_dirs:
        run_dirs = [
            Path(str(row["run_dir"])).expanduser().resolve()
            for row in conn.execute("SELECT DISTINCT run_dir FROM records ORDER BY run_dir")
        ]
    if not run_dirs:
        return None

    inferred_roots = {_infer_out_root_from_run_dir(run_dir) for run_dir in run_dirs}
    if len(inferred_roots) == 1:
        return str(next(iter(inferred_roots)))

    common = Path(os.path.commonpath([str(path) for path in run_dirs]))
    if common.name in {"03_runs", "runs"}:
        return str(common.parent)
    if str(common) == os.path.sep:
        return None
    return str(common)


def _init_schema(conn: sqlite3.Connection, *, assessment_rows: bool = False) -> None:
    schema = SCHEMA_VERSION if assessment_rows else 3
    tables = {row["name"] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ('meta', 'records')"
    )}
    if "meta" in tables:
        version = get_meta(conn, key="schema_version")
        if version == "3":
            if assessment_rows:
                require_record_schema(conn)
            # Existing schema3 collection/query behavior stays unchanged.
            return
        if version != str(SCHEMA_VERSION):
            raise ValueError(f"Unsupported posthoc schema {version!r}; keep it and collect into a new database.")
        schema = SCHEMA_VERSION
    elif "records" in tables:
        raise ValueError("Unversioned posthoc records cannot be migrated implicitly; collect into a new database.")
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL;")
    cur.execute("PRAGMA synchronous=NORMAL;")
    cur.execute("PRAGMA foreign_keys=ON;")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_dir TEXT PRIMARY KEY,
            task TEXT NOT NULL,
            run TEXT NOT NULL,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            scores_mtime_ns INTEGER NOT NULL,
            scores_size INTEGER NOT NULL,
            updated_at REAL NOT NULL
        );
        """
    )
    source_column = "source_row INTEGER NOT NULL DEFAULT 0," if schema == 4 else ""
    record_key = "run_dir, step, oligo, source_row" if schema == 4 else "run_dir, step, oligo"
    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS records (
            run_dir TEXT NOT NULL,
            task TEXT NOT NULL,
            run TEXT NOT NULL,
            step INTEGER NOT NULL,
            oligo TEXT NOT NULL,
            {source_column}
            structure_path TEXT,
            metrics_json TEXT NOT NULL,
            scores_mtime_ns INTEGER NOT NULL,
            scores_size INTEGER NOT NULL,
            updated_at REAL NOT NULL,
            PRIMARY KEY ({record_key})
        );
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_records_task_run ON records(task, run);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_records_task ON records(task);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_records_oligo ON records(oligo);")

    run_columns = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(runs)")
    }
    if "metadata_json" not in run_columns:
        cur.execute("ALTER TABLE runs ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}';")
    for name, definition in (
        ("collection_identity", "TEXT"),
        ("collection_status", "TEXT NOT NULL DEFAULT 'UNATTESTED'"),
    ):
        if name not in run_columns:
            cur.execute(f"ALTER TABLE runs ADD COLUMN {name} {definition};")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS collection_derivations (
            run_dir TEXT NOT NULL,
            name TEXT NOT NULL,
            input_identity TEXT NOT NULL,
            status TEXT NOT NULL,
            outcome_json TEXT NOT NULL,
            PRIMARY KEY (run_dir, name)
        );
    """)
    cur.execute(
        "INSERT OR IGNORE INTO meta(key, value) VALUES(?, ?)",
        ("schema_version", str(schema)),
    )
    cur.execute(
        """
        UPDATE meta
        SET value = ?
        WHERE key = 'schema_version' AND value != ?;
        """,
        (str(schema), str(schema)),
    )
    conn.commit()


def get_run_signature(conn: sqlite3.Connection, run_dir: str) -> Optional[tuple[int, int]]:
    row = conn.execute(
        "SELECT scores_mtime_ns, scores_size FROM runs WHERE run_dir = ?",
        (str(run_dir),),
    ).fetchone()
    if row is None:
        return None
    return int(row["scores_mtime_ns"]), int(row["scores_size"])


def upsert_run_signature(
    conn: sqlite3.Connection,
    *,
    run_dir: str,
    task: str,
    run: str,
    metadata: Dict[str, Any] | None = None,
    scores_mtime_ns: int,
    scores_size: int,
    commit: bool = True,
) -> None:
    conn.execute(
        """
        INSERT INTO runs(run_dir, task, run, metadata_json, scores_mtime_ns, scores_size, updated_at)
        VALUES(?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(run_dir) DO UPDATE SET
          task=excluded.task,
          run=excluded.run,
          metadata_json=excluded.metadata_json,
          scores_mtime_ns=excluded.scores_mtime_ns,
          scores_size=excluded.scores_size,
          collection_identity=NULL,
          collection_status='UNATTESTED',
          updated_at=excluded.updated_at;
        """,
        (
            str(run_dir),
            str(task),
            str(run),
            _json_dumps_compact(metadata or {}),
            int(scores_mtime_ns),
            int(scores_size),
            time.time(),
        ),
    )
    if commit:
        conn.commit()


def get_run_metadata(conn: sqlite3.Connection, *, run_dir: str | Path) -> Dict[str, Any]:
    row = conn.execute(
        "SELECT metadata_json FROM runs WHERE run_dir = ?",
        (str(Path(run_dir).expanduser().resolve()),),
    ).fetchone()
    if row is None:
        return {}
    try:
        raw = json.loads(str(row["metadata_json"] or "{}"))
    except Exception:
        return {}
    return raw if isinstance(raw, dict) else {}


def upsert_records(
    conn: sqlite3.Connection, records: Iterable[Dict[str, Any]], *, commit: bool = True
) -> int:
    schema = get_meta(conn, key="schema_version")
    if schema not in {"3", "4"}:
        raise ValueError(f"Unsupported posthoc record schema {schema!r}")
    assessment_rows = schema == "4"
    rows = []
    now = time.time()
    for r in records:
        rows.append(
            (
                str(r["run_dir"]),
                str(r["task"]),
                str(r["run"]),
                int(r["step"]),
                str(r["oligo"]),
                *((int(r.get("source_row", 0)),) if assessment_rows else ()),
                str(r["structure_path"]) if r.get("structure_path") else None,
                _json_dumps_compact(_compact_record_metrics(r)),
                int(r["scores_mtime_ns"]),
                int(r["scores_size"]),
                now,
            )
        )

    if not rows:
        return 0
    source_column = "source_row," if assessment_rows else ""
    record_key = "run_dir, step, oligo, source_row" if assessment_rows else "run_dir, step, oligo"
    placeholders = ", ".join("?" for _ in range(11 if assessment_rows else 10))
    conn.executemany(
        f"""
        INSERT INTO records(
          run_dir, task, run, step, oligo, {source_column} structure_path,
          metrics_json, scores_mtime_ns, scores_size, updated_at
        )
        VALUES({placeholders})
        ON CONFLICT({record_key}) DO UPDATE SET
          task=excluded.task,
          run=excluded.run,
          structure_path=excluded.structure_path,
          metrics_json=excluded.metrics_json,
          scores_mtime_ns=excluded.scores_mtime_ns,
          scores_size=excluded.scores_size,
          updated_at=excluded.updated_at;
        """,
        rows,
    )
    if commit:
        conn.commit()
    return len(rows)


def get_collection_receipt(conn: sqlite3.Connection, run_dir: str) -> Dict[str, Any]:
    row = conn.execute(
        "SELECT collection_identity, collection_status FROM runs WHERE run_dir = ?",
        (run_dir,),
    ).fetchone()
    if row is None:
        return {}
    derivations = {}
    for item in conn.execute(
        "SELECT * FROM collection_derivations WHERE run_dir = ?", (run_dir,)
    ):
        derivations[item["name"]] = {
            "input_identity": item["input_identity"],
            "status": item["status"],
            "outcome": json.loads(item["outcome_json"]),
        }
    return {"input_identity": row["collection_identity"],
            "status": row["collection_status"], "derivations": derivations}


def commit_collection(
    conn: sqlite3.Connection, *, run_dir: str, task: str, run: str,
    metadata: Dict[str, Any], scores_mtime_ns: int, scores_size: int,
    records: list[Dict[str, Any]], input_identity: str,
    derivations: Dict[str, Any], complete: bool,
) -> None:
    """Publish replacement records and their completeness proof in one transaction."""
    with conn:
        conn.execute("DELETE FROM records WHERE run_dir = ?", (run_dir,))
        upsert_records(conn, records, commit=False)
        upsert_run_signature(
            conn, run_dir=run_dir, task=task, run=run, metadata=metadata,
            scores_mtime_ns=scores_mtime_ns, scores_size=scores_size, commit=False,
        )
        conn.execute("DELETE FROM collection_derivations WHERE run_dir = ?", (run_dir,))
        conn.executemany(
            "INSERT INTO collection_derivations VALUES (?, ?, ?, ?, ?)",
            [(run_dir, name, input_identity, item["status"],
              _json_dumps_compact(item["outcome"])) for name, item in derivations.items()],
        )
        conn.execute(
            "UPDATE runs SET collection_identity = ?, collection_status = ? WHERE run_dir = ?",
            (input_identity, "COMPLETE" if complete else "PARTIAL", run_dir),
        )


def iter_records(
    conn: sqlite3.Connection,
    *,
    oligo: str | None = None,
    task: str | None = None,
    include_assessments: bool = False,
) -> Iterator[sqlite3.Row]:
    """Default to the legacy last-row-per-step view for existing consumers.

    Explicit assessment consumers require a lossless schema-4 collection or
    an assessment-preserving filtered snapshot, never inferred legacy IDs.
    """
    if include_assessments:
        require_csv_assessments(conn)
    where = []
    params = []
    if oligo is not None:
        where.append("oligo = ?")
        params.append(str(oligo))
    if task is not None:
        where.append("task = ?")
        params.append(str(task))
    current_schema = get_meta(conn, key="schema_version") == str(SCHEMA_VERSION)
    if current_schema and not include_assessments:
        where.append(
            "source_row = (SELECT MAX(previous.source_row) FROM records AS previous "
            "WHERE previous.run_dir = records.run_dir AND previous.step = records.step "
            "AND previous.oligo = records.oligo)"
        )
    sql = "SELECT * FROM records"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY task, run, step, oligo"
    if current_schema:
        sql += ", source_row"
    cur = conn.execute(sql, params)
    yield from cur
