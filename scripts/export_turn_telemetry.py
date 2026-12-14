"""Export recorded turn latency telemetry to a dated results file, for before/after comparisons.

Reads `turn_metrics` directly in read-only mode (compatible with closed WAL DBs and anonymized
telemetry surviving ephemeral session purges) and writes per-turn timing and cache fields (never
conversation text) plus a summary with percentiles to
`bench/results/<date>-<commit>-telemetry.json`.

    .venv/bin/python scripts/export_turn_telemetry.py                 # data/talking_head.db
    .venv/bin/python scripts/export_turn_telemetry.py --since 2026-12-08 --label baseline
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from talking_head.telemetry import LATENCY_FIELDS, latency_summary

REPO_ROOT = Path(__file__).resolve().parent.parent

TIMING_FIELDS = (*LATENCY_FIELDS, "llm_total_ms", "e2e_first_frame_ms")
ROW_FIELDS = (
    "created_at",
    "seq_num",
    "trigger_kind",
    "status",
    *TIMING_FIELDS,
    "llm_tok_per_sec",
    "llm_prompt_tokens",
    "llm_cache_read_tokens",
    "llm_cache_outcome",
    "llm_cache_cause",
    "vision_attached",
    "tts_voice_source",
    "tts_voice_cache",
    "tts_mood_tag",
    "session_ephemeral",
)


def _default_db_path() -> Path:
    env_dir = os.environ.get("TALKING_HEAD_DATA_DIR", "").strip()
    base = Path(env_dir) if env_dir else (REPO_ROOT / "data")
    return base / "talking_head.db"


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"turns": len(rows), **latency_summary(rows, TIMING_FIELDS)}
    out["llm_cache_outcome"] = dict(Counter(str(r.get("llm_cache_outcome")) for r in rows))
    return out


def export_telemetry(
    db_path: Path,
    *,
    since: str | None = None,
    label: str = "telemetry",
    out_dir: Path | None = None,
) -> tuple[dict[str, Any], Path | None]:
    resolved_db = db_path.resolve()
    if not resolved_db.is_file():
        raise FileNotFoundError(f"Telemetry database not found: {resolved_db}")
    conn = sqlite3.connect(f"file:{resolved_db}?mode=ro", uri=True, isolation_level=None, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    try:
        cols = ", ".join(f"m.{c}" for c in ROW_FIELDS)
        sql = f"SELECT {cols} FROM turn_metrics m"
        params: list[Any] = []
        if since:
            sql += " WHERE m.created_at >= ?"
            params.append(since)
        sql += " ORDER BY m.created_at ASC, m.id ASC"
        rows = [dict(r) for r in conn.execute(sql, params)]
    finally:
        conn.close()

    completed = [r for r in rows if r["status"] == "completed"]
    caller_kinds = {"voice", "text", "ptt"}
    caller_turns = [r for r in completed if r["trigger_kind"] in caller_kinds]
    record = {
        "kind": "turn_telemetry_export",
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": _git_commit(),
        "source_db": str(resolved_db.relative_to(REPO_ROOT))
        if resolved_db.is_relative_to(REPO_ROOT)
        else db_path.name,
        "window": {
            "since": since,
            "first": rows[0]["created_at"] if rows else None,
            "last": rows[-1]["created_at"] if rows else None,
        },
        "notes": (
            "Timings come from decoupled turn_metrics as recorded by the orchestrator at the time "
            "of each call (anonymous rows survive ephemeral session purges). e2e_first_frame_ms is "
            "when the orchestrator received the first spoken frame, not when the browser showed it."
        ),
        "summary": {
            "completed_caller_turns": _summarize(caller_turns),
            "first_turn_of_conversation": _summarize([r for r in caller_turns if r["seq_num"] == 1]),
            "later_turns": _summarize([r for r in caller_turns if r["seq_num"] != 1]),
        },
        "turns": rows,
    }
    if out_dir is None:
        return record, None
    out_dir.mkdir(parents=True, exist_ok=True)
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    out_path = out_dir / f"{day}-{record['commit']}-{label}.json"
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record, out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n", 1)[0])
    ap.add_argument("--db", type=Path, default=None)
    ap.add_argument("--since", help="only turns created at or after this ISO date/time")
    ap.add_argument("--label", default="telemetry", help="suffix for the results file name")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "bench" / "results")
    args = ap.parse_args()

    db_path = args.db or _default_db_path()
    _, out_path = export_telemetry(
        db_path,
        since=args.since,
        label=args.label,
        out_dir=args.out_dir,
    )
    assert out_path is not None
    print(out_path.relative_to(REPO_ROOT) if out_path.is_relative_to(REPO_ROOT) else out_path)


if __name__ == "__main__":
    main()
