"""Export recorded turn latency telemetry to a dated results file, for before/after comparisons.

Reads the orchestrator database read-only and writes per-turn timing and cache fields (never
conversation text) plus a summary with percentiles to
`bench/results/<date>-<commit>-telemetry.json`. The file is the record of what was measured,
on which commit and against which window of calls; prose cites the file, not its numbers.

    .venv/bin/python scripts/export_turn_telemetry.py                 # data/talking_head.db
    .venv/bin/python scripts/export_turn_telemetry.py --since 2026-12-08 --label baseline
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

TIMING_FIELDS = (
    "stt_ms",
    "llm_ttft_ms",
    "llm_total_ms",
    "tts_first_audio_ms",
    "renderer_first_frame_ms",
    "e2e_first_frame_ms",
    "e2e_turn_ms",
)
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
)
PERCENTILES = (50, 90)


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


def _percentile(sorted_vals: list[float], pct: int) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    cut = statistics.quantiles(sorted_vals, n=100, method="inclusive")
    return cut[pct - 1]


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"turns": len(rows)}
    for field in TIMING_FIELDS:
        vals = sorted(float(r[field]) for r in rows if r.get(field) is not None)
        if not vals:
            continue
        out[field] = {
            "n": len(vals),
            "mean": round(statistics.fmean(vals), 1),
            **{f"p{p}": round(_percentile(vals, p), 1) for p in PERCENTILES},
        }
    out["llm_cache_outcome"] = dict(Counter(str(r.get("llm_cache_outcome")) for r in rows))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n", 1)[0])
    ap.add_argument("--db", type=Path, default=REPO_ROOT / "data" / "talking_head.db")
    ap.add_argument("--since", help="only turns created at or after this ISO date/time")
    ap.add_argument("--label", default="telemetry", help="suffix for the results file name")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "bench" / "results")
    args = ap.parse_args()

    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    cols = ", ".join(
        f"t.{c}" if c in ("created_at", "seq_num", "trigger_kind", "status") else f"m.{c}"
        for c in ROW_FIELDS
    )
    sql = f"SELECT {cols} FROM turn_metrics m JOIN turns t ON t.id = m.turn_id"
    params: list[Any] = []
    if args.since:
        sql += " WHERE t.created_at >= ?"
        params.append(args.since)
    sql += " ORDER BY t.created_at"
    rows = [dict(r) for r in conn.execute(sql, params)]
    conn.close()

    completed = [r for r in rows if r["status"] == "completed"]
    caller_kinds = {"voice", "text", "ptt"}
    caller_turns = [r for r in completed if r["trigger_kind"] in caller_kinds]
    record = {
        "kind": "turn_telemetry_export",
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": _git_commit(),
        "source_db": str(args.db.resolve().relative_to(REPO_ROOT))
        if args.db.resolve().is_relative_to(REPO_ROOT)
        else args.db.name,
        "window": {
            "since": args.since,
            "first": rows[0]["created_at"] if rows else None,
            "last": rows[-1]["created_at"] if rows else None,
        },
        "notes": (
            "Timings come from TurnMetrics as recorded by the orchestrator at the time of each "
            "call, on whatever commit was running then. e2e_first_frame_ms is when the "
            "orchestrator received the first spoken frame, not when the browser showed it."
        ),
        "summary": {
            "completed_caller_turns": _summarize(caller_turns),
            "first_turn_of_conversation": _summarize([r for r in caller_turns if r["seq_num"] == 1]),
            "later_turns": _summarize([r for r in caller_turns if r["seq_num"] != 1]),
        },
        "turns": rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    out_path = args.out_dir / f"{day}-{record['commit']}-{args.label}.json"
    out_path.write_text(json.dumps(record, indent=2) + "\n")
    print(out_path.relative_to(REPO_ROOT) if out_path.is_relative_to(REPO_ROOT) else out_path)


if __name__ == "__main__":
    main()
