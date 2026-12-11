"""Latency summaries over recorded turns, shared by the telemetry API, the export script and the
bench, so all three report the same statistics the same way.

Percentiles, not just means: a voice call is judged by its slow turns, and a mean hides them.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Mapping
from typing import Any

# The latency fields worth summarising, in the order a turn experiences them. All are
# milliseconds; most count from the turn's start (`TurnMetrics._turn_t0`), see
# docs/SYSTEM_MAP.md "One turn, end to end" for which do not.
LATENCY_FIELDS: tuple[str, ...] = (
    "vad_endpoint_ms",
    "stt_ms",
    "llm_ttft_ms",
    "tts_first_audio_ms",
    "renderer_first_frame_ms",
    "delivery_first_frame_ms",
    "client_first_frame_ms",
    "e2e_turn_ms",
    "delivery_playback_end_ms",
    "client_playback_end_ms",
    "client_rtc_audio_jitter_ms",
    "client_rtc_video_jitter_ms",
)
PERCENTILES: tuple[int, ...] = (50, 90)


def percentile(sorted_vals: list[float], pct: int) -> float:
    """Inclusive-method percentile of an already sorted, non-empty list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    return statistics.quantiles(sorted_vals, n=100, method="inclusive")[pct - 1]


def latency_summary(
    rows: Iterable[Mapping[str, Any]], fields: Iterable[str] = LATENCY_FIELDS
) -> dict[str, dict[str, float]]:
    """`{field: {n, mean, p50, p90}}` for each field that has at least one value."""
    rows = list(rows)
    out: dict[str, dict[str, float]] = {}
    for field in fields:
        vals = sorted(float(r[field]) for r in rows if r.get(field) is not None)
        if not vals:
            continue
        out[field] = {
            "n": len(vals),
            "mean": round(statistics.fmean(vals), 1),
            **{f"p{p}": round(percentile(vals, p), 1) for p in PERCENTILES},
        }
    return out
