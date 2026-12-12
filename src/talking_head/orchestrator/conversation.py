"""Conversation persistence, ephemeral RAM history, and end-of-call memory extraction.

Owns the boundary between what stays in RAM and what is written to SQLite for one live call:
- Conversations stay ephemeral in RAM unless `save_conversations` is opted in.
- Opting in mid-call flushes the buffered RAM turns into one newly created DB session row.
- Switching characters, pressing "New conversation", or disconnecting ends the conversation row
  and schedules the background memory pass for the character whose conversation just ended.
- Privacy invariant: webcam images, audio, and video are never written to disk (`vision_blob_sha256=None`).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from talking_head.background import spawn
from talking_head.config import AppConfig
from talking_head.db import Repository
from talking_head.orchestrator.dreamer import MemoryDreamer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SessionSnapshot:
    """Current call metadata needed when lazily creating or updating a DB session row."""

    character_id: str | None
    character_version_id: str | None
    audio_env: str
    vision_mode: str
    transport_mode: str
    active_llm_model: str
    active_tts_model: str


class Conversation:
    """State machine for one conversation on a live call (rotated on switch / reset / delete)."""

    def __init__(
        self,
        *,
        db_session_id: str,
        profile_id: str,
        save_conversations: bool,
        repo: Repository,
        config: AppConfig,
        dreamer: MemoryDreamer,
        runtime_state: dict[str, Any],
        dream_tasks: set[asyncio.Task[Any]],
        snapshot_provider: Callable[[], SessionSnapshot],
        on_new_row: Callable[[], None] | None = None,
    ) -> None:
        self.db_session_id: str = db_session_id
        self.profile_id: str = profile_id
        self.save_conversations: bool = bool(save_conversations)
        self.db_session_created: bool = False
        self.completed_turns: int = 0
        self.recorded_turns: int = 0
        self.ephemeral_records: list[dict[str, Any]] = []
        self.dreamed_ephemeral_ids: set[str] = set()

        self._repo = repo
        self._config = config
        self._dreamer = dreamer
        self._runtime_state = runtime_state
        self._dream_tasks = dream_tasks
        self._snapshot = snapshot_provider
        self._on_new_row = on_new_row

    def ensure_db_session(self) -> None:
        """Create the SQLite `sessions` row once (only called when saving is enabled)."""
        if self.db_session_created:
            return
        snap = self._snapshot()
        self._repo.create_session(
            session_id=self.db_session_id,
            profile_id=self.profile_id,
            character_id=snap.character_id,
            character_version_id=snap.character_version_id,
            audio_env_preset=snap.audio_env or "speakers",
            vision_mode=snap.vision_mode,
            transport_mode=snap.transport_mode or "ws_pts",
            active_llm_model=snap.active_llm_model,
            active_tts_model=snap.active_tts_model,
            active_renderer=self._config.renderer.backend,
        )
        self.db_session_created = True

    def update_db_session(self, **fields: Any) -> None:
        """Update metadata on the persisted session row if one has been created."""
        if self.db_session_created:
            self._repo.update_session(self.db_session_id, **fields)

    def _persist_record_to_db(self, record: dict[str, Any]) -> None:
        # Privacy invariant: webcam images, audio, and video are never saved to disk.
        snap = self._snapshot()
        self._repo.record_turn(
            turn_id=record["turn_id"],
            session_id=self.db_session_id,
            seq_num=record["seq_num"],
            character_version_id=record.get("character_version_id") or snap.character_version_id,
            trigger_kind=record["trigger_kind"],
            user_text=record["user_text"],
            assistant_text=record["assistant_text"],
            thinking_text=record["thinking_text"],
            status=record["status"],
            abort_reason=record["abort_reason"],
            metrics=record["metrics"],
            vision_blob_sha256=None,
            vocal_cues=record.get("vocal_cues"),
        )

    def flush_ephemeral(self) -> None:
        """Create the DB session row and persist all buffered RAM turns in order."""
        self.ensure_db_session()
        if self.ephemeral_records:
            for rec in self.ephemeral_records:
                self._persist_record_to_db(rec)
            self.ephemeral_records.clear()

    def set_save_conversations(self, enabled: bool) -> None:
        want = bool(enabled)
        prev = self.save_conversations
        self.save_conversations = want
        if want and not prev:
            self.flush_ephemeral()

    async def record_turn(self, record: dict[str, Any]) -> None:
        """Record one completed/aborted turn (into SQLite if saving, else RAM ring buffer)."""
        self.recorded_turns += 1
        if record.get("status") == "completed" and record.get("trigger_kind") in (
            "voice",
            "text",
            "ptt",
        ):
            self.completed_turns += 1
        rec = dict(record)
        rec["character_version_id"] = self._snapshot().character_version_id
        if self.save_conversations:
            self.ensure_db_session()
            self._persist_record_to_db(rec)
        else:
            self.ephemeral_records.append(rec)
            if len(self.ephemeral_records) > 60:
                del self.ephemeral_records[:-60]

    def record_late_metrics(self, turn_id: str, values: dict[str, float]) -> None:
        """Attach client/delivery timings arriving after the turn row was saved."""
        if self.db_session_created:
            self._repo.update_turn_delivery(turn_id, values)

    def peek_ephemeral_turns(self, char_id: str) -> list[dict[str, Any]]:
        """Return undreamed RAM-only user/assistant turns for `char_id`."""
        if str(self._snapshot().character_id or "") != char_id:
            return []
        picked: list[dict[str, Any]] = []
        for rec in self.ephemeral_records:
            tid = str(rec.get("turn_id") or "")
            if tid in self.dreamed_ephemeral_ids:
                continue
            if (
                rec.get("status") == "completed"
                and rec.get("trigger_kind") in ("voice", "text", "ptt")
                and str(rec.get("user_text") or "").strip()
            ):
                picked.append(
                    {
                        "id": tid,
                        "session_id": self.db_session_id,
                        "user_text": str(rec.get("user_text") or ""),
                        "assistant_text": str(rec.get("assistant_text") or ""),
                    }
                )
        return picked

    def mark_ephemeral_dreamed(self, turn_ids: Iterable[str]) -> None:
        self.dreamed_ephemeral_ids.update(str(t) for t in turn_ids if t)

    def _schedule_dream(
        self, *, turns_override: list[dict[str, Any]] | None = None
    ) -> None:
        """Extract memories for the character of the conversation that just ended."""
        snap = self._snapshot()
        if (
            self._runtime_state.get("shutting_down")
            or not self._config.orchestrator.auto_dream_on_close
            or self.completed_turns <= 0
            or not snap.character_id
            or self._config.heylook.backend == "mock"
        ):
            return
        if turns_override is not None and not turns_override:
            return
        dream_char_id = str(snap.character_id)
        dream_pid = self.profile_id

        async def _bg_dream() -> None:
            try:
                await self._dreamer.dream(
                    dream_char_id,
                    profile_id=dream_pid,
                    job_type="session_close",
                    skip_if_busy=True,
                    turns_override=turns_override,
                )
            except Exception:
                logger.exception(
                    "Memory pass at conversation end failed char=%s", dream_char_id
                )

        t = spawn(_bg_dream(), name=f"memory-pass-{dream_char_id}")
        self._dream_tasks.add(t)
        t.add_done_callback(self._dream_tasks.discard)

    def end(self, *, skip_dream: bool = False) -> None:
        """Close the current conversation row (if saved) and kick off memory extraction."""
        snap = self._snapshot()
        ram_turns: list[dict[str, Any]] | None = None
        was_saved = self.db_session_created
        if not was_saved and snap.character_id:
            ram_turns = self.peek_ephemeral_turns(str(snap.character_id))
        self.ephemeral_records.clear()
        self.dreamed_ephemeral_ids.clear()
        if was_saved:
            self._repo.end_session(self.db_session_id)
            self.db_session_created = False
        if not skip_dream:
            if was_saved:
                self._schedule_dream()
            elif ram_turns:
                self._schedule_dream(turns_override=ram_turns)

    def begin(self, *, new_db_session_id: str | None = None) -> None:
        """Rotate to a brand-new conversation row and reset per-conversation counters."""
        self.db_session_id = new_db_session_id or uuid.uuid4().hex[:12]
        self.db_session_created = False
        self.ephemeral_records.clear()
        self.dreamed_ephemeral_ids.clear()
        self.completed_turns = 0
        self.recorded_turns = 0
        # Turn numbers count within one conversation row (B8). Only here, where a new row
        # exists, so a reused row can never see a number twice (UNIQUE(session_id, seq_num)).
        if self._on_new_row is not None:
            self._on_new_row()
        if self.save_conversations:
            self.ensure_db_session()

    def mark_deleted_in_db(self) -> None:
        """Clear local flags/buffers when the backing DB row was deleted externally."""
        self.db_session_created = False
        self.ephemeral_records.clear()
        self.dreamed_ephemeral_ids.clear()
