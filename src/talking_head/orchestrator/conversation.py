"""Conversation persistence, ephemeral lifecycle, and end-of-call memory extraction.

Owns the single SQLite conversation store for one live call:
- Unsaved calls write to `sessions` and `turns` with `ephemeral = 1`, excluded from `/api/sessions`,
  `turns_fts`, and `/api/telemetry/turns` text, and purged + WAL-truncated at shutdown/startup.
- Toggling `save_conversations` mid-call atomically promotes (`ephemeral = 1 -> 0`) or demotes
  (`0 -> 1`) the current session and its turns without copying or dropping rows.
- Switching characters, pressing "New conversation", or disconnecting closes the session row and
  schedules the background memory pass for the character whose conversation just ended.
- Privacy invariant: webcam images, audio, and video are never written to disk.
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
        on_memories_added: Callable[[str], None] | None = None,
        dreamed_ephemeral_ids: set[str] | None = None,
    ) -> None:
        self.db_session_id: str = db_session_id
        self.profile_id: str = profile_id
        self.save_conversations: bool = bool(save_conversations)
        self.db_session_created: bool = False
        self.completed_turns: int = 0
        self.recorded_turns: int = 0
        self.dreamed_ephemeral_ids: set[str] = (
            dreamed_ephemeral_ids if dreamed_ephemeral_ids is not None else set()
        )

        self._repo = repo
        self._config = config
        self._dreamer = dreamer
        self._runtime_state = runtime_state
        self._dream_tasks = dream_tasks
        self._snapshot = snapshot_provider
        self._on_new_row = on_new_row
        self._on_memories_added = on_memories_added

    def ensure_db_session(self) -> None:
        """Create the SQLite `sessions` row once (`ephemeral=1` unless saving is opted in)."""
        if self.db_session_created:
            return
        snap = self._snapshot()
        self._repo.create_session(
            session_id=self.db_session_id,
            profile_id=self.profile_id,
            character_id=snap.character_id,
            character_version_id=snap.character_version_id,
            ephemeral=not self.save_conversations,
            audio_env_preset=snap.audio_env or "speakers",
            vision_mode=snap.vision_mode,
            transport_mode=snap.transport_mode or "ws_pts",
            active_llm_model=snap.active_llm_model,
            active_tts_model=snap.active_tts_model,
            active_stt_model=str(getattr(self._config.stt, "model", "") or ""),
            active_renderer=self._config.renderer.backend,
        )
        self.db_session_created = True

    def attach_resumed(
        self,
        *,
        db_session_id: str,
        ephemeral: bool,
        recorded_turns: int,
        completed_turns: int,
    ) -> None:
        """Bind this live call to a reopened SQLite conversation row on WS reconnect."""
        self.db_session_id = db_session_id
        self.save_conversations = not bool(ephemeral)
        self.db_session_created = True
        self.recorded_turns = max(0, int(recorded_turns))
        self.completed_turns = max(0, int(completed_turns))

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
            vocal_cues=record.get("vocal_cues"),
        )

    def set_save_conversations(self, enabled: bool) -> None:
        want = bool(enabled)
        self.save_conversations = want
        if want:
            if self.db_session_created:
                self._repo.promote_session_to_saved(self.db_session_id)
            else:
                self.ensure_db_session()
        elif self.db_session_created:
            self._repo.demote_session_to_ephemeral(self.db_session_id)

    async def record_turn(self, record: dict[str, Any]) -> None:
        """Record one completed/aborted turn into the single SQLite store (`ephemeral` or saved)."""
        self.recorded_turns += 1
        if record.get("status") == "completed" and record.get("trigger_kind") in (
            "voice",
            "text",
            "ptt",
        ):
            self.completed_turns += 1
        rec = dict(record)
        rec["character_version_id"] = self._snapshot().character_version_id
        self.ensure_db_session()
        self._persist_record_to_db(rec)

    def record_late_metrics(self, turn_id: str, values: dict[str, float]) -> None:
        """Attach client/delivery timings arriving after the turn row was saved."""
        if self.db_session_created:
            self._repo.update_turn_delivery(turn_id, values)

    def peek_ephemeral_turns(self, char_id: str) -> list[dict[str, Any]]:
        """Return undreamed ephemeral user/assistant turns for `char_id` from SQLite."""
        if self.save_conversations or not self.db_session_created:
            return []
        if str(self._snapshot().character_id or "") != char_id:
            return []
        rows = self._repo.list_session_turns(self.db_session_id, completed_only=True)
        picked: list[dict[str, Any]] = []
        for row in rows:
            tid = str(row.get("id") or "")
            if not tid or tid in self.dreamed_ephemeral_ids:
                continue
            picked.append(
                {
                    "id": tid,
                    "session_id": self.db_session_id,
                    "user_text": str(row.get("user_text") or ""),
                    "assistant_text": str(row.get("assistant_text") or ""),
                }
            )
        return picked

    def mark_ephemeral_dreamed(self, turn_ids: Iterable[str]) -> None:
        self.dreamed_ephemeral_ids.update(str(t) for t in turn_ids if t)

    def _schedule_dream(
        self,
        *,
        turns_override: list[dict[str, Any]] | None = None,
        mark_ephemeral: bool = True,
    ) -> None:
        """Extract memories for the character of the conversation that just ended."""
        snap = self._snapshot()
        if (
            self._runtime_state.get("shutting_down")
            or not self._config.orchestrator.auto_dream_on_close
            or self.completed_turns <= 0
            or not snap.character_id
        ):
            return
        if turns_override is not None and not turns_override:
            return
        dream_char_id = str(snap.character_id)
        dream_pid = self.profile_id

        async def _bg_dream() -> None:
            try:
                res = await self._dreamer.dream(
                    dream_char_id,
                    profile_id=dream_pid,
                    job_type="session_close",
                    skip_if_busy=True,
                    turns_override=turns_override,
                )
                if (
                    mark_ephemeral
                    and turns_override
                    and isinstance(res, dict)
                    and not res.get("error")
                    and not res.get("deferred")
                    and not res.get("skipped")
                ):
                    self.mark_ephemeral_dreamed(
                        [str(t.get("id") or "") for t in turns_override]
                    )
                if (
                    self._on_memories_added is not None
                    and isinstance(res, dict)
                    and int(res.get("added") or 0) > 0
                ):
                    self._on_memories_added(dream_char_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Memory pass at conversation end failed char=%s", dream_char_id
                )

        t = spawn(_bg_dream(), name=f"memory-pass-{dream_char_id}")
        self._dream_tasks.add(t)
        t.add_done_callback(self._dream_tasks.discard)

    def end(self, *, skip_dream: bool = False, mark_ephemeral: bool = True) -> None:
        """Close the current conversation row (keeping ephemeral rows until purge) and schedule dreaming."""
        snap = self._snapshot()
        ephemeral_turns: list[dict[str, Any]] | None = None
        was_created = self.db_session_created
        if was_created and not self.save_conversations and snap.character_id:
            ephemeral_turns = self.peek_ephemeral_turns(str(snap.character_id))
        if was_created:
            self._repo.end_session(self.db_session_id)
            self.db_session_created = False
        if not skip_dream and was_created:
            if self.save_conversations:
                self._schedule_dream()
            elif ephemeral_turns:
                self._schedule_dream(
                    turns_override=ephemeral_turns,
                    mark_ephemeral=mark_ephemeral,
                )

    def begin(self, *, new_db_session_id: str | None = None) -> None:
        """Rotate to a brand-new conversation row and reset per-conversation counters."""
        self.db_session_id = new_db_session_id or uuid.uuid4().hex[:12]
        self.db_session_created = False
        self.completed_turns = 0
        self.recorded_turns = 0
        # Turn numbers count within one conversation row (B8). Only here, where a new row
        # exists, so a reused row can never see a number twice (UNIQUE(session_id, seq_num)).
        if self._on_new_row is not None:
            self._on_new_row()
        if self.save_conversations:
            self.ensure_db_session()

    def mark_deleted_in_db(self) -> None:
        """Clear local flags when the backing DB row was deleted externally."""
        self.db_session_created = False
