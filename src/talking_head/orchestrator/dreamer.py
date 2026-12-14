"""Free-form Memory Dreaming (watermarked durable memory extraction on conversation end or manual trigger).

Calls heylook /v1/messages WITHOUT `response_format` and with `thinking_enabled=False`
so extraction completes quickly (<1 s) and never degrades creative prose or bypasses MTP,
while respecting heylook's single process-wide MLX generation gate (skipping/deferring
whenever any live voice/text turn is active).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from typing import Any, Awaitable, Callable

import numpy as np

from talking_head.clients.embeddings import EmbeddingSpace, l2_normalize_rows
from talking_head.clients.heylook import LLMClient
from talking_head.db.repository import NotFoundError, Repository
from talking_head.orchestrator.app_presets import (
    resolve_xml_default_max_tokens,
    translate_preset_params_for_stream_turn,
)
from talking_head.prompts import MEMORY_DREAM_SYSTEM, build_memory_dream_prompt

logger = logging.getLogger(__name__)

MAX_UNPARSEABLE_DREAM_RETRIES = 3

VALID_MEMORY_CATEGORIES: tuple[str, ...] = (
    "fact",
    "preference",
    "event",
    "inside_joke",
    "relationship",
)

_MEMORY_TAG_RE = re.compile(
    r"<memory(?:\s+category\s*=\s*[\"']?([a-zA-Z_]+)[\"']?)?\s*>(.*?)</memory>",
    re.IGNORECASE | re.DOTALL,
)
_BULLET_CAT_RE = re.compile(
    r"^\s*[-*]\s*\[([a-zA-Z_]+)\]\s*(.+?)\s*$"
)
_NORM_RE = re.compile(r"[^0-9a-zA-Z]+")
_CALLER_PREFIX_RE = re.compile(r"^\s*(?:the\s+)?caller\s+", re.IGNORECASE)


def _prepare_fact_for_embedding(text: str) -> str:
    """Strip leading 'The caller '/'Caller ' boilerplate for embedding only (never stored text)."""
    clean = str(text or "").strip()
    stripped = _CALLER_PREFIX_RE.sub("", clean, count=1).strip()
    return stripped or clean


class DreamBusyError(RuntimeError):
    """Raised when a live conversation turn is active during a manual dream request."""


def _normalize_fact(text: str) -> str:
    return _NORM_RE.sub(" ", text.strip().lower()).strip()


def is_explicit_no_memories(raw_text: str) -> bool:
    """True only when the model explicitly returned `<none/>` (and no `<memory` entries)."""
    text = (raw_text or "").strip().lower()
    return "<none" in text and "<memory" not in text


def parse_dream_memories(raw_text: str) -> list[tuple[str, str]]:
    """Leniently parse `<memory category="...">...</memory>` entries from free-form LLM output."""
    text = (raw_text or "").strip()
    if not text:
        return []
    has_memory_tag = "<memory" in text.lower()
    if "<none" in text.lower() and not has_memory_tag:
        return []

    raw_items: list[tuple[str, str]] = []
    for m in _MEMORY_TAG_RE.finditer(text):
        raw_items.append((m.group(1) or "fact", m.group(2)))

    if not raw_items:
        for line in text.splitlines():
            bm = _BULLET_CAT_RE.match(line)
            if bm:
                raw_items.append((bm.group(1), bm.group(2)))

    results: list[tuple[str, str]] = []
    seen_norms: set[str] = set()
    for raw_cat, raw_fact in raw_items:
        cat = raw_cat.strip().lower()
        if cat not in VALID_MEMORY_CATEGORIES:
            cat = "fact"
        fact = " ".join(raw_fact.split()).strip()
        if len(fact) < 4 or len(fact) > 240:
            continue
        norm = _normalize_fact(fact)
        if not norm or norm in seen_norms:
            continue
        seen_norms.add(norm)
        results.append((cat, fact))
        if len(results) >= 6:
            break
    return results


class MemoryDreamer:
    """Watermarked per-(character, profile) memory extractor guarded by live turn activity."""

    def __init__(
        self,
        *,
        repo: Repository,
        llm: LLMClient,
        model_getter: Callable[[], str | None],
        is_busy_fn: Callable[[], bool],
        prompt_getter: Callable[[], tuple[str, dict[str, Any]]] | None = None,
        before_dream_sync: Callable[[], Awaitable[None]] | None = None,
        default_thinking_budget: int = 0,
        max_unparseable_retries: int = MAX_UNPARSEABLE_DREAM_RETRIES,
        embedder: Any | None = None,
        semantic_dedup_enabled: bool = False,
        dedup_supersede_enabled: bool = False,
        dedup_skip_threshold: float = 0.95,
        dedup_supersede_threshold: float = 0.85,
    ) -> None:
        self._repo = repo
        self._llm = llm
        self._model_getter = model_getter
        self._is_busy_fn = is_busy_fn
        self._prompt_getter = prompt_getter
        self._before_dream_sync = before_dream_sync
        self._default_thinking_budget = int(default_thinking_budget or 0)
        self._max_unparseable_retries = max(1, int(max_unparseable_retries or 1))
        self._embedder = embedder
        self._semantic_dedup_enabled = bool(semantic_dedup_enabled)
        self._dedup_supersede_enabled = bool(dedup_supersede_enabled)
        self._dedup_skip_threshold = float(dedup_skip_threshold)
        self._dedup_supersede_threshold = min(
            float(dedup_supersede_threshold), float(dedup_skip_threshold)
        )
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._active_req_ids: set[str] = set()
        self._aborted_req_ids: set[str] = set()

    async def _embed_facts(self, texts: list[str]) -> tuple[EmbeddingSpace, np.ndarray]:
        """Embed short memory facts in one batch using the `similarity` task prompt."""
        assert self._embedder is not None
        prepared = [_prepare_fact_for_embedding(t) for t in texts]
        try:
            mat = await self._embedder.embed_texts(prepared, task="similarity")
        except TypeError:
            mat = await self._embedder.embed_texts(prepared)
        mat = l2_normalize_rows(np.asarray(mat, dtype=np.float32))
        actual_dim = int(mat.shape[-1]) if mat.ndim == 2 and mat.shape[-1] else 768
        space_fn = getattr(self._embedder, "space_key", None)
        if space_fn is not None:
            raw_space = space_fn()
            space = EmbeddingSpace(
                model_id=raw_space.model_id,
                runtime=raw_space.runtime,
                dimensions=actual_dim,
            )
        else:
            space = EmbeddingSpace(
                model_id="embeddinggemma-2",
                runtime=str(getattr(self._embedder, "backend_name", "unknown")),
                dimensions=actual_dim,
            )
        return space, mat

    async def _prepare_semantic_dedup(
        self,
        char_id: str,
        profile_id: str,
        existing: list[dict[str, Any]],
        candidates: list[tuple[str, str]],
    ) -> tuple[EmbeddingSpace, list[tuple[dict[str, Any], np.ndarray]], np.ndarray] | None:
        """Load/backfill active memory vectors and embed candidate facts; None on fallback."""
        if not self._semantic_dedup_enabled or self._embedder is None or not candidates:
            return None
        try:
            space, cand_mat = await self._embed_facts([fact for _, fact in candidates])
            cached = self._repo.list_memory_embeddings(
                char_id,
                profile_id=profile_id,
                model_id=space.model_id,
                runtime=space.runtime,
                dimensions=space.dimensions,
                active_only=True,
            )
            existing_vecs: list[tuple[dict[str, Any], np.ndarray]] = []
            missing: list[dict[str, Any]] = []
            for mem in existing:
                fact = str(mem["fact_text"]).strip()
                sha = hashlib.sha256(fact.encode("utf-8")).hexdigest()
                hit = cached.get(str(mem["id"]))
                if hit is not None and hit[0] == sha and len(hit[1]) == space.dimensions * 4:
                    vec = l2_normalize_rows(np.frombuffer(hit[1], dtype="<f4").copy())
                    existing_vecs.append((mem, vec))
                else:
                    missing.append(mem)
            if missing:
                backfill_space, backfill_mat = await self._embed_facts(
                    [str(m["fact_text"]).strip() for m in missing]
                )
                if backfill_space == space:
                    for mem, vec in zip(missing, backfill_mat):
                        vec32 = np.asarray(vec, dtype="<f4")
                        self._repo.upsert_memory_embedding(
                            str(mem["id"]),
                            model_id=space.model_id,
                            runtime=space.runtime,
                            dimensions=space.dimensions,
                            fact_text=str(mem["fact_text"]),
                            vector_blob=vec32.tobytes(),
                        )
                        existing_vecs.append((mem, vec32))
            return space, existing_vecs, cand_mat
        except Exception as exc:
            logger.warning("Semantic memory dedup skipped; falling back to exact match: %s", exc)
            return None

    async def abort_active(self) -> list[str]:
        """Cancel any in-flight background dream requests so live turns never hit B=1 503."""
        req_ids = list(self._active_req_ids)
        aborted: list[str] = []
        for req_id in req_ids:
            self._aborted_req_ids.add(req_id)
            try:
                await self._llm.abort_request(req_id)
                aborted.append(req_id)
            except Exception as exc:
                # The memory pass may keep heylook's generation slot during the live turn.
                logger.warning("Aborting memory pass request %s failed: %s", req_id, exc)
        return aborted

    def _lock_for(self, character_id: str, profile_id: str) -> asyncio.Lock:
        key = (character_id, profile_id)
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    async def dream(
        self,
        character_id: str,
        *,
        profile_id: str,
        job_type: str = "manual",
        skip_if_busy: bool = False,
        turns_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        char = self._repo.get_character(character_id)
        if char is None:
            raise NotFoundError(f"Character not found: {character_id}")
        if not char.get("memory_enabled", True):
            return {
                "skipped": True,
                "reason": "memory_disabled",
                "added": [],
                "skipped_duplicates": 0,
                "turns_scanned": 0,
            }

        if self._is_busy_fn():
            if skip_if_busy:
                return {
                    "skipped": True,
                    "reason": "live_turn_active",
                    "added": [],
                    "skipped_duplicates": 0,
                    "turns_scanned": 0,
                }
            raise DreamBusyError("Cannot dream memories while a live conversation turn is active")

        async with self._lock_for(char["id"], profile_id):
            if self._is_busy_fn():
                if skip_if_busy:
                    return {
                        "skipped": True,
                        "reason": "live_turn_active",
                        "added": [],
                        "skipped_duplicates": 0,
                        "turns_scanned": 0,
                    }
                raise DreamBusyError(
                    "Cannot dream memories while a live conversation turn is active"
                )

            ephemeral_mode = turns_override is not None
            if ephemeral_mode:
                turns = [
                    t
                    for t in (turns_override or [])
                    if str(t.get("user_text") or "").strip()
                ]
            else:
                cursor = self._repo.get_last_dream_cursor(char["id"], profile_id)
                turns = self._repo.list_undreamed_turns(
                    char["id"], profile_id, after_turn_id=cursor, limit=None
                )
            if not turns:
                return {
                    "skipped": True,
                    "reason": "no_new_turns",
                    "added": [],
                    "skipped_duplicates": 0,
                    "turns_scanned": 0,
                }

            if self._before_dream_sync is not None:
                try:
                    await self._before_dream_sync()
                except Exception as exc:
                    logger.debug("Pre-dream system preset sync retry failed: %s", exc)
                if self._is_busy_fn():
                    if skip_if_busy:
                        return {
                            "skipped": True,
                            "reason": "live_turn_active",
                            "added": [],
                            "skipped_duplicates": 0,
                            "turns_scanned": 0,
                        }
                    raise DreamBusyError(
                        "Cannot dream memories while a live conversation turn is active"
                    )

            model_id = self._model_getter()
            job = self._repo.create_dream_job(
                character_id=char["id"],
                profile_id=profile_id,
                job_type=job_type,
                model_id=model_id,
            )

            existing = self._repo.list_memories(char["id"], profile_id=profile_id, active_only=True)
            existing_norms = {_normalize_fact(str(m["fact_text"])) for m in existing}

            existing_lines = [
                f"- [{m['category']}] {m['fact_text']}" for m in existing
            ]
            transcript_lines: list[str] = []
            for t in turns:
                u = " ".join(str(t.get("user_text") or "").split())
                a = " ".join(str(t.get("assistant_text") or "").split())
                transcript_lines.append(f"Caller: {u}")
                if a:
                    transcript_lines.append(f"Character: {a}")

            dream_prompt = build_memory_dream_prompt(
                character_name=str(char["display_name"]),
                existing_lines=existing_lines,
                transcript_lines=transcript_lines,
            )

            dream_system = MEMORY_DREAM_SYSTEM
            dream_params: dict[str, Any] = {}
            if self._prompt_getter is not None:
                custom_system, custom_params = self._prompt_getter()
                if custom_system:
                    dream_system = custom_system
                dream_params = custom_params or {}
            dream_max_tokens = resolve_xml_default_max_tokens(
                self._llm,
                model_id,
                config_max_tokens=None,
                min_tokens=256,
                preset_params=dream_params,
                default_thinking_budget=self._default_thinking_budget,
            )
            dream_stream_kwargs = translate_preset_params_for_stream_turn(
                dream_params,
                preset_label="Talking Head System: Memory Dream",
                default_thinking_enabled=False,
                default_thinking_budget=self._default_thinking_budget,
                default_max_tokens=dream_max_tokens,
                min_max_tokens=128,
                max_max_tokens=2048,
                default_temperature=0.2,
            )

            chunks: list[str] = []
            req_id = f"th-dream-{job['id'][:8]}"
            self._active_req_ids.add(req_id)
            was_aborted = False
            try:
                # Free-form generation (never send response_format) with thinking disabled by default
                async for ev in self._llm.stream_turn(
                    system_prompt=dream_system,
                    messages=[{"role": "user", "content": dream_prompt}],
                    model=model_id,
                    request_id=req_id,
                    **dream_stream_kwargs,
                ):
                    if ev.kind == "text" and ev.text:
                        chunks.append(ev.text)
            except Exception as exc:
                err_str = str(exc)
                finished = self._repo.finish_dream_job(
                    job["id"],
                    status="failed",
                    error_text=err_str[:300],
                )
                logger.warning("Dream job %s failed: %s", job["id"], err_str)
                return {
                    "job": finished,
                    "deferred": "503" in err_str,
                    "error": err_str,
                    "added": [],
                    "skipped_duplicates": 0,
                    "turns_scanned": len(turns),
                }
            finally:
                was_aborted = req_id in self._aborted_req_ids
                self._active_req_ids.discard(req_id)
                self._aborted_req_ids.discard(req_id)

            if was_aborted:
                finished = self._repo.finish_dream_job(
                    job["id"],
                    status="failed",
                    error_text="aborted_by_live_turn",
                )
                return {
                    "job": finished,
                    "deferred": True,
                    "aborted": True,
                    "added": [],
                    "skipped_duplicates": 0,
                    "turns_scanned": len(turns),
                }

            raw_reply = "".join(chunks)
            parsed = parse_dream_memories(raw_reply)
            if not parsed and not is_explicit_no_memories(raw_reply):
                recent_jobs = self._repo.list_dream_jobs(
                    char["id"], profile_id, limit=self._max_unparseable_retries + 2
                )
                prior_unparseable = 0
                for prev in recent_jobs:
                    if str(prev.get("id")) == str(job["id"]):
                        continue
                    if prev.get("cursor_turn_id"):
                        break
                    if (
                        prev.get("status") == "failed"
                        and prev.get("error_text") == "unparseable_dream_reply"
                    ):
                        prior_unparseable += 1
                    else:
                        break

                if prior_unparseable + 1 >= self._max_unparseable_retries:
                    finished = self._repo.finish_dream_job(
                        job["id"],
                        status="failed",
                        cursor_turn_id=None if ephemeral_mode else str(turns[-1]["id"]),
                        error_text="unparseable_dream_reply_skipped",
                    )
                    logger.warning(
                        "Dream job %s produced unparseable output %d consecutive times (%d chars); advancing cursor past %d turns.",
                        job["id"],
                        prior_unparseable + 1,
                        len(raw_reply),
                        len(turns),
                    )
                    return {
                        "job": finished,
                        "deferred": False,
                        "skipped_unparseable": True,
                        "error": (
                            f"Model reply did not contain valid <memory> entries or <none/> "
                            f"after {self._max_unparseable_retries} attempts; advancing cursor."
                        ),
                        "added": [],
                        "skipped_duplicates": 0,
                        "turns_scanned": len(turns),
                    }

                finished = self._repo.finish_dream_job(
                    job["id"],
                    status="failed",
                    error_text="unparseable_dream_reply",
                )
                logger.warning(
                    "Dream job %s produced unparseable output (%d chars); keeping cursor.",
                    job["id"],
                    len(raw_reply),
                )
                return {
                    "job": finished,
                    "deferred": False,
                    "error": "Model reply did not contain <memory> entries or <none/>; turns kept for retry.",
                    "added": [],
                    "skipped_duplicates": 0,
                    "turns_scanned": len(turns),
                }

            last_turn = turns[-1]
            added: list[dict[str, Any]] = []
            superseded: list[str] = []
            skipped_dups = 0
            exact_candidates: list[tuple[str, str]] = []
            for category, fact_text in parsed:
                norm = _normalize_fact(fact_text)
                if not norm or norm in existing_norms:
                    skipped_dups += 1
                    continue
                existing_norms.add(norm)
                exact_candidates.append((category, fact_text))

            sem_state = await self._prepare_semantic_dedup(
                char["id"], profile_id, existing, exact_candidates
            )

            for idx, (category, fact_text) in enumerate(exact_candidates):
                supersede_target: dict[str, Any] | None = None
                cand_vec: np.ndarray | None = None
                if sem_state is not None:
                    space, existing_vecs, cand_mat = sem_state
                    cand_vec = np.asarray(cand_mat[idx], dtype="<f4")
                    best_sim = -1.0
                    best_mem: dict[str, Any] | None = None
                    for mem_row, vec in existing_vecs:
                        sim = float(np.dot(cand_vec, vec))
                        if sim > best_sim:
                            best_sim = sim
                            best_mem = mem_row
                    if best_mem is not None and best_sim >= self._dedup_skip_threshold:
                        skipped_dups += 1
                        continue
                    if (
                        self._dedup_supersede_enabled
                        and best_mem is not None
                        and best_sim >= self._dedup_supersede_threshold
                        and str(best_mem.get("category") or "fact") == category
                        and not bool(best_mem.get("pinned"))
                    ):
                        supersede_target = best_mem

                mem = self._repo.add_memory(
                    char["id"],
                    fact_text=fact_text,
                    profile_id=profile_id,
                    category=category,
                    source_session_id=None if ephemeral_mode else str(last_turn["session_id"]),
                    source_turn_id=None if ephemeral_mode else str(last_turn["id"]),
                )
                added.append(mem)

                if sem_state is not None and cand_vec is not None:
                    space, existing_vecs, _ = sem_state
                    if supersede_target is not None:
                        old_id = str(supersede_target["id"])
                        if self._repo.supersede_memory(old_id, str(mem["id"])) is not None:
                            superseded.append(old_id)
                            existing_vecs[:] = [
                                (m, v) for (m, v) in existing_vecs if str(m["id"]) != old_id
                            ]
                    self._repo.upsert_memory_embedding(
                        str(mem["id"]),
                        model_id=space.model_id,
                        runtime=space.runtime,
                        dimensions=space.dimensions,
                        fact_text=fact_text,
                        vector_blob=cand_vec.tobytes(),
                    )
                    existing_vecs.append((mem, cand_vec))

            finished = self._repo.finish_dream_job(
                job["id"],
                status="succeeded",
                cursor_turn_id=None if ephemeral_mode else str(last_turn["id"]),
            )
            return {
                "job": finished,
                "added": added,
                "superseded": superseded,
                "skipped_duplicates": skipped_dups,
                "turns_scanned": len(turns),
            }
