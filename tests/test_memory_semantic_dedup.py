"""Offline unit tests for Phase 1A (`007_memory_embeddings.sql` + semantic memory dedup/supersede)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np
import pytest

from talking_head.clients.embeddings import EmbeddingSpace, l2_normalize_rows
from talking_head.clients.heylook import LLMStreamEvent
from talking_head.db import BlobStore, Database, Repository
from talking_head.orchestrator.dreamer import MemoryDreamer
from talking_head.protocol import TurnMetrics


class _ScriptedLLM:
    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text

    async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
        yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id") or "dream-req")
        yield LLMStreamEvent(kind="text", text=self.reply_text)
        yield LLMStreamEvent(kind="done")

    async def abort_request(self, request_id: str) -> bool:
        _ = request_id
        return True


class _TableEmbedder:
    """Deterministic embedder returning prescribed unit vectors per exact fact text."""

    backend_name = "test_embedder"
    dimensions = 4
    prompt_name = "Retrieval-query"

    def __init__(self, vectors: dict[str, list[float]], *, should_fail: bool = False) -> None:
        self.vectors = vectors
        self.should_fail = should_fail
        self.calls: list[tuple[list[str], str | None]] = []

    def space_key(self) -> EmbeddingSpace:
        return EmbeddingSpace(model_id="embeddinggemma-2", runtime=self.backend_name, dimensions=4)

    async def embed_texts(
        self, texts: list[str], *, prompt_name: str | None = None, task: str | None = None
    ) -> np.ndarray:
        _ = prompt_name
        self.calls.append((list(texts), task))
        if self.should_fail:
            raise RuntimeError("embedder unavailable")
        rows = [np.asarray(self.vectors[t], dtype=np.float32) for t in texts]
        return l2_normalize_rows(np.stack(rows, axis=0))


def _seed_conversation(repo: Repository, char_id: str, profile_id: str) -> None:
    session_id = f"sess-{char_id[:8]}"
    repo.create_session(session_id=session_id, character_id=char_id, profile_id=profile_id)
    repo.record_turn(
        turn_id=f"turn-{char_id[:8]}-1",
        session_id=session_id,
        seq_num=1,
        character_version_id=None,
        trigger_kind="text",
        user_text="Hey, just updating you on things.",
        assistant_text="Got it, tell me more!",
        thinking_text="",
        status="completed",
        abort_reason=None,
        metrics=TurnMetrics(turn_id=f"turn-{char_id[:8]}-1", started_at_ms=0.0),
    )


def test_migration_007_and_repository_embedding_space_isolation(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    try:
        db.migrate()
        repo = Repository(db, BlobStore(tmp_path / "blobs", db))
        profile = repo.ensure_default_profile()
        char = repo.create_character(name="Tester", system_prompt="Be concise.")
        m1 = repo.add_memory(char["id"], fact_text="Has a golden retriever", profile_id=profile["id"])
        m2 = repo.add_memory(char["id"], fact_text="Lives in Austin", profile_id=profile["id"], pinned=True)

        v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype="<f4")
        v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype="<f4")
        repo.upsert_memory_embedding(
            m1["id"],
            model_id="embeddinggemma-2",
            runtime="local_cuda",
            dimensions=4,
            fact_text=m1["fact_text"],
            vector_blob=v1.tobytes(),
        )
        repo.upsert_memory_embedding(
            m1["id"],
            model_id="embeddinggemma-2",
            runtime="heylook_ane",
            dimensions=4,
            fact_text=m1["fact_text"],
            vector_blob=v2.tobytes(),
        )

        cuda_map = repo.list_memory_embeddings(
            char["id"],
            profile_id=profile["id"],
            model_id="embeddinggemma-2",
            runtime="local_cuda",
            dimensions=4,
        )
        ane_map = repo.list_memory_embeddings(
            char["id"],
            profile_id=profile["id"],
            model_id="embeddinggemma-2",
            runtime="heylook_ane",
            dimensions=4,
        )
        assert list(cuda_map.keys()) == [m1["id"]]
        assert list(ane_map.keys()) == [m1["id"]]
        assert np.allclose(np.frombuffer(cuda_map[m1["id"]][1], dtype="<f4"), v1)
        assert np.allclose(np.frombuffer(ane_map[m1["id"]][1], dtype="<f4"), v2)

        # Unpinned memory can be superseded; pinned memory is protected
        replacement = repo.add_memory(char["id"], fact_text="Has two golden retrievers", profile_id=profile["id"])
        sup = repo.supersede_memory(m1["id"], replacement["id"])
        assert sup is not None
        assert not sup["active"]
        assert sup["superseded_by_id"] == replacement["id"]

        assert repo.supersede_memory(m2["id"], replacement["id"]) is None
        active = repo.list_memories(char["id"], profile_id=profile["id"], active_only=True)
        active_ids = {row["id"] for row in active}
        assert m1["id"] not in active_ids
        assert m2["id"] in active_ids
        assert replacement["id"] in active_ids
    finally:
        db.close()


def test_dreamer_semantic_dedup_can_be_disabled_explicitly(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    try:
        db.migrate()
        repo = Repository(db, BlobStore(tmp_path / "blobs", db))
        profile = repo.ensure_default_profile()
        char = repo.create_character(name="DefaultOff", system_prompt="Be concise.")
        repo.add_memory(char["id"], fact_text="Drinks black coffee every morning", profile_id=profile["id"], category="preference")
        _seed_conversation(repo, char["id"], profile["id"])

        embedder = _TableEmbedder(
            {
                "Drinks black coffee every morning": [1.0, 0.0, 0.0, 0.0],
                "Always has black coffee in the morning": [0.99, 0.14, 0.0, 0.0],
            }
        )
        dreamer = MemoryDreamer(
            repo=repo,
            llm=_ScriptedLLM('<memory category="preference">Always has black coffee in the morning</memory>'),  # type: ignore[arg-type]
            model_getter=lambda: "mock-llm",
            is_busy_fn=lambda: False,
            embedder=embedder,
            semantic_dedup_enabled=False,
        )
        res = asyncio.run(dreamer.dream(char["id"], profile_id=profile["id"]))
        assert len(res["added"]) == 1
        assert res["superseded"] == []
        assert embedder.calls == []
    finally:
        db.close()


def test_orchestrator_app_wires_semantic_dedup_defaults(tmp_path: Path) -> None:
    """Production OrchestratorConfig enables skip-only dedup at 0.95 by default."""
    from talking_head.config import AppConfig
    from talking_head.orchestrator.app import create_orchestrator_app

    cfg = AppConfig().with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    dreamer = app.state.services.dreamer
    assert dreamer._semantic_dedup_enabled is True
    assert dreamer._dedup_supersede_enabled is False
    assert dreamer._dedup_skip_threshold == pytest.approx(0.95)


def test_dreamer_semantic_dedup_skip_supersede_pin_guard_and_category_guard(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    try:
        db.migrate()
        repo = Repository(db, BlobStore(tmp_path / "blobs", db))
        profile = repo.ensure_default_profile()
        char = repo.create_character(name="SemDedup", system_prompt="Be concise.")

        # 1) Existing fact for near-duplicate skip (>= 0.90)
        m_dup = repo.add_memory(char["id"], fact_text="Drinks pour-over coffee", profile_id=profile["id"], category="preference")
        # 2) Existing unpinned fact for same-category supersede ([0.85, 0.90))
        m_upd = repo.add_memory(char["id"], fact_text="Lives in Seattle", profile_id=profile["id"], category="fact")
        # 3) Existing PINNED fact in [0.85, 0.90) -> must NOT be superseded
        m_pin = repo.add_memory(char["id"], fact_text="Has a sister named Maya", profile_id=profile["id"], category="relationship", pinned=True)
        # 4) Existing fact in a DIFFERENT category in [0.85, 0.90) -> must NOT be superseded
        m_cat = repo.add_memory(char["id"], fact_text="Loves trail running", profile_id=profile["id"], category="preference")

        _seed_conversation(repo, char["id"], profile["id"])

        # Construct vectors with exact controlled cosine similarities:
        # cos([1, 0, 0, 0], [0.96, 0.28, 0, 0]) = 0.96 -> SKIP (>= 0.90)
        # cos([0, 1, 0, 0], [0, 0.87, 0.493, 0]) = 0.87 -> SUPERSEDE ([0.85, 0.90))
        # cos([0, 0, 1, 0], [0, 0, 0.87, 0.493]) = 0.87 -> PINNED -> keep both
        # cos([0, 0, 0, 1], [0.493, 0, 0, 0.87]) = 0.87 -> DIFF CATEGORY -> keep both
        vectors = {
            "Drinks pour-over coffee": [1.0, 0.0, 0.0, 0.0],
            "Enjoys pour-over coffee": [0.96, 0.28, 0.0, 0.0],
            "Lives in Seattle": [0.0, 1.0, 0.0, 0.0],
            "Moved to Austin": [0.0, 0.87, 0.49305, 0.0],
            "Has a sister named Maya": [0.0, 0.0, 1.0, 0.0],
            "Sister Maya just graduated": [0.0, 0.0, 0.87, 0.49305],
            "Loves trail running": [0.0, 0.0, 0.0, 1.0],
            "Ran a 10k trail race yesterday": [0.49305, 0.0, 0.0, 0.87],
        }
        embedder = _TableEmbedder(vectors)
        reply = "\n".join(
            [
                '<memory category="preference">Enjoys pour-over coffee</memory>',
                '<memory category="fact">Moved to Austin</memory>',
                '<memory category="relationship">Sister Maya just graduated</memory>',
                '<memory category="event">Ran a 10k trail race yesterday</memory>',
            ]
        )
        dreamer = MemoryDreamer(
            repo=repo,
            llm=_ScriptedLLM(reply),  # type: ignore[arg-type]
            model_getter=lambda: "mock-llm",
            is_busy_fn=lambda: False,
            embedder=embedder,
            semantic_dedup_enabled=True,
            dedup_supersede_enabled=True,
            dedup_skip_threshold=0.90,
            dedup_supersede_threshold=0.85,
        )

        res = asyncio.run(dreamer.dream(char["id"], profile_id=profile["id"]))
        # Every embed call used task="similarity" (SentenceSimilarity)
        assert embedder.calls
        assert all(task == "similarity" for _, task in embedder.calls)

        added_facts = [row["fact_text"] for row in res["added"]]
        assert "Enjoys pour-over coffee" not in added_facts
        assert "Moved to Austin" in added_facts
        assert "Sister Maya just graduated" in added_facts
        assert "Ran a 10k trail race yesterday" in added_facts
        assert res["skipped_duplicates"] == 1
        assert res["superseded"] == [m_upd["id"]]

        active = repo.list_memories(char["id"], profile_id=profile["id"], active_only=True)
        active_ids = {row["id"] for row in active}
        assert m_dup["id"] in active_ids
        assert m_upd["id"] not in active_ids  # superseded
        assert m_pin["id"] in active_ids      # pinned protected
        assert m_cat["id"] in active_ids      # cross-category protected

        # Active vectors were backfilled & upserted into memory_embeddings
        stored = repo.list_memory_embeddings(
            char["id"],
            profile_id=profile["id"],
            model_id="embeddinggemma-2",
            runtime="test_embedder",
            dimensions=4,
            active_only=True,
        )
        assert active_ids.issubset(set(stored.keys()))
    finally:
        db.close()


def test_dreamer_semantic_dedup_falls_back_gracefully_on_embedder_error(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    try:
        db.migrate()
        repo = Repository(db, BlobStore(tmp_path / "blobs", db))
        profile = repo.ensure_default_profile()
        char = repo.create_character(name="Fallback", system_prompt="Be concise.")
        _seed_conversation(repo, char["id"], profile["id"])

        embedder = _TableEmbedder({}, should_fail=True)
        dreamer = MemoryDreamer(
            repo=repo,
            llm=_ScriptedLLM('<memory category="fact">Plays acoustic guitar</memory>'),  # type: ignore[arg-type]
            model_getter=lambda: "mock-llm",
            is_busy_fn=lambda: False,
            embedder=embedder,
            semantic_dedup_enabled=True,
        )
        res = asyncio.run(dreamer.dream(char["id"], profile_id=profile["id"]))
        assert len(res["added"]) == 1
        assert res["added"][0]["fact_text"] == "Plays acoustic guitar"
        assert res["superseded"] == []
    finally:
        db.close()


def test_dreamer_dedup_supersede_defaults_off(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    try:
        db.migrate()
        repo = Repository(db, BlobStore(tmp_path / "blobs", db))
        profile = repo.ensure_default_profile()
        char = repo.create_character(name="SkipOnly", system_prompt="Be concise.")

        m_pizza = repo.add_memory(
            char["id"],
            fact_text="The caller loves pizza.",
            profile_id=profile["id"],
            category="preference",
        )
        _seed_conversation(repo, char["id"], profile["id"])

        # Stripped texts receive controlled cosines:
        # pizza vs spaghetti = 0.88 (below 0.95 skip, above 0.85 supersede -> must NOT supersede!)
        # pizza vs pizza_dup = 0.97 (above 0.95 skip -> MUST skip!)
        vectors = {
            "loves pizza.": [1.0, 0.0, 0.0, 0.0],
            "loves spaghetti.": [0.88, 0.47497, 0.0, 0.0],
            "really loves pizza.": [0.97, 0.24310, 0.0, 0.0],
        }
        embedder = _TableEmbedder(vectors)
        reply = "\n".join(
            [
                '<memory category="preference">The caller loves spaghetti.</memory>',
                '<memory category="preference">The caller really loves pizza.</memory>',
            ]
        )
        dreamer = MemoryDreamer(
            repo=repo,
            llm=_ScriptedLLM(reply),  # type: ignore[arg-type]
            model_getter=lambda: "mock-llm",
            is_busy_fn=lambda: False,
            embedder=embedder,
            semantic_dedup_enabled=True,
            # dedup_supersede_enabled defaults to False; skip defaults to 0.95
        )
        res = asyncio.run(dreamer.dream(char["id"], profile_id=profile["id"]))
        assert [row["fact_text"] for row in res["added"]] == ["The caller loves spaghetti."]
        assert res["skipped_duplicates"] == 1
        assert res["superseded"] == []

        active = repo.list_memories(char["id"], profile_id=profile["id"], active_only=True)
        active_ids = {row["id"] for row in active}
        assert m_pizza["id"] in active_ids
        assert len(active_ids) == 2
    finally:
        db.close()


def test_dreamer_strips_caller_prefix_for_embedding_only(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    try:
        db.migrate()
        repo = Repository(db, BlobStore(tmp_path / "blobs", db))
        profile = repo.ensure_default_profile()
        char = repo.create_character(name="PrefixStrip", system_prompt="Be concise.")

        repo.add_memory(
            char["id"],
            fact_text="The caller builds robots.",
            profile_id=profile["id"],
            category="fact",
        )
        _seed_conversation(repo, char["id"], profile["id"])

        vectors = {
            "builds robots.": [1.0, 0.0, 0.0, 0.0],
            "enjoys hiking.": [0.0, 1.0, 0.0, 0.0],
            "plays chess.": [0.0, 0.0, 1.0, 0.0],
        }
        embedder = _TableEmbedder(vectors)
        reply = "\n".join(
            [
                '<memory category="preference">The caller enjoys hiking.</memory>',
                '<memory category="fact">Caller plays chess.</memory>',
            ]
        )
        dreamer = MemoryDreamer(
            repo=repo,
            llm=_ScriptedLLM(reply),  # type: ignore[arg-type]
            model_getter=lambda: "mock-llm",
            is_busy_fn=lambda: False,
            embedder=embedder,
            semantic_dedup_enabled=True,
        )
        res = asyncio.run(dreamer.dream(char["id"], profile_id=profile["id"]))

        # Embedder only ever saw boilerplate-stripped strings
        embedded_all = [t for batch, _ in embedder.calls for t in batch]
        assert set(embedded_all) == {"builds robots.", "enjoys hiking.", "plays chess."}
        assert all(not t.lower().startswith(("the caller ", "caller ")) for t in embedded_all)

        # Stored facts in SQLite preserve original unstripped text verbatim
        stored_facts = {
            row["fact_text"]
            for row in repo.list_memories(char["id"], profile_id=profile["id"], active_only=True)
        }
        assert stored_facts == {
            "The caller builds robots.",
            "The caller enjoys hiking.",
            "Caller plays chess.",
        }
        assert [row["fact_text"] for row in res["added"]] == [
            "The caller enjoys hiking.",
            "Caller plays chess.",
        ]
    finally:
        db.close()
