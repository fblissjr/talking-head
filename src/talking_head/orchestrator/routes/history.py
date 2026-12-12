"""Saved memories, memory extraction, conversations and turn telemetry."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request

from talking_head.db import ConflictError, NotFoundError
from talking_head.orchestrator.dreamer import DreamBusyError
from talking_head.orchestrator.routes.schemas import (
    DreamRequest,
    MemoryCreateRequest,
    MemoryPatchRequest,
)
from talking_head.orchestrator.services import AppServices

logger = logging.getLogger(__name__)


def register(app: FastAPI, s: AppServices) -> None:
    config = s.config
    repo = s.repo
    active_sessions = s.active_sessions
    resolved_data_dir = s.resolved_data_dir
    dreamer = s.dreamer
    _scoped_profile_id = s.access._scoped_profile_id
    _is_admin_profile = s.access._is_admin_profile
    _request_profile = s.access._request_profile
    _rotate_deleted_live_sessions = s.live_sessions._rotate_deleted_live_sessions

    @app.get("/api/characters/{character_id}/memories")
    async def list_character_memories(
        character_id: str, request: Request, profile_id: str = "family"
    ) -> dict[str, Any]:
        target_profile = _scoped_profile_id(request, profile_id)
        return {"memories": repo.list_memories(character_id, profile_id=target_profile)}

    @app.post("/api/characters/{character_id}/memories")
    async def create_character_memory(
        character_id: str, request: Request, req: MemoryCreateRequest
    ) -> dict[str, Any]:
        target_profile = _scoped_profile_id(request, req.profile_id)
        if repo.get_profile(target_profile) is None:
            raise HTTPException(status_code=404, detail=f"Profile not found: {target_profile}")
        try:
            return repo.add_memory(
                character_id,
                fact_text=req.fact_text,
                profile_id=target_profile,
                category=req.category,
                pinned=req.pinned,
            )
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/memories/{memory_id}")
    async def patch_memory(
        memory_id: str, request: Request, req: MemoryPatchRequest
    ) -> dict[str, Any]:
        existing_mem = repo.get_memory(memory_id)
        if existing_mem is None:
            raise HTTPException(status_code=404, detail=f"Memory not found: {memory_id}")
        if config.auth.mode == "trusted_proxy":
            caller = _request_profile(request)
            if not _is_admin_profile(caller) and str(existing_mem["profile_id"]) != str(caller["id"]):
                raise HTTPException(status_code=403, detail="Cannot edit another caller's memory")
        try:
            return repo.update_memory(
                memory_id,
                row_version=req.row_version,
                fact_text=req.fact_text,
                pinned=req.pinned,
                active=req.active,
            )
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.delete("/api/memories/{memory_id}")
    async def delete_memory(memory_id: str, request: Request) -> dict[str, Any]:
        existing_mem = repo.get_memory(memory_id)
        if existing_mem is None:
            raise HTTPException(status_code=404, detail=f"Memory not found: {memory_id}")
        caller = _request_profile(request)
        if config.auth.mode == "trusted_proxy" and not _is_admin_profile(caller):
            if str(existing_mem["profile_id"]) != str(caller["id"]):
                raise HTTPException(status_code=404, detail=f"Memory not found: {memory_id}")
        deleted = repo.delete_memory(memory_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Memory not found: {memory_id}")
        return {"deleted": True, "id": memory_id}

    @app.post("/api/characters/{character_id}/dream")
    async def dream_character_memories(
        character_id: str, request: Request, req: DreamRequest | None = None
    ) -> dict[str, Any]:
        target_profile = _scoped_profile_id(request, req.profile_id if req else None)
        if repo.get_profile(target_profile) is None:
            raise HTTPException(status_code=404, detail=f"Profile not found: {target_profile}")
        try:
            char = repo.get_character(character_id)
            if char is None:
                raise NotFoundError(character_id)
            res = await dreamer.dream(char["id"], profile_id=target_profile, job_type="manual")
            if res.get("skipped") and res.get("reason") == "no_new_turns":
                ephemeral_turns: list[dict[str, Any]] = []
                mark_callbacks: list[tuple[Any, list[str]]] = []
                for sess in list(active_sessions.values()):
                    if str(sess.get("profile_id") or "") != target_profile:
                        continue
                    peeker = sess.get("peek_ephemeral_turns")
                    marker = sess.get("mark_ephemeral_turns_dreamed")
                    if callable(peeker):
                        picked = peeker(str(char["id"]))
                        if picked:
                            ephemeral_turns.extend(picked)
                            if callable(marker):
                                mark_callbacks.append((marker, [str(t["id"]) for t in picked]))
                if ephemeral_turns:
                    res = await dreamer.dream(
                        char["id"],
                        profile_id=target_profile,
                        job_type="manual",
                        turns_override=ephemeral_turns,
                    )
                    if not res.get("error") and not res.get("deferred") and not res.get("skipped"):
                        for marker, ids in mark_callbacks:
                            marker(ids)
            return res
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except DreamBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/characters/{character_id}/dream-jobs")
    async def list_character_dream_jobs(
        character_id: str, request: Request, profile_id: str = "family"
    ) -> dict[str, Any]:
        target_profile = _scoped_profile_id(request, profile_id)
        return {"jobs": repo.list_dream_jobs(character_id, target_profile)}

    def _unlink_purged_blobs(rel_paths: list[str]) -> None:
        for rel in rel_paths:
            try:
                (resolved_data_dir / rel).unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Failed to unlink purged snapshot %s: %s", rel, exc)

    @app.get("/api/sessions")
    async def list_saved_sessions(
        request: Request,
        profile_id: str | None = None,
        character_id: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        target_profile = _scoped_profile_id(request, profile_id)
        rows = repo.list_sessions(
            profile_id=target_profile,
            character_id=character_id,
            include_empty=False,
            limit=limit,
        )
        return {"sessions": rows, "profile_id": target_profile}

    @app.delete("/api/sessions/{target_session_id}")
    async def delete_saved_session(target_session_id: str, request: Request) -> dict[str, Any]:
        existing_sess = repo.get_session(target_session_id)
        if existing_sess is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {target_session_id}")
        caller = _request_profile(request)
        if config.auth.mode == "trusted_proxy" and not _is_admin_profile(caller):
            if str(existing_sess["profile_id"]) != str(caller["id"]):
                raise HTTPException(status_code=404, detail=f"Session not found: {target_session_id}")
        await _rotate_deleted_live_sessions({target_session_id})
        res = repo.delete_sessions(session_ids=[target_session_id])
        _unlink_purged_blobs(res.pop("purged_blob_paths", []))
        return res

    @app.delete("/api/sessions")
    async def delete_saved_sessions(
        request: Request,
        profile_id: str | None = None,
        character_id: str | None = None,
    ) -> dict[str, Any]:
        target_profile = _scoped_profile_id(request, profile_id)
        rows = repo.list_sessions(
            profile_id=target_profile,
            character_id=character_id,
            include_empty=True,
            limit=200,
        )
        target_ids = {str(r["id"]) for r in rows}
        # Also catch active live sessions in case there are >200 historical rows.
        char_resolved = None
        if character_id:
            ch = repo.get_character(character_id)
            char_resolved = str(ch["id"]) if ch is not None else str(character_id)
        for sess in list(active_sessions.values()):
            if str(sess.get("profile_id") or "") != target_profile:
                continue
            st = sess.get("session_state") or {}
            if char_resolved is not None and str(st.get("character_id") or "") != char_resolved:
                continue
            if st.get("db_session_created") and st.get("db_session_id"):
                target_ids.add(str(st["db_session_id"]))
        await _rotate_deleted_live_sessions(target_ids)
        res = repo.delete_sessions(profile_id=target_profile, character_id=character_id)
        _unlink_purged_blobs(res.pop("purged_blob_paths", []))
        return res

    @app.get("/api/telemetry/turns")
    async def list_telemetry_turns(
        request: Request,
        limit: int = 50,
        session_id: str | None = None,
        q: str | None = None,
        trigger_kind: str | None = None,
    ) -> dict[str, Any]:
        capped = max(1, min(200, limit))
        caller = _request_profile(request)
        scoped_profile = None if _is_admin_profile(caller) else str(caller["id"])
        rows = repo.list_recent_turns(
            limit=capped,
            session_id=session_id,
            profile_id=scoped_profile,
            query=q,
            trigger_kind=trigger_kind,
        )
        return {"turns": rows, "summary": repo.summarize_turns(rows)}
