"""Admin-only SQLite console routes (`/api/admin/sql/{schema,query,generate}`)."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request

from talking_head.clients.heylook import HeylookHTTPStatusError

from talking_head.db.admin_sql import (
    ADMIN_SQL_EXAMPLES,
    MAX_ROWS_HARD_LIMIT,
    AdminSqlAuthError,
    AdminSqlTimeoutError,
    AdminSqlValidationError,
    execute_admin_sql,
    introspect_schema,
)
from talking_head.orchestrator.routes.schemas import (
    AdminSqlGenerateRequest,
    AdminSqlQueryRequest,
)
from talking_head.orchestrator.services import AppServices
from talking_head.prompts import (
    ADMIN_SQL_SYSTEM,
    build_admin_sql_prompt,
    extract_sql_from_llm_output,
)


def register(app: FastAPI, s: AppServices) -> None:
    config = s.config
    repo = s.repo
    llm = s.llm
    calls = s.calls
    _require_admin = s.access._require_admin

    def _bump_memories_revision() -> None:
        repo.memories_revision += 1
        calls.on_memories_changed()

    @app.get("/api/admin/sql/schema")
    async def admin_sql_schema(request: Request) -> dict[str, Any]:
        _require_admin(request, "Admin role required to inspect database schema")
        schema = await asyncio.to_thread(introspect_schema, repo._db.db_path)
        schema.pop("compact_ddl", None)
        schema["allow_write_enabled"] = bool(config.storage.admin_sql_allow_write)
        schema["max_rows_limit"] = MAX_ROWS_HARD_LIMIT
        return schema

    @app.post("/api/admin/sql/query")
    async def admin_sql_query(request: Request, req: AdminSqlQueryRequest) -> dict[str, Any]:
        _require_admin(request, "Admin role required to run SQL queries")
        if req.allow_writes and not config.storage.admin_sql_allow_write:
            raise HTTPException(
                status_code=403,
                detail=(
                    "Admin SQL writes are disabled on this server "
                    "(set [storage].admin_sql_allow_write = true to enable)"
                ),
            )
        try:
            return await asyncio.to_thread(
                execute_admin_sql,
                repo._db,
                req.sql,
                allow_writes=bool(req.allow_writes),
                max_rows=req.max_rows,
                on_memories_mutated=_bump_memories_revision,
            )
        except AdminSqlValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except AdminSqlAuthError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except AdminSqlTimeoutError as exc:
            raise HTTPException(status_code=408, detail=str(exc)) from exc

    @app.post("/api/admin/sql/generate")
    async def admin_sql_generate(request: Request, req: AdminSqlGenerateRequest) -> dict[str, Any]:
        _require_admin(request, "Admin role required to generate SQL queries")
        if calls.any_busy():
            raise HTTPException(
                status_code=409,
                detail="A live call turn is in progress; retry SQL generation when idle",
            )
        question = (req.prompt or "").strip()
        if not question:
            raise HTTPException(status_code=400, detail="SQL generation prompt must not be empty")
        if len(question) > 2000:
            raise HTTPException(
                status_code=400,
                detail="SQL generation prompt must be 2000 characters or fewer",
            )

        effective_allow_writes = bool(req.allow_writes and config.storage.admin_sql_allow_write)
        schema = await asyncio.to_thread(introspect_schema, repo._db.db_path)
        user_prompt = build_admin_sql_prompt(
            question,
            schema_summary=str(schema.get("compact_ddl") or ""),
            examples=ADMIN_SQL_EXAMPLES,
            allow_writes=effective_allow_writes,
        )
        req_id = f"th-admin-sql-{uuid.uuid4().hex[:10]}"
        chunks: list[str] = []
        try:
            async for ev in llm.stream_turn(
                system_prompt=ADMIN_SQL_SYSTEM,
                messages=[{"role": "user", "content": user_prompt}],
                thinking_enabled=False,
                reasoning_effort=None,
                temperature=0.1,
                presence_penalty=0.0,
                max_tokens=768,
                request_id=req_id,
            ):
                if ev.kind == "text" and ev.text:
                    chunks.append(ev.text)
        except HeylookHTTPStatusError as exc:
            status = 503 if exc.status_code == 503 else 502
            raise HTTPException(status_code=status, detail=f"heylook SQL generation error: {exc}") from exc
        except (httpx.HTTPError, RuntimeError) as exc:
            raise HTTPException(status_code=502, detail=f"heylook SQL generation failed: {exc}") from exc
        sql = extract_sql_from_llm_output("".join(chunks))
        if not sql:
            raise HTTPException(status_code=502, detail="LLM returned an empty SQL response")
        return {
            "sql": sql,
            "model": config.heylook.model or "(auto)",
            "read_only_hint": not effective_allow_writes,
        }
