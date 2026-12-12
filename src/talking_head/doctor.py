"""Live-stack diagnostic & smoke-test CLI (`talking-head-check`).

Probes your configured Mac (`heylookitsanllm` + STT/TTS) and RTX 4090
(`talking-head-renderer`) endpoints and prints an actionable status table
before you open the browser UI.

Usage:
    uv run talking-head-check --config talking-head.toml
    uv run talking-head-check --config talking-head.toml --probe-tts
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx

from talking_head.clients.heylook import (
    HeylookMessagesClient,
    build_heylook_headers,
    resolve_heylook_api_key,
    select_best_ane_embedding_model,
    select_best_tts_model,
    select_best_voice_model,
)
from talking_head.clients.tts import probe_tts_stream
from talking_head.config import AppConfig, load_config
from talking_head.tuner import (
    apply_runtime_profile,
    discard_tuned_overlay,
    overlay_stale_reasons,
    probe_local_gpu,
    resolve_runtime_profile,
)


@dataclass
class CheckResult:
    name: str
    status: str  # "OK" | "WARN" | "FAIL" | "MOCK"
    detail: str


def ws_url_to_http_health(ws_url: str) -> str:
    """Convert `ws://host:port/ws/render` -> `http://host:port/health`."""
    parsed = urlparse(ws_url)
    scheme = "https" if parsed.scheme == "wss" else "http"
    netloc = parsed.netloc or "127.0.0.1:8766"
    return f"{scheme}://{netloc}/health"


async def check_heylook(cfg: AppConfig) -> CheckResult:
    h = cfg.heylook
    if h.backend == "mock":
        return CheckResult("LLM (heylook)", "MOCK", "mock backend configured (offline)")

    key = resolve_heylook_api_key(h.api_key, h.api_key_file)
    headers = {"x-api-key": key} if key else {}
    base = h.base_url.rstrip("/")

    try:
        async with httpx.AsyncClient(base_url=base, headers=headers, timeout=5.0) as client:
            health = await client.get("/health")
            if health.status_code >= 400:
                return CheckResult(
                    "LLM (heylook)", "FAIL", f"{base}/health -> HTTP {health.status_code}"
                )

            caps_resp = await client.get("/v1/capabilities")
            if caps_resp.status_code == 401:
                return CheckResult(
                    "LLM (heylook)",
                    "FAIL",
                    f"401 auth_required at {base} (set [heylook].api_key or [heylook].api_key_file in config)",
                )
            if caps_resp.status_code == 503:
                return CheckResult(
                    "LLM (heylook)", "FAIL", f"503 at {base}/v1/capabilities: {caps_resp.text[:160]}"
                )
            server_ver = (
                caps_resp.json().get("server_version", "?") if caps_resp.status_code == 200 else "?"
            )

            # Query currently resident models if metrics route is available
            resident: list[str] = []
            try:
                met = await client.get("/v1/system/metrics")
                if met.status_code == 200:
                    models_map = met.json().get("models")
                    if isinstance(models_map, dict):
                        resident = list(models_map.keys())
            except Exception:
                pass

        hl_client = HeylookMessagesClient(h)
        try:
            infos = await hl_client.list_model_info()
        finally:
            await hl_client.aclose()

        chat_models = [m for m in infos if m.supports_chat]
        if not chat_models:
            return CheckResult(
                "LLM (heylook)",
                "FAIL",
                f"v{server_ver} reachable at {base}, but 0 chat-capable models found in /v1/models",
            )

        if h.model:
            target = h.model
            match = next((m for m in chat_models if m.id == target), None)
        else:
            match = select_best_voice_model(infos, resident=resident)
            target = match.id if match is not None else chat_models[0].id
        if match is None:
            ids = ", ".join(m.id for m in chat_models[:5])
            return CheckResult(
                "LLM (heylook)",
                "FAIL",
                f"Configured model {target!r} not in chat models ({ids})",
            )

        caps_str = ",".join(sorted(match.capabilities)) or "unreported"
        res_str = f"resident={resident}" if resident else "cold (will load on first turn)"
        spec_str = f" | spec={match.speculative_drafter}" if match.speculative_drafter else ""
        mka_str = (
            f" | keep_alive={match.metal_keep_alive_seconds}s"
            if match.metal_keep_alive_seconds is not None
            else ""
        )
        return CheckResult(
            "LLM (heylook)",
            "OK",
            f"v{server_ver} @ {base} | model={match.id} [{caps_str}]{spec_str}{mka_str} | {res_str}",
        )
    except Exception as exc:
        return CheckResult("LLM (heylook)", "FAIL", f"{base}: {exc}")


async def check_audio_endpoint(
    name: str,
    *,
    backend: str,
    base_url: str,
    model: str,
    api_key: str,
    api_key_file: str = "",
    fallback_api_key: str = "",
    fallback_api_key_file: str = "",
    probe_tts: bool = False,
    tts_voice: str = "default",
    tts_language: str = "",
    timeout_seconds: float = 15.0,
) -> CheckResult:
    if backend == "mock":
        return CheckResult(name, "MOCK", "mock backend configured (offline)")

    headers = build_heylook_headers(
        api_key,
        explicit_key_file=api_key_file,
        backend=backend,
        fallback_api_key=fallback_api_key,
        fallback_api_key_file=fallback_api_key_file,
    )

    base = base_url.rstrip("/")
    try:
        async with httpx.AsyncClient(base_url=base, headers=headers, timeout=timeout_seconds) as client:
            # Probe either /health or /v1/models (mlx_audio.server exposes /v1/models & /)
            reachable = False
            last_status = 0
            for path in ("/health", "/v1/models", "/"):
                r = await client.get(path)
                last_status = r.status_code
                if r.status_code == 401:
                    return CheckResult(name, "FAIL", f"401 auth_required at {base}{path}")
                if r.status_code < 400:
                    reachable = True
                    break

            if not reachable:
                return CheckResult(name, "FAIL", f"{base} unreachable (HTTP {last_status})")

            if not probe_tts:
                return CheckResult(name, "OK", f"{backend} @ {base} | model={model}")

        probe = await probe_tts_stream(
            base_url=base,
            model=model,
            voice=tts_voice,
            language=(tts_language or None) if backend == "heylook_audio" else None,
            headers=headers,
            timeout_seconds=timeout_seconds,
            read_full_stream=True,
        )
        if not probe.get("ok"):
            return CheckResult(
                name,
                "FAIL",
                f"POST /v1/audio/speech -> {probe.get('status_code')}: {probe.get('error', '')}",
            )
        ttfa_ms = probe.get("ttfa_ms")
        total_bytes = probe.get("total_bytes", 0)
        sr_hdr = probe.get("sample_rate_header", "(unspecified)")
        is_wav = bool(probe.get("is_wav"))
        fmt_note = (
            "WARN: RIFF/WAV header returned (strip-handled; prefer raw pcm)"
            if is_wav
            else "raw PCM16"
        )
        vc_hdr = probe.get("voice_cache")
        vc_note = f" | voice_cache={vc_hdr}" if vc_hdr else ""
        status = "WARN" if is_wav else "OK"
        return CheckResult(
            name,
            status,
            f"{base} | TTFA={ttfa_ms or 0:.0f} ms | {total_bytes} B | sr={sr_hdr} | {fmt_note}{vc_note}",
        )
    except Exception as exc:
        return CheckResult(name, "FAIL", f"{base}: {exc}")


async def check_renderer(cfg: AppConfig) -> CheckResult:
    r = cfg.renderer
    health_url = ws_url_to_http_health(r.ws_url)
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(health_url)
            if resp.status_code >= 400:
                return CheckResult(
                    "Renderer (4090)", "FAIL", f"{health_url} -> HTTP {resp.status_code}"
                )
            body = resp.json()
            backend = body.get("backend", "?")
            fps = body.get("target_fps", "?")
            vram = body.get("vram_mb")
            vram_s = f"{vram:.0f} MiB VRAM" if isinstance(vram, (int, float)) else "CPU/no-CUDA"
            pose_bank = body.get("pose_bank")
            pose_s = (
                f" | poses={pose_bank.get('size', 0)}/{pose_bank.get('capacity', 0)}"
                if isinstance(pose_bank, dict)
                else ""
            )
            return CheckResult(
                "Renderer (4090)",
                "OK",
                f"{health_url} | backend={backend} | {fps} FPS | {vram_s}{pose_s}",
            )
    except Exception as exc:
        return CheckResult("Renderer (4090)", "FAIL", f"{health_url}: {exc}")


async def check_tune_profile(cfg: AppConfig) -> CheckResult:
    """Verify whether a tuned overlay exists and still matches live capabilities."""
    if cfg.heylook.backend == "mock":
        return CheckResult("Tune profile", "MOCK", "mock mode (auto-tune skipped)")
    try:
        profile = await resolve_runtime_profile(cfg)
    except Exception as exc:
        return CheckResult("Tune profile", "WARN", f"unable to inspect live profile: {exc}")

    if not cfg.tune_meta:
        hint = f"model={profile.selected_model or '?'}"
        if profile.audio_on_heylook:
            hint += " | native heylook /v1/audio/* detected"
        return CheckResult(
            "Tune profile",
            "WARN",
            f"no talking-head.tuned.toml found ({hint}); run `talking-head-tune` to auto-tune",
        )
    tuned_at = cfg.tune_meta.get("tuned_at", "?")
    stale = overlay_stale_reasons(cfg, profile)
    if stale:
        return CheckResult(
            "Tune profile",
            "WARN",
            "overlay stale: " + "; ".join(stale) + " — re-run `talking-head-tune`",
        )
    if profile.drift_reasons:
        if profile.selected_model and profile.selected_model not in profile.resident_models:
            return CheckResult(
                "Tune profile",
                "OK",
                f"in sync (tuned_at={tuned_at}, model={profile.selected_model}, cold — drafter metadata verified once loaded)",
            )
        return CheckResult(
            "Tune profile",
            "WARN",
            "capabilities drifted: "
            + "; ".join(profile.drift_reasons)
            + " — re-run `talking-head-tune`",
        )
    return CheckResult(
        "Tune profile",
        "OK",
        f"in sync (fp={profile.fingerprint}, tuned_at={tuned_at}, model={profile.selected_model})",
    )


async def check_vision(cfg: AppConfig) -> CheckResult:
    """Verify local Tier-1 EmbeddingGemma 2 readiness + remote heylook multimodal capabilities."""
    v = cfg.vision
    if cfg.heylook.backend == "mock" and v.classifier_backend == "pixel_diff":
        return CheckResult("Vision / Tier-1", "MOCK", "mock mode (pixel_diff)")

    parts: list[str] = [f"classifier={v.classifier_backend}"]
    model_path = Path(v.embedding_model_path).expanduser()
    local_ready = model_path.is_dir()
    gpu = probe_local_gpu()

    if v.classifier_backend in ("auto", "local_cuda"):
        if local_ready:
            if gpu.available:
                vram_ok = gpu.free_vram_mb >= v.classifier_min_free_vram_mb
                parts.append(
                    f"local={v.embedding_model_path} ({gpu.name}, "
                    f"{gpu.free_vram_mb:.0f} MiB free{' OK' if vram_ok else ' LOW'})"
                )
            else:
                parts.append(f"local={v.embedding_model_path} (CPU fallback)")
        else:
            parts.append(f"local={v.embedding_model_path} (missing)")

    ane_id = ""
    remote_flags: list[str] = []
    if cfg.heylook.backend != "mock":
        hl_client = HeylookMessagesClient(cfg.heylook)
        try:
            infos = await hl_client.list_model_info()
            ane = select_best_ane_embedding_model(infos)
            if ane is not None:
                ane_id = ane.id
                parts.append(f"ane_failover={ane.id}")
            target = (
                next((m for m in infos if m.id == cfg.heylook.model), None)
                if cfg.heylook.model
                else select_best_voice_model(infos)
            )
            if target is not None:
                if target.supports_system_media:
                    remote_flags.append("system_media")
                if target.supports_video:
                    remote_flags.append("video")
                remote_flags.append(f"align={target.vision_patch_align_px}px")
            tts_match = (
                next((m for m in infos if m.id == cfg.tts.model), None)
                if cfg.tts.model
                else select_best_tts_model(
                    infos,
                    prefer_voice_cloning=bool(cfg.tts.ref_audio_path.strip()),
                )
            )
            if tts_match is not None and tts_match.supports_tts_prosody:
                remote_flags.append(f"tts_prosody({len(tts_match.tts_prosody_axes)})")
        except Exception as exc:
            parts.append(f"heylook_probe_err={exc}")
        finally:
            await hl_client.aclose()

    if remote_flags:
        parts.append("heylook=[" + ",".join(remote_flags) + "]")

    if v.classifier_backend == "pixel_diff":
        return CheckResult("Vision / Tier-1", "OK", " | ".join(parts))
    if v.classifier_backend == "heylook_ane":
        status = "OK" if ane_id else "WARN"
        return CheckResult("Vision / Tier-1", status, " | ".join(parts))
    if local_ready or ane_id:
        return CheckResult("Vision / Tier-1", "OK", " | ".join(parts))
    return CheckResult(
        "Vision / Tier-1",
        "WARN",
        " | ".join(parts) + " (falls back to pixel_diff until local checkpoint or coreai-ane is present)",
    )


async def run_checks(cfg: AppConfig, *, probe_tts: bool = False) -> list[CheckResult]:
    # Resolve Layer 1 on a working copy so STT/TTS probes target the actual auto-selected
    # install-local models (even without talking-head.tuned.toml or when it is stale), while
    # `check_tune_profile` still sees the original `cfg` to report overlay drift accurately.
    probe_cfg = cfg
    if cfg.heylook.backend != "mock" and cfg.orchestrator.auto_tune_runtime:
        try:
            working = cfg.model_copy(deep=True)
            working._explicit_fields = {k: set(v) for k, v in cfg._explicit_fields.items()}
            working._tuned_fields = {k: set(v) for k, v in cfg._tuned_fields.items()}
            working._config_path = cfg._config_path
            working._tuned_path = cfg._tuned_path
            prof = await resolve_runtime_profile(working)
            if overlay_stale_reasons(working, prof):
                discard_tuned_overlay(working)
                prof = await resolve_runtime_profile(working)
            apply_runtime_profile(working, prof)
            probe_cfg = working
        except Exception:
            probe_cfg = cfg

    return list(
        await asyncio.gather(
            check_heylook(probe_cfg),
            check_audio_endpoint(
                "STT",
                backend=probe_cfg.stt.backend,
                base_url=probe_cfg.stt.base_url,
                model=probe_cfg.stt.model,
                api_key=probe_cfg.stt.api_key,
                api_key_file=probe_cfg.stt.api_key_file,
                fallback_api_key=probe_cfg.heylook.api_key,
                fallback_api_key_file=probe_cfg.heylook.api_key_file,
                timeout_seconds=probe_cfg.stt.timeout_seconds,
            ),
            check_audio_endpoint(
                "TTS",
                backend=probe_cfg.tts.backend,
                base_url=probe_cfg.tts.base_url,
                model=probe_cfg.tts.model,
                api_key=probe_cfg.tts.api_key,
                api_key_file=probe_cfg.tts.api_key_file,
                fallback_api_key=probe_cfg.heylook.api_key,
                fallback_api_key_file=probe_cfg.heylook.api_key_file,
                probe_tts=probe_tts,
                tts_voice=probe_cfg.tts.voice,
                tts_language=probe_cfg.tts.language,
                timeout_seconds=probe_cfg.tts.timeout_seconds,
            ),
            check_vision(probe_cfg),
            check_renderer(probe_cfg),
            check_tune_profile(cfg),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify talking-head live endpoints (Mac + 4090)")
    parser.add_argument("--config", type=str, default=None, help="Path to talking-head.toml")
    parser.add_argument(
        "--probe-tts",
        action="store_true",
        help="Run a 2-word live streaming PCM16 TTS synthesis probe and measure TTFA",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    results = asyncio.run(run_checks(cfg, probe_tts=args.probe_tts))

    failed = False
    for r in results:
        print(f"[{r.status:4s}] {r.name:16s}  {r.detail}")
        if r.status == "FAIL":
            failed = True

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
