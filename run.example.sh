#!/usr/bin/env bash
# Copy to `run.sh` (gitignored) and customize env defaults if desired:
#   cp run.example.sh run.sh && chmod +x run.sh
#
# Keep in sync with `talking-head.example.toml`, `talking-head-tune`, and CLI flags in
# `src/talking_head/{orchestrator/app.py,renderer/server.py,doctor.py,tuner.py,bench.py}`.
set -euo pipefail

cd "$(dirname "$0")"
CONFIG="${CONFIG:-talking-head.toml}"
HOST="${HOST:-}"
PORT="${PORT:-}"
UI_URL="${UI_URL:-}"
VENV_BIN="${VENV_BIN:-.venv/bin}"
export TORCHINDUCTOR_FX_GRAPH_CACHE="${TORCHINDUCTOR_FX_GRAPH_CACHE:-1}"

CMD="${1:-start}"
if [[ $# -gt 0 ]]; then
  shift
fi

require_config() {
  if [[ ! -f "$CONFIG" ]]; then
    echo "Missing config: $CONFIG (copy talking-head.example.toml to $CONFIG first)" >&2
    exit 1
  fi
}

# Read effective orchestrator & renderer bind addresses from CONFIG (+ sibling tuned overlay).
read_effective_endpoints() {
  "$VENV_BIN/python" - "$CONFIG" <<'PY' 2>/dev/null || echo "127.0.0.1 8765 127.0.0.1 8766"
import sys
from talking_head.config import load_config
cfg = load_config(sys.argv[1])
print(cfg.orchestrator.host, cfg.orchestrator.port, cfg.renderer.host, cfg.renderer.port)
PY
}

case "$CMD" in
  start)
    DEBUG_ARGS_REN=()
    DEBUG_ARGS_ORCH=()
    ORCH_HOST="$HOST"
    ORCH_PORT="$PORT"
    IN_PROCESS_RENDERER=0
    EXTRA_ORCH_ARGS=()
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --debug)
          mkdir -p logs
          DEBUG_ARGS_REN=(--log-level DEBUG --log-file logs/renderer.log)
          DEBUG_ARGS_ORCH=(--log-level DEBUG --log-file logs/orchestrator.log)
          shift
          ;;
        --host)
          [[ $# -ge 2 ]] || { echo "--host requires a value" >&2; exit 2; }
          ORCH_HOST="$2"
          shift 2
          ;;
        --host=*)
          ORCH_HOST="${1#--host=}"
          shift
          ;;
        --port)
          [[ $# -ge 2 ]] || { echo "--port requires a value" >&2; exit 2; }
          ORCH_PORT="$2"
          shift 2
          ;;
        --port=*)
          ORCH_PORT="${1#--port=}"
          shift
          ;;
        --config)
          [[ $# -ge 2 ]] || { echo "--config requires a path" >&2; exit 2; }
          CONFIG="$2"
          shift 2
          ;;
        --config=*)
          CONFIG="${1#--config=}"
          shift
          ;;
        --in-process-renderer)
          IN_PROCESS_RENDERER=1
          EXTRA_ORCH_ARGS+=("$1")
          shift
          ;;
        -*)
          echo "Unknown start option: $1 (try './run.sh help')" >&2
          exit 2
          ;;
        *)
          if [[ -f "$1" ]]; then
            CONFIG="$1"
          else
            echo "Unknown argument or missing config file: $1 (try './run.sh help')" >&2
            exit 2
          fi
          shift
          ;;
      esac
    done
    require_config

    read -r CFG_ORCH_HOST CFG_ORCH_PORT CFG_REN_HOST CFG_REN_PORT < <(read_effective_endpoints)
    EFF_HOST="${ORCH_HOST:-$CFG_ORCH_HOST}"
    EFF_PORT="${ORCH_PORT:-$CFG_ORCH_PORT}"
    if [[ -n "$ORCH_HOST" ]]; then
      EXTRA_ORCH_ARGS+=(--host "$ORCH_HOST")
    fi
    if [[ -n "$ORCH_PORT" ]]; then
      EXTRA_ORCH_ARGS+=(--port "$ORCH_PORT")
    fi

    REN_PID=""
    ORCH_PID=""
    cleanup() {
      trap - INT TERM EXIT
      [[ -n "$ORCH_PID" ]] && kill "$ORCH_PID" 2>/dev/null || true
      [[ -n "$REN_PID" ]] && kill "$REN_PID" 2>/dev/null || true
      wait 2>/dev/null || true
    }
    trap cleanup INT TERM EXIT

    DISPLAY_URL="${UI_URL:-http://${EFF_HOST}:${EFF_PORT}}"
    if [[ "$IN_PROCESS_RENDERER" -eq 1 ]]; then
      echo "Starting talking-head with in-process renderer (${EFF_HOST}:${EFF_PORT})..."
      echo "Config: ${CONFIG}  |  UI: ${DISPLAY_URL}  (Ctrl+C stops)"
    else
      echo "Starting FlashHead renderer (${CFG_REN_HOST}:${CFG_REN_PORT}) + talking-head (${EFF_HOST}:${EFF_PORT})..."
      echo "Config: ${CONFIG}  |  UI: ${DISPLAY_URL}  (Ctrl+C stops both)"
    fi
    if [[ ${#DEBUG_ARGS_ORCH[@]} -gt 0 ]]; then
      if [[ "$IN_PROCESS_RENDERER" -eq 1 ]]; then
        echo "Debug logging -> logs/orchestrator.log"
      else
        echo "Debug logging -> logs/renderer.log & logs/orchestrator.log"
      fi
    fi
    echo

    if [[ "$IN_PROCESS_RENDERER" -eq 0 ]]; then
      "$VENV_BIN/talking-head-renderer" --config "$CONFIG" ${DEBUG_ARGS_REN[@]+"${DEBUG_ARGS_REN[@]}"} &
      REN_PID=$!
    fi
    "$VENV_BIN/talking-head" --config "$CONFIG" ${DEBUG_ARGS_ORCH[@]+"${DEBUG_ARGS_ORCH[@]}"} ${EXTRA_ORCH_ARGS[@]+"${EXTRA_ORCH_ARGS[@]}"} &
    ORCH_PID=$!
    if [[ "$IN_PROCESS_RENDERER" -eq 1 ]]; then
      wait "$ORCH_PID"
    elif [[ "${BASH_VERSINFO[0]:-0}" -gt 4 || ( "${BASH_VERSINFO[0]:-0}" -eq 4 && "${BASH_VERSINFO[1]:-0}" -ge 3 ) ]]; then
      wait -n
    else
      wait
    fi
    ;;
  check|doctor)
    require_config
    exec "$VENV_BIN/talking-head-check" --config "$CONFIG" --probe-tts "$@"
    ;;
  tune)
    require_config
    exec "$VENV_BIN/talking-head-tune" --config "$CONFIG" "$@"
    ;;
  bench)
    require_config
    exec "$VENV_BIN/talking-head-bench" --config "$CONFIG" "$@"
    ;;
  cleanup)
    require_config
    exec "$VENV_BIN/talking-head-cleanup" --config "$CONFIG" "$@"
    ;;
  mock)
    MOCK_ARGS=()
    MOCK_HOST="$HOST"
    MOCK_PORT="$PORT"
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --debug)
          mkdir -p logs
          MOCK_ARGS+=(--log-level DEBUG --log-file logs/orchestrator.log)
          shift
          ;;
        --host)
          [[ $# -ge 2 ]] || { echo "--host requires a value" >&2; exit 2; }
          MOCK_HOST="$2"
          shift 2
          ;;
        --host=*)
          MOCK_HOST="${1#--host=}"
          shift
          ;;
        --port)
          [[ $# -ge 2 ]] || { echo "--port requires a value" >&2; exit 2; }
          MOCK_PORT="$2"
          shift 2
          ;;
        --port=*)
          MOCK_PORT="${1#--port=}"
          shift
          ;;
        *)
          MOCK_ARGS+=("$1")
          shift
          ;;
      esac
    done
    if [[ -n "$MOCK_HOST" ]]; then
      MOCK_ARGS+=(--host "$MOCK_HOST")
    fi
    if [[ -n "$MOCK_PORT" ]]; then
      MOCK_ARGS+=(--port "$MOCK_PORT")
    fi
    exec "$VENV_BIN/talking-head" --mock ${MOCK_ARGS[@]+"${MOCK_ARGS[@]}"}
    ;;
  help|-h|--help)
    cat <<'EOF'
Usage: ./run.sh [command] [options...]

Commands:
  start [--host IP] [--port N] [--config FILE] [--debug] [--in-process-renderer]
                   Start FlashHead renderer + orchestrator (default; Ctrl+C stops both).
                   --host / --port override [orchestrator] host/port in CONFIG.
                   --debug logs DEBUG output to logs/renderer.log & logs/orchestrator.log.
                   --in-process-renderer runs the renderer inside orchestrator without spawning a second daemon.
  check|doctor     Run stack health check (LLM, STT, streaming TTS, renderer, tune sync).
  tune [args...]   Re-probe live heylook latency/vision/TTS -> talking-head.tuned.toml
                   (forwards flags such as --model, --no-probe-vision, --no-probe-tts, --dry-run).
  bench [args...]  Run talking-head-bench against the live stack (e.g. --synthesize, --repeat 3).
  cleanup [args..] Inspect or prune unreferenced stored media (pass --delete to remove).
  mock [--host IP] [--port N] [--debug]
                   Run zero-GPU offline mock mode (defaults to http://127.0.0.1:8765).

Environment overrides:
  CONFIG=path/to/config.toml   Config file (default: talking-head.toml)
  HOST=0.0.0.0 PORT=8765       Orchestrator bind overrides (CLI --host/--port take precedence)
  UI_URL=https://example.com   Optional external UI URL printed in the startup banner
EOF
    ;;
  *)
    echo "Unknown command: $CMD (try './run.sh help')" >&2
    exit 2
    ;;
esac
