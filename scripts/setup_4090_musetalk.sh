#!/usr/bin/env bash
# Backward-compatible wrapper around scripts/setup_4090.sh for MuseTalk 1.5.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/setup_4090.sh" musetalk
