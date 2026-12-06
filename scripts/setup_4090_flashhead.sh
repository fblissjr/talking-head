#!/usr/bin/env bash
# Backward-compatible wrapper around scripts/setup_4090.sh for SoulX-FlashHead-1.3B Lite.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/setup_4090.sh" flashhead
