#!/usr/bin/env bash
# Read-only A5 RootInfo validation. No model, NPU compute or service is started.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
set --
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_check_rootinfo
