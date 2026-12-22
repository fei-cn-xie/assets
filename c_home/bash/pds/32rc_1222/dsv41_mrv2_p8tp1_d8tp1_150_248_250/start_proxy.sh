#!/usr/bin/env bash
# LWD PD proxy on 76.76.26.248:8650. CPU only; start it after both clouds.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_log_env

if [[ ! -f $LWD_TOPOLOGY ]]; then
  lwd_error "$LWD_TOPOLOGY not found"
  exit 5
fi
if [[ ! -f $LWD_PROXY_CONFIG ]]; then
  lwd_error "$LWD_PROXY_CONFIG not found"
  exit 5
fi
lwd_preflight "$LWD_PROXY_PORT"

lwd_run proxy "$LWD_PYTHON" -m vllm.v1.lwd_control.pd.proxy \
  --config "$LWD_PROXY_CONFIG" \
  --topology "$LWD_TOPOLOGY" \
  --host "$LWD_PROXY_HOST" \
  --port "$LWD_PROXY_PORT"
