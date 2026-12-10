#!/usr/bin/env bash
# LWD PD proxy on the cloud host (76.76.26.245:8102).
#
# This is NOT the standard Mooncake PD proxy of a centralized deployment. LWD
# routes by cloud instance and DP rank, so the proxy is the LWD control-plane
# one (vllm/v1/lwd_control/pd/proxy.py):
#
#   python -m vllm.v1.lwd_control.pd.proxy --config pd_proxy.json
#
# Its config (pd_proxy.json next to this script) lists one target per cloud DP,
# pointing at that DP's coord_port from pd_host_topology.yaml:
#   prefill cloud 0 dp 0 -> 8100, decode cloud 1 dp 0 -> 8101
#
# The edge reaches this proxy through the topology's
# edges[0].coordination.pd_proxy_url, so the port here must match that URL
# (LWD_PROXY_PORT; check_topology.sh asserts it). The proxy only registers
# POST /v1/chat/completions: it has no /health and no /v1/models.
#
# Start it after both cloud engines are up and before the edge. No NPU, no UCX
# and no model are needed here.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

CONFIG="$SCRIPT_DIR/pd_proxy.json"
if [[ ! -f $CONFIG ]]; then
  lwd_error "$CONFIG not found (per-DP target list for the LWD proxy)"
  exit 5
fi

lwd_preflight "$LWD_PROXY_PORT"

lwd_run "$LWD_PYTHON" -m vllm.v1.lwd_control.pd.proxy \
  --config "$CONFIG" \
  --host 0.0.0.0 \
  --port "$LWD_PROXY_PORT"
