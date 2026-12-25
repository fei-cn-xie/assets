#!/usr/bin/env bash
# Client-facing proxy for the edge/cloud deployment — 76.76.26.234:8650.
#
# IMPORTANT: this is NOT the standard Mooncake PD proxy used by the centralized
# packages next door. LWD routes by cloud instance and DP rank, so the proxy is
# the LWD control-plane one:
#
#   python -m vllm.v1.lwd_control.pd.proxy --config pd_proxy.json \
#       --topology pd_host_topology.yaml
#
# Its config (pd_proxy.json next to this script) lists one target per cloud DP,
# pointing at that DP's coord_port from pd_host_topology.yaml:
#   prefill dp0 -> 76.76.26.234:8460, decode dp0 -> 76.76.26.234:8470
#
# The proxy checks its routes against the topology while it starts, so the two
# files must be the ones the engines use. The edge reaches this proxy through
# the topology's edges[0].coordination.pd_proxy_url, so the host and port here
# must match that URL.
#
# Start it after both cloud engines are up and before the edge. No NPU, no UCX
# and no model are needed here.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_log_env

for file in "$LWD_PROXY_CONFIG" "$LWD_TOPOLOGY"; do
  if [[ ! -f $file ]]; then
    printf '[lwd][preflight] ERROR: %s not found (per-DP target list and topology for the LWD proxy)\n' "$file" >&2
    exit 5
  fi
done

lwd_preflight "$LWD_PROXY_PORT"

lwd_run proxy "$LWD_PYTHON" -m vllm.v1.lwd_control.pd.proxy \
  --config "$LWD_PROXY_CONFIG" \
  --topology "$LWD_TOPOLOGY" \
  --host "$LWD_PROXY_HOST" \
  --port "$LWD_PROXY_PORT"
