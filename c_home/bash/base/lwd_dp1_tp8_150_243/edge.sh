#!/usr/bin/env bash
# Edge (76.76.26.150, NPU 1, TP=1 DP=1) — the client-facing API on 9060.
#
# Start this LAST, after cloud.sh is up. The edge blocks inside worker init
# until the cloud's control and UCX listeners answer (605s per link), then
# waits for the cloud's scheduling limits (topology
# control_plane.handshake_timeout_s). lwd_wait_cloud_listeners polls both
# ports first, so a slow 280 GiB weight load on the cloud cannot eat the 605s
# link budget.
#
# The edge owns tokenization, embedding and sampling only: it builds zero
# transformer layers and never listens for LWD traffic, so the topology gives
# it no ctrl_port/data_port/coord_port.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_runtime_env
lwd_host_env edge
lwd_require_ucx_runtime
lwd_shared_args
lwd_edge_args
lwd_model_preflight edge
lwd_preflight "$LWD_EDGE_PORT"
lwd_wait_cloud_listeners

lwd_run "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve "$LWD_EDGE_MODEL" \
  --host 0.0.0.0 \
  --port "$LWD_EDGE_PORT" \
  --master-addr "$LWD_EDGE_HOST" --master-port "$LWD_EDGE_MASTER_PORT" \
  --pipeline-parallel-size 1 \
  --tensor-parallel-size "$LWD_EDGE_TP" \
  --data-parallel-size "$LWD_EDGE_DP" \
  --additional-config '{"enable_cpu_binding":true,"lwd_config":{"path":'"$(lwd_topology_json)"',"role":"edge","instance_id":0}}' \
  --served-model-name "$LWD_SERVED_MODEL_NAME" \
  "${LWD_SHARED_ARGS[@]}" \
  "${LWD_EDGE_ARGS[@]}"
