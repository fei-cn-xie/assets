#!/usr/bin/env bash
# Edge (76.76.26.150, NPU 1, TP=1 DP=1) — the client-facing API on 9060.
#
# Start this LAST, after cloud_p.sh, cloud_d.sh and start_proxy.sh are up on
# 245. The edge blocks inside worker init until both clouds' control and UCX
# listeners answer (605s per link, 4 links), then waits for their scheduling
# limits (topology control_plane.handshake_timeout_s). lwd_wait_cloud_listeners
# polls every cloud port and the proxy first, so a slow 280 GiB weight load on
# a cloud cannot eat the 605s link budget.
#
# The edge owns tokenization, embedding and sampling only: it builds zero
# transformer layers, never listens for LWD traffic (no ctrl_port/data_port/
# coord_port in the topology) and carries no KV connector. PD requests are
# handed to the proxy named by edges[0].coordination.pd_proxy_url.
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
lwd_require_tenant_key
lwd_preflight "$LWD_EDGE_PORT" "$LWD_EDGE_MASTER_PORT"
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
