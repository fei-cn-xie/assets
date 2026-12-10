#!/usr/bin/env bash
# Cloud 0 / prefill (76.76.26.245, NPU 0-3, TP=4 DP=1) — Mooncake kv_producer.
#
# Start this and cloud_d.sh before the proxy and the edge. The cloud binds its
# control listener (ctrl_port 6100) and, through the transport daemon in
# sidecar mode, its UCX data listener (data_port 7200) once the engine reaches
# worker init; it never waits for the edge. Its coordination endpoint
# (coord_port 8100) is the URL the proxy posts PD registrations to; that
# listener is started by the API server process, not by this command line.
#
# The producer binds one Mooncake handshake port per (dp, tp) pair, i.e.
# 14570-14573 with the defaults. The engine runs eager: a prefill stage never
# needs an ACL graph.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_runtime_env
lwd_host_env prefill
lwd_require_ucx_runtime
lwd_shared_args
lwd_cloud_http_args prefill
lwd_cloud_args prefill
lwd_kv_args prefill
lwd_model_preflight prefill
lwd_preflight "$LWD_PREFILL_PORT" "$LWD_PREFILL_MASTER_PORT" \
  "$LWD_PREFILL_CTRL_PORT" "$LWD_PREFILL_DATA_PORT" "$LWD_PREFILL_COORD_PORT" \
  $(lwd_kv_port_range "$LWD_PREFILL_KV_PORT" "$LWD_CLOUD_TP")

lwd_run "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve "$LWD_CLOUD_MODEL" \
  "${LWD_CLOUD_HTTP_ARGS[@]}" \
  --master-addr "$LWD_CLOUD_HOST" --master-port "$LWD_PREFILL_MASTER_PORT" \
  --pipeline-parallel-size 1 \
  --tensor-parallel-size "$LWD_CLOUD_TP" \
  --data-parallel-size "$LWD_CLOUD_DP" \
  --additional-config '{"enable_cpu_binding":true,"lwd_config":{"path":'"$(lwd_topology_json)"',"role":"cloud","instance_id":0}}' \
  "${LWD_KV_ARGS[@]}" \
  --served-model-name "$LWD_SERVED_MODEL_NAME" \
  "${LWD_SHARED_ARGS[@]}" \
  "${LWD_CLOUD_ARGS[@]}"
