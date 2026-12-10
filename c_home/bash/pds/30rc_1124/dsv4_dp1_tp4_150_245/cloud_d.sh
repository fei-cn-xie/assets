#!/usr/bin/env bash
# Cloud 1 / decode (76.76.26.245, NPU 4-7, TP=4 DP=1) — Mooncake kv_consumer.
#
# Start this and cloud_p.sh before the proxy and the edge. Its coordination
# endpoint (coord_port 8101) is where the proxy registers the decode stage
# after P exported the KV cache. The consumer pulls the KV cache from the
# producer's handshake ports (14570-14573); its own kv_port base only has to
# stay clear of that range, and is checked defensively here.
#
# Unlike the prefill stage this engine captures an ACL graph for the decode
# steps (LWD_DECODE_CUDAGRAPH_MODE, default FULL_DECODE_ONLY); set that empty
# to start with --enforce-eager.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_runtime_env
lwd_host_env decode
lwd_require_ucx_runtime
lwd_shared_args
lwd_cloud_http_args decode
lwd_cloud_args decode
lwd_kv_args decode
lwd_model_preflight decode
lwd_preflight "$LWD_DECODE_PORT" "$LWD_DECODE_MASTER_PORT" \
  "$LWD_DECODE_CTRL_PORT" "$LWD_DECODE_DATA_PORT" "$LWD_DECODE_COORD_PORT" \
  $(lwd_kv_port_range "$LWD_DECODE_KV_PORT" "$LWD_CLOUD_TP")

lwd_run "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve "$LWD_CLOUD_MODEL" \
  "${LWD_CLOUD_HTTP_ARGS[@]}" \
  --master-addr "$LWD_CLOUD_HOST" --master-port "$LWD_DECODE_MASTER_PORT" \
  --pipeline-parallel-size 1 \
  --tensor-parallel-size "$LWD_CLOUD_TP" \
  --data-parallel-size "$LWD_CLOUD_DP" \
  --additional-config '{"enable_cpu_binding":true,"lwd_config":{"path":'"$(lwd_topology_json)"',"role":"cloud","instance_id":1}}' \
  "${LWD_KV_ARGS[@]}" \
  --served-model-name "$LWD_SERVED_MODEL_NAME" \
  "${LWD_SHARED_ARGS[@]}" \
  "${LWD_CLOUD_ARGS[@]}"
