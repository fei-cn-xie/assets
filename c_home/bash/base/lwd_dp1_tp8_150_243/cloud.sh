#!/usr/bin/env bash
# Cloud (76.76.26.243, NPU 0-7, TP=8 DP=1) — every transformer layer.
#
# Start this FIRST. The cloud binds the control listener (ctrl_port 6100) and
# the UCX data listener (data_port 7200) before it loads weights and never
# waits for the edge; the edge is the side that blocks.
#
# Why DP=1: a non-PD topology requires the same DP count on both sides and the
# edge engine may only start with data-parallel-size 1
# (vllm/v1/engine/core.py:1338-1342), so the cloud is 1 DP x 8 TP.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_runtime_env
lwd_host_env cloud
lwd_require_ucx_runtime
lwd_shared_args
lwd_cloud_args
lwd_model_preflight cloud
lwd_preflight "$LWD_CLOUD_PORT" "$LWD_CLOUD_CTRL_PORT" "$LWD_CLOUD_DATA_PORT"

# --kv-transfer-config is deliberately absent: there is no P->D KV hand-off in
# a non-PD deployment, and the cloud rejects prefix caching together with a KV
# connector anyway (control_cloud_scheduler/lwd_cloud_engine.py:119-131).
lwd_run "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve "$LWD_CLOUD_MODEL" \
  --host 0.0.0.0 \
  --port "$LWD_CLOUD_PORT" \
  --master-addr "$LWD_CLOUD_HOST" --master-port "$LWD_CLOUD_MASTER_PORT" \
  --pipeline-parallel-size 1 \
  --tensor-parallel-size "$LWD_CLOUD_TP" \
  --data-parallel-size "$LWD_CLOUD_DP" \
  --additional-config '{"enable_cpu_binding":true,"lwd_config":{"path":'"$(lwd_topology_json)"',"role":"cloud","instance_id":0}}' \
  --served-model-name "$LWD_SERVED_MODEL_NAME" \
  "${LWD_SHARED_ARGS[@]}" \
  "${LWD_CLOUD_ARGS[@]}"
