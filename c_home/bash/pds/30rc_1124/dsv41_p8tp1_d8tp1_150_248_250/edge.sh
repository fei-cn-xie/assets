#!/usr/bin/env bash
# Edge on 76.76.26.150, NPU 1, V1 TP=1 DP=1. Start this LAST.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_log_env
lwd_runtime_env
lwd_host_env edge
lwd_require_ucx_runtime edge
lwd_require_model edge
lwd_require_tenant_key
lwd_preflight "$LWD_EDGE_PORT" "$LWD_EDGE_MASTER_PORT"
lwd_wait_cloud_listeners

export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE=1
export ASCEND_RT_VISIBLE_DEVICES="$LWD_EDGE_DEVICES"
export HCCL_OP_EXPANSION_MODE=AIV

lwd_run edge "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve "$LWD_EDGE_MODEL" \
  --host 0.0.0.0 \
  --port "$LWD_EDGE_PORT" \
  --master-addr "$LWD_EDGE_HOST" \
  --master-port "$LWD_EDGE_MASTER_PORT" \
  --pipeline-parallel-size 1 \
  --data-parallel-size 1 \
  --tensor-parallel-size 1 \
  --served-model-name "$LWD_SERVED_MODEL_NAME" \
  --max-model-len "$LWD_MAX_MODEL_LEN" \
  --max-num-batched-tokens "$LWD_EDGE_MAX_NUM_BATCHED_TOKENS" \
  --max-num-seqs "$LWD_EDGE_MAX_NUM_SEQS" \
  --gpu-memory-utilization "$LWD_EDGE_GPU_MEM_UTIL" \
  --block-size "$LWD_BLOCK_SIZE" \
  --quantization ascend \
  --tokenizer-mode deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --safetensors-load-strategy lazy \
  --trust-remote-code \
  --enable-prefix-caching \
  --enforce-eager \
  --async-scheduling \
  --additional-config '{"enable_cpu_binding":true,"lwd_config":{"path":'"$(lwd_topology_json)"',"role":"edge","instance_id":0}}'
