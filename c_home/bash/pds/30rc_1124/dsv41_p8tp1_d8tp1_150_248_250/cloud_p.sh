#!/usr/bin/env bash
# Cloud 0 / prefill: 76.76.26.248, eight V2 external DP ranks, TP=1, NPU 0-7.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_log_env
lwd_runtime_env
lwd_host_env prefill
lwd_require_ucx_runtime prefill
lwd_require_model prefill

export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_BUFFSIZE=1024

ports=("$LWD_PREFILL_DP_RPC_PORT" "$LWD_PREFILL_MASTER_PORT")
for ((rank = 0; rank < LWD_PREFILL_DP_SIZE; rank++)); do
  ports+=(
    "$((LWD_PREFILL_PORT_BASE + rank))"
    "$((LWD_PREFILL_CTRL_PORT_BASE + rank))"
    "$((LWD_PREFILL_DATA_PORT_BASE + rank))"
    "$((LWD_PREFILL_COORD_PORT_BASE + rank))"
    "$((LWD_PREFILL_KV_PORT_BASE + rank))"
  )
done
lwd_preflight "${ports[@]}"

lwd_prefill_rank() {
  local rank=$1
  export ASCEND_RT_VISIBLE_DEVICES="$(lwd_rank_devices "$rank" "$LWD_PREFILL_TP_SIZE")"

  lwd_run "prefill-rank$rank" "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve "$LWD_PREFILL_MODEL" \
    --host 127.0.0.1 \
    --port "$((LWD_PREFILL_PORT_BASE + rank))" \
    --master-addr "$LWD_PREFILL_HOST" \
    --master-port "$LWD_PREFILL_MASTER_PORT" \
    --pipeline-parallel-size 1 \
    --data-parallel-size "$LWD_PREFILL_DP_SIZE" \
    --data-parallel-size-local 1 \
    --data-parallel-rank "$rank" \
    --data-parallel-address "$LWD_PREFILL_HOST" \
    --data-parallel-rpc-port "$LWD_PREFILL_DP_RPC_PORT" \
    --tensor-parallel-size "$LWD_PREFILL_TP_SIZE" \
    --enable-expert-parallel \
    --served-model-name "$LWD_SERVED_MODEL_NAME" \
    --max-model-len "$LWD_MAX_MODEL_LEN" \
    --max-num-batched-tokens "$LWD_PREFILL_MAX_NUM_BATCHED_TOKENS" \
    --max-num-seqs "$LWD_PREFILL_MAX_NUM_SEQS" \
    --gpu-memory-utilization "$LWD_PREFILL_GPU_MEM_UTIL" \
    --block-size "$LWD_BLOCK_SIZE" \
    --quantization deepseek_v4_fp8 \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --tokenizer-mode deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --trust-remote-code \
    --enable-prefix-caching \
    --enforce-eager \
    --additional-config '{"enable_cpu_binding":true,"multistream_engram_overlap":false,"multistream_overlap_shared_expert":true,"multistream_dsv4_dsa_overlap":true,"lwd_config":{"path":'"$(lwd_topology_json)"',"role":"cloud","instance_id":0}}' \
    --kv-transfer-config '{"kv_connector":"MooncakeHybridConnector","kv_role":"kv_producer","kv_port":'"$LWD_PREFILL_KV_PORT_BASE"',"kv_connector_extra_config":{"prefill":{"dp_size":8,"tp_size":1},"decode":{"dp_size":8,"tp_size":1}}}'
}

lwd_run_ranks lwd_prefill_rank "$LWD_PREFILL_DP_SIZE"
