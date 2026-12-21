#!/usr/bin/env bash
# Prefill on 76.76.26.248: eight external DP ranks, TP=1, NPU 0-7.
# Native 950DT recipe in vllm-ascend v0.30.0 DeepSeek-V4.1-Flash section 5.2.1.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
pd_runtime_env prefill
pd_require_model "$PD_LOCAL_MODEL"

export HCCL_BUFFSIZE=1024

ports=("$PD_PREFILL_DP_RPC_PORT")
for ((rank = 0; rank < PD_PREFILL_DP_SIZE; rank++)); do
  ports+=("$((PD_PREFILL_PORT_BASE + rank))")
done
for ((index = 0; index < PD_PREFILL_DP_SIZE * PD_PREFILL_TP_SIZE; index++)); do
  ports+=("$((PD_PREFILL_KV_PORT_BASE + index))")
done
pd_preflight "${ports[@]}"

spec_args=()
if [[ $PD_ENABLE_DSPARK == 1 ]]; then
  spec_args=(--speculative-config '{"method":"dspark","num_speculative_tokens":'"$PD_NUM_SPECULATIVE_TOKENS"',"enforce_eager":true}')
fi

pd_prefill_rank() {
  local rank=$1
  export ASCEND_RT_VISIBLE_DEVICES="$(pd_rank_devices "$rank" "$PD_PREFILL_TP_SIZE")"

  pd_run "prefill-rank$rank" "$PD_PYTHON" -m vllm.entrypoints.cli.main serve "$PD_LOCAL_MODEL" \
    --host "$PD_LOCAL_HOST" \
    --port "$((PD_PREFILL_PORT_BASE + rank))" \
    --data-parallel-size "$PD_PREFILL_DP_SIZE" \
    --data-parallel-size-local 1 \
    --data-parallel-rank "$rank" \
    --data-parallel-address "$PD_PREFILL_HOST" \
    --data-parallel-rpc-port "$PD_PREFILL_DP_RPC_PORT" \
    --tensor-parallel-size "$PD_PREFILL_TP_SIZE" \
    --enable-expert-parallel \
    --served-model-name "$PD_SERVED_MODEL_NAME" \
    --max-model-len "$PD_MAX_MODEL_LEN" \
    --max-num-batched-tokens "$PD_PREFILL_MAX_NUM_BATCHED_TOKENS" \
    --max-num-seqs "$PD_PREFILL_MAX_NUM_SEQS" \
    ${spec_args[@]+"${spec_args[@]}"} \
    --trust-remote-code \
    --block-size "$PD_BLOCK_SIZE" \
    --tokenizer-mode deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --gpu-memory-utilization "$PD_PREFILL_GPU_MEM_UTIL" \
    --quantization deepseek_v4_fp8 \
    --enable-prefix-caching \
    --enforce-eager \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --additional-config '{"enable_cpu_binding":true,"multistream_engram_overlap":false,"multistream_overlap_shared_expert":true,"multistream_dsv4_dsa_overlap":true}' \
    --kv-transfer-config '{"kv_connector":"MooncakeHybridConnector","kv_role":"kv_producer","kv_port":'"$PD_PREFILL_KV_PORT_BASE"',"kv_connector_extra_config":{"prefill":{"dp_size":'"$PD_PREFILL_DP_SIZE"',"tp_size":'"$PD_PREFILL_TP_SIZE"'},"decode":{"dp_size":'"$PD_DECODE_DP_SIZE"',"tp_size":'"$PD_DECODE_TP_SIZE"'}}}'
}

pd_run_ranks pd_prefill_rank "$PD_PREFILL_DP_SIZE"
