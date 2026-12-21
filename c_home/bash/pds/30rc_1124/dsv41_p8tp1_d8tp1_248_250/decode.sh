#!/usr/bin/env bash
# Decode on 76.76.26.250: eight external DP ranks, TP=1, NPU 0-7.
# The target uses FULL_DECODE_ONLY; the native 950DT DSpark draft allows graphs.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
pd_runtime_env decode
pd_require_model "$PD_LOCAL_MODEL"

export HCCL_BUFFSIZE=1600

ports=("$PD_DECODE_DP_RPC_PORT")
for ((rank = 0; rank < PD_DECODE_DP_SIZE; rank++)); do
  ports+=("$((PD_DECODE_PORT_BASE + rank))")
done
for ((index = 0; index < PD_DECODE_DP_SIZE * PD_DECODE_TP_SIZE; index++)); do
  ports+=("$((PD_DECODE_KV_PORT_BASE + index))")
done
pd_preflight "${ports[@]}"

spec_args=()
if [[ $PD_ENABLE_DSPARK == 1 ]]; then
  spec_args=(--speculative-config '{"method":"dspark","num_speculative_tokens":'"$PD_NUM_SPECULATIVE_TOKENS"',"enforce_eager":false}')
fi

pd_decode_rank() {
  local rank=$1
  export ASCEND_RT_VISIBLE_DEVICES="$(pd_rank_devices "$rank" "$PD_DECODE_TP_SIZE")"

  pd_run "decode-rank$rank" "$PD_PYTHON" -m vllm.entrypoints.cli.main serve "$PD_LOCAL_MODEL" \
    --host "$PD_LOCAL_HOST" \
    --port "$((PD_DECODE_PORT_BASE + rank))" \
    --data-parallel-size "$PD_DECODE_DP_SIZE" \
    --data-parallel-size-local 1 \
    --data-parallel-rank "$rank" \
    --data-parallel-address "$PD_DECODE_HOST" \
    --data-parallel-rpc-port "$PD_DECODE_DP_RPC_PORT" \
    --tensor-parallel-size "$PD_DECODE_TP_SIZE" \
    --enable-expert-parallel \
    --served-model-name "$PD_SERVED_MODEL_NAME" \
    --max-model-len "$PD_MAX_MODEL_LEN" \
    --max-num-batched-tokens "$PD_DECODE_MAX_NUM_BATCHED_TOKENS" \
    --max-num-seqs "$PD_DECODE_MAX_NUM_SEQS" \
    --block-size "$PD_BLOCK_SIZE" \
    --enable-prefix-caching \
    --trust-remote-code \
    --tokenizer-mode deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --gpu-memory-utilization "$PD_DECODE_GPU_MEM_UTIL" \
    --quantization deepseek_v4_fp8 \
    ${spec_args[@]+"${spec_args[@]}"} \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --kv-transfer-config '{"kv_connector":"MooncakeHybridConnector","kv_role":"kv_consumer","kv_port":'"$PD_DECODE_KV_PORT_BASE"',"kv_connector_extra_config":{"prefill":{"dp_size":'"$PD_PREFILL_DP_SIZE"',"tp_size":'"$PD_PREFILL_TP_SIZE"'},"decode":{"dp_size":'"$PD_DECODE_DP_SIZE"',"tp_size":'"$PD_DECODE_TP_SIZE"'}}}' \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --additional-config '{"enable_cpu_binding":true,"multistream_engram_overlap":true,"multistream_overlap_shared_expert":true,"multistream_dsv4_dsa_overlap":true,"combine_quant_mode":4,"scheduler_config":{"recompute_scheduler_enable":true}}'
}

pd_run_ranks pd_decode_rank "$PD_DECODE_DP_SIZE"
