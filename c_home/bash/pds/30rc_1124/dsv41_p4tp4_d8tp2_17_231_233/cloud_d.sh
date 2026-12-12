#!/usr/bin/env bash
# Cloud 1 (decode) — 76.76.26.233, NPU 0-15 as 8 DP x 2 TP.
#
# The recipe's A3 decode command, one `vllm serve` per DP rank (rank 0 owns
# NPU 0,1 and rank 7 owns 14,15), plus the three lwd_config flags. The consumer
# only connects out, so its kv_port base just has to stay clear of the
# producer's range.
#
# Flags that differ from prefill: asynchronous scheduling, prefix caching off,
# the FULL_DECODE_ONLY ACL Graph and a draft model that runs eager.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_log_env
lwd_runtime_env
lwd_host_env decode
lwd_require_ucx_runtime

export VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE=1

ports=("$LWD_DECODE_DP_RPC_PORT")
for ((rank = 0; rank < LWD_DECODE_DP_SIZE; rank++)); do
  ports+=(
    "$((LWD_DECODE_PORT_BASE + rank))"
    "$((LWD_DECODE_CTRL_PORT_BASE + rank))"
    "$((LWD_DECODE_DATA_PORT_BASE + rank))"
    "$((LWD_DECODE_COORD_PORT_BASE + rank))"
  )
done
lwd_preflight "${ports[@]}"

lwd_decode_rank() {
  local rank=$1 devices

  devices=$(lwd_rank_devices "$rank" "$LWD_DECODE_TP_SIZE")
  export ASCEND_RT_VISIBLE_DEVICES="$devices"
  unset HCCL_OP_EXPANSION_MODE
  export HCCL_INTRA_ROCE_ENABLE="${HCCL_INTRA_ROCE_ENABLE:-1}"
  export HCCL_BUFFSIZE=1800

  lwd_run "decode-rank$rank" "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve "$LWD_DECODE_MODEL" \
    --host 0.0.0.0 \
    --port "$((LWD_DECODE_PORT_BASE + rank))" \
    --data-parallel-size "$LWD_DECODE_DP_SIZE" \
    --data-parallel-rank "$rank" \
    --data-parallel-address "$LWD_DECODE_HOST" \
    --data-parallel-rpc-port "$LWD_DECODE_DP_RPC_PORT" \
    --tensor-parallel-size "$LWD_DECODE_TP_SIZE" \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name "$LWD_SERVED_MODEL_NAME" \
    --max-model-len "$LWD_MAX_MODEL_LEN" \
    --max-num-batched-tokens "$LWD_DECODE_MAX_NUM_BATCHED_TOKENS" \
    --max-num-seqs "$LWD_DECODE_MAX_NUM_SEQS" \
    --async-scheduling \
    --block-size "$LWD_BLOCK_SIZE" \
    --no-enable-prefix-caching \
    --trust-remote-code \
    --tokenizer-mode deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --safetensors-load-strategy lazy \
    --gpu-memory-utilization "$LWD_DECODE_GPU_MEM_UTIL" \
    --quantization ascend \
    --speculative-config '{"num_speculative_tokens":'"$LWD_NUM_SPECULATIVE_TOKENS"',"method":"dspark","enforce_eager":true}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --kv-transfer-config.kv_connector MooncakeHybridConnector \
    --kv-transfer-config.kv_role kv_consumer \
    --kv-transfer-config.kv_port "$LWD_DECODE_KV_PORT_BASE" \
    --kv-transfer-config.kv_connector_extra_config.prefill.dp_size "$LWD_PREFILL_DP_SIZE" \
    --kv-transfer-config.kv_connector_extra_config.prefill.tp_size "$LWD_PREFILL_TP_SIZE" \
    --kv-transfer-config.kv_connector_extra_config.decode.dp_size "$LWD_DECODE_DP_SIZE" \
    --kv-transfer-config.kv_connector_extra_config.decode.tp_size "$LWD_DECODE_TP_SIZE" \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --additional-config.enable_cpu_binding true \
    --additional-config.ascend_compilation_config '{"enable_npugraph_ex":true,"enable_static_kernel":false}' \
    --additional-config.multistream_overlap_shared_expert true \
    --additional-config.recompute_scheduler_enable true \
    --additional-config.lwd_config.path "$LWD_TOPOLOGY" \
    --additional-config.lwd_config.role cloud \
    --additional-config.lwd_config.instance_id 1
}

lwd_run_ranks lwd_decode_rank "$LWD_DECODE_DP_SIZE"
