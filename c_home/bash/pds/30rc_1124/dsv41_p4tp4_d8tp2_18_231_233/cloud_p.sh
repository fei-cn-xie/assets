#!/usr/bin/env bash
# Cloud 0 (prefill) — 76.76.26.231, NPU 0-15 as 4 DP x 4 TP.
#
# The recipe's A3 prefill command, one `vllm serve` per DP rank (rank 0 owns
# NPU 0-3, rank 3 owns 12-15), plus the three lwd_config flags. Every rank
# passes the same kv_port base; the producer binds one handshake port per
# (dp, tp) pair, 30000-30015.
#
# The engine runs eager: a prefill stage never needs an ACL graph.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_log_env
lwd_runtime_env
lwd_host_env prefill
lwd_require_ucx_runtime

ports=("$LWD_PREFILL_DP_RPC_PORT")
for ((rank = 0; rank < LWD_PREFILL_DP_SIZE; rank++)); do
  ports+=(
    "$((LWD_PREFILL_PORT_BASE + rank))"
    "$((LWD_PREFILL_CTRL_PORT_BASE + rank))"
    "$((LWD_PREFILL_DATA_PORT_BASE + rank))"
    "$((LWD_PREFILL_COORD_PORT_BASE + rank))"
  )
done
for ((index = 0; index < LWD_PREFILL_DP_SIZE * LWD_PREFILL_TP_SIZE; index++)); do
  ports+=("$((LWD_PREFILL_KV_PORT_BASE + index))")
done
lwd_preflight "${ports[@]}"

lwd_prefill_rank() {
  local rank=$1 devices

  devices=$(lwd_rank_devices "$rank" "$LWD_PREFILL_TP_SIZE")
  export ASCEND_RT_VISIBLE_DEVICES="$devices"
  unset HCCL_OP_EXPANSION_MODE
  export HCCL_INTRA_ROCE_ENABLE="${HCCL_INTRA_ROCE_ENABLE:-1}"
  export HCCL_BUFFSIZE=1024
  export HCCL_OP_EXPANSION_MODE=AIV

  lwd_run "prefill-rank$rank" "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve "$LWD_PREFILL_MODEL" \
    --host 0.0.0.0 \
    --port "$((LWD_PREFILL_PORT_BASE + rank))" \
    --data-parallel-size "$LWD_PREFILL_DP_SIZE" \
    --data-parallel-rank "$rank" \
    --data-parallel-address "$LWD_PREFILL_HOST" \
    --data-parallel-rpc-port "$LWD_PREFILL_DP_RPC_PORT" \
    --tensor-parallel-size "$LWD_PREFILL_TP_SIZE" \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name "$LWD_SERVED_MODEL_NAME" \
    --max-model-len "$LWD_MAX_MODEL_LEN" \
    --max-num-batched-tokens "$LWD_PREFILL_MAX_NUM_BATCHED_TOKENS" \
    --max-num-seqs "$LWD_PREFILL_MAX_NUM_SEQS" \
    --speculative-config '{"num_speculative_tokens":'"$LWD_NUM_SPECULATIVE_TOKENS"',"method":"dspark"}' \
    --trust-remote-code \
    --block-size "$LWD_BLOCK_SIZE" \
    --tokenizer-mode deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --safetensors-load-strategy lazy \
    --gpu-memory-utilization "$LWD_PREFILL_GPU_MEM_UTIL" \
    --quantization ascend \
    --enforce-eager \
    --enable-prefix-caching \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --additional-config.enable_cpu_binding true \
    --additional-config.enable_fused_mc2 1 \
    --additional-config.enable_dsa_cp true \
    --additional-config.enable_flashcomm1 true \
    --additional-config.enable_shared_expert_dp true \
    --additional-config.lwd_config.path "$LWD_TOPOLOGY" \
    --additional-config.lwd_config.role cloud \
    --additional-config.lwd_config.instance_id 0 \
    --kv-transfer-config.kv_connector MooncakeHybridConnector \
    --kv-transfer-config.kv_role kv_producer \
    --kv-transfer-config.kv_port "$LWD_PREFILL_KV_PORT_BASE" \
    --kv-transfer-config.kv_connector_extra_config.prefill.dp_size "$LWD_PREFILL_DP_SIZE" \
    --kv-transfer-config.kv_connector_extra_config.prefill.tp_size "$LWD_PREFILL_TP_SIZE" \
    --kv-transfer-config.kv_connector_extra_config.decode.dp_size "$LWD_DECODE_DP_SIZE" \
    --kv-transfer-config.kv_connector_extra_config.decode.tp_size "$LWD_DECODE_TP_SIZE"
}

lwd_run_ranks lwd_prefill_rank "$LWD_PREFILL_DP_SIZE"
