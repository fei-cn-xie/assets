#!/usr/bin/env bash
# Prefill engines — 76.76.26.231, NPU 0-15 as 4 DP x 4 TP.
#
# The recipe's A3 prefill command, one `vllm serve` per DP rank (rank 0 owns
# NPU 0-3, rank 3 owns 12-15). Every rank passes the same kv_port base; the
# producer binds one handshake port per (dp, tp) pair, 30000-30015.
#
# The engine runs eager: a prefill stage never needs an ACL graph.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
pd_log_env
pd_runtime_env
pd_host_env prefill

ports=("$PD_PREFILL_DP_RPC_PORT")
for ((rank = 0; rank < PD_PREFILL_DP_SIZE; rank++)); do
  ports+=("$((PD_PREFILL_PORT_BASE + rank))")
done
for ((index = 0; index < PD_PREFILL_DP_SIZE * PD_PREFILL_TP_SIZE; index++)); do
  ports+=("$((PD_PREFILL_KV_PORT_BASE + index))")
done
pd_preflight "${ports[@]}"

pd_prefill_rank() {
  local rank=$1 devices

  devices=$(pd_rank_devices "$rank" "$PD_PREFILL_TP_SIZE")
  export ASCEND_RT_VISIBLE_DEVICES="$devices"
  unset HCCL_OP_EXPANSION_MODE
  export HCCL_INTRA_ROCE_ENABLE="${HCCL_INTRA_ROCE_ENABLE:-1}"
  export HCCL_BUFFSIZE=1024
  export HCCL_OP_EXPANSION_MODE=AIV

  pd_run "prefill-rank$rank" "$PD_PYTHON" -m vllm.entrypoints.cli.main serve "$PD_PREFILL_MODEL" \
    --host 0.0.0.0 \
    --port "$((PD_PREFILL_PORT_BASE + rank))" \
    --data-parallel-size "$PD_PREFILL_DP_SIZE" \
    --data-parallel-rank "$rank" \
    --data-parallel-address "$PD_PREFILL_HOST" \
    --data-parallel-rpc-port "$PD_PREFILL_DP_RPC_PORT" \
    --tensor-parallel-size "$PD_PREFILL_TP_SIZE" \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name "$PD_SERVED_MODEL_NAME" \
    --max-model-len "$PD_MAX_MODEL_LEN" \
    --max-num-batched-tokens "$PD_PREFILL_MAX_NUM_BATCHED_TOKENS" \
    --max-num-seqs "$PD_PREFILL_MAX_NUM_SEQS" \
    --speculative-config '{"num_speculative_tokens":'"$PD_NUM_SPECULATIVE_TOKENS"',"method":"dspark"}' \
    --trust-remote-code \
    --block-size "$PD_BLOCK_SIZE" \
    --tokenizer-mode deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --safetensors-load-strategy lazy \
    --gpu-memory-utilization "$PD_PREFILL_GPU_MEM_UTIL" \
    --quantization ascend \
    --enforce-eager \
    --enable-prefix-caching \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --additional-config.enable_cpu_binding true \
    --additional-config.enable_fused_mc2 1 \
    --additional-config.enable_dsa_cp true \
    --additional-config.enable_flashcomm1 true \
    --additional-config.enable_shared_expert_dp true \
    --kv-transfer-config.kv_connector MooncakeHybridConnector \
    --kv-transfer-config.kv_role kv_producer \
    --kv-transfer-config.kv_port "$PD_PREFILL_KV_PORT_BASE" \
    --kv-transfer-config.kv_connector_extra_config.prefill.dp_size "$PD_PREFILL_DP_SIZE" \
    --kv-transfer-config.kv_connector_extra_config.prefill.tp_size "$PD_PREFILL_TP_SIZE" \
    --kv-transfer-config.kv_connector_extra_config.decode.dp_size "$PD_DECODE_DP_SIZE" \
    --kv-transfer-config.kv_connector_extra_config.decode.tp_size "$PD_DECODE_TP_SIZE"
}

pd_run_ranks pd_prefill_rank "$PD_PREFILL_DP_SIZE"
