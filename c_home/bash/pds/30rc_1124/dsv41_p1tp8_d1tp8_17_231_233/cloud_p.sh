#!/usr/bin/env bash
# Cloud 0 (prefill) — 76.76.26.231, NPU 8-15 as 1 DP x 8 TP.
#
# One engine process. It binds its control listener (ctrl_port 6260), its UCX
# data listener (data_port 7260) and its coordination endpoint (coord_port
# 8460), and never waits for the edge. The producer binds one Mooncake
# handshake port per TP rank, 31000-31007.
#
# Flags follow the DeepSeek-V4.1-Flash A3 1P1D recipe: eager (a prefill stage
# never needs an ACL graph), prefix caching on, DSpark with five draft tokens.
# --engram-config keeps the Engram table in host memory. The recipe's
# dp_shared_memory is left out on purpose: it requires more than one DP or PCP
# rank per host, and this deployment runs one.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_log_env
lwd_runtime_env
lwd_host_env prefill
lwd_require_ucx_runtime

if ((LWD_PREFILL_DP_SIZE != 1)); then
  printf '[lwd][preflight] ERROR: cloud_p.sh launches one engine; LWD_PREFILL_DP_SIZE must be 1 (got %s)\n' "$LWD_PREFILL_DP_SIZE" >&2
  exit 2
fi

devices=$(lwd_rank_devices 0 "$LWD_PREFILL_TP_SIZE")
export ASCEND_RT_VISIBLE_DEVICES="$devices"
unset HCCL_OP_EXPANSION_MODE
export HCCL_INTRA_ROCE_ENABLE="${HCCL_INTRA_ROCE_ENABLE:-1}"
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV

ports=(
  "$LWD_PREFILL_PORT_BASE"
  "$LWD_PREFILL_DP_RPC_PORT"
  "$LWD_PREFILL_CTRL_PORT_BASE"
  "$LWD_PREFILL_DATA_PORT_BASE"
  "$LWD_PREFILL_COORD_PORT_BASE"
)
for ((index = 0; index < LWD_PREFILL_TP_SIZE; index++)); do
  ports+=("$((LWD_PREFILL_KV_PORT_BASE + index))")
done
lwd_preflight "${ports[@]}"

lwd_run prefill-rank0 "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve "$LWD_PREFILL_MODEL" \
  --served-model-name "$LWD_SERVED_MODEL_NAME" \
  --master-addr "$LWD_PREFILL_HOST" \
  --pipeline-parallel-size 1 \
  --api-server-count 1 \
  --max-model-len "$LWD_MAX_MODEL_LEN" \
  --gpu-memory-utilization "$LWD_PREFILL_GPU_MEM_UTIL" \
  --block-size "$LWD_BLOCK_SIZE" \
  --quantization ascend \
  --tokenizer-mode deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --trust-remote-code \
  --additional-config.enable_cpu_binding true \
  --additional-config.lwd_config.path "$LWD_TOPOLOGY" \
  --host 127.0.0.1 \
  --port "$LWD_PREFILL_PORT_BASE" \
  --data-parallel-size "$LWD_PREFILL_DP_SIZE" \
  --data-parallel-size-local 1 \
  --data-parallel-address "$LWD_PREFILL_HOST" \
  --data-parallel-rpc-port "$LWD_PREFILL_DP_RPC_PORT" \
  --tensor-parallel-size "$LWD_PREFILL_TP_SIZE" \
  --prefill-context-parallel-size 1 \
  --enable-expert-parallel \
  --additional-config.lwd_config.role cloud \
  --seed 1024 \
  --speculative-config.method dspark \
  --speculative-config.num_speculative_tokens "$LWD_NUM_SPECULATIVE_TOKENS" \
  --engram-config '{"cpu_offload":true}' \
  --safetensors-load-strategy lazy \
  --master-port "$LWD_PREFILL_MASTER_PORT_BASE" \
  --max-num-seqs "$LWD_PREFILL_MAX_NUM_SEQS" \
  --max-num-batched-tokens "$LWD_PREFILL_MAX_NUM_BATCHED_TOKENS" \
  --enforce-eager \
  --enable-prefix-caching \
  --kv-transfer-config.kv_connector MooncakeHybridConnector \
  --kv-transfer-config.kv_connector_extra_config.prefill.dp_size "$LWD_PREFILL_DP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.prefill.tp_size "$LWD_PREFILL_TP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.decode.dp_size "$LWD_DECODE_DP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.decode.tp_size "$LWD_DECODE_TP_SIZE" \
  --kv-transfer-config.kv_role kv_producer \
  --kv-transfer-config.kv_port "$LWD_PREFILL_KV_PORT_BASE" \
  --additional-config.lwd_config.instance_id 0 \
  --additional-config.enable_fused_mc2 1 \
  --additional-config.enable_dsa_cp true \
  --additional-config.enable_flashcomm1 true \
  --additional-config.enable_shared_expert_dp true
