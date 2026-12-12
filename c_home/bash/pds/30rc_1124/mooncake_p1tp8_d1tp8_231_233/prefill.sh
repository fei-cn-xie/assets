#!/usr/bin/env bash
# Prefill engine — 76.76.26.231, NPU 8-15 as 1 DP x 8 TP.
#
# Same flags as ../dsv41_p1tp8_d1tp8_17_231_233/cloud_p.sh, minus the three
# lwd_config flags, and with --host 0.0.0.0: the proxy on 231 reaches this API
# server directly, where the LWD proxy talked to a coordination port on
# loopback instead. The producer binds one Mooncake handshake port per TP rank,
# 31000-31007.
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
pd_log_env
pd_runtime_env
pd_host_env prefill

if ((PD_PREFILL_DP_SIZE != 1)); then
  printf '[pd][preflight] ERROR: prefill.sh launches one engine; PD_PREFILL_DP_SIZE must be 1 (got %s)\n' "$PD_PREFILL_DP_SIZE" >&2
  exit 2
fi

devices=$(pd_rank_devices 0 "$PD_PREFILL_TP_SIZE")
export ASCEND_RT_VISIBLE_DEVICES="$devices"
unset HCCL_OP_EXPANSION_MODE
export HCCL_INTRA_ROCE_ENABLE="${HCCL_INTRA_ROCE_ENABLE:-1}"
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV

ports=("$PD_PREFILL_PORT_BASE" "$PD_PREFILL_DP_RPC_PORT")
for ((index = 0; index < PD_PREFILL_TP_SIZE; index++)); do
  ports+=("$((PD_PREFILL_KV_PORT_BASE + index))")
done
pd_preflight "${ports[@]}"

pd_run prefill-rank0 "$PD_PYTHON" -m vllm.entrypoints.cli.main serve "$PD_PREFILL_MODEL" \
  --served-model-name "$PD_SERVED_MODEL_NAME" \
  --master-addr "$PD_PREFILL_HOST" \
  --pipeline-parallel-size 1 \
  --api-server-count 1 \
  --max-model-len "$PD_MAX_MODEL_LEN" \
  --gpu-memory-utilization "$PD_PREFILL_GPU_MEM_UTIL" \
  --block-size "$PD_BLOCK_SIZE" \
  --quantization ascend \
  --tokenizer-mode deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --trust-remote-code \
  --additional-config.enable_cpu_binding true \
  --host 0.0.0.0 \
  --port "$PD_PREFILL_PORT_BASE" \
  --data-parallel-size "$PD_PREFILL_DP_SIZE" \
  --data-parallel-size-local 1 \
  --data-parallel-address "$PD_PREFILL_HOST" \
  --data-parallel-rpc-port "$PD_PREFILL_DP_RPC_PORT" \
  --tensor-parallel-size "$PD_PREFILL_TP_SIZE" \
  --prefill-context-parallel-size 1 \
  --enable-expert-parallel \
  --seed 1024 \
  --speculative-config.method dspark \
  --speculative-config.num_speculative_tokens "$PD_NUM_SPECULATIVE_TOKENS" \
  --engram-config '{"cpu_offload":true}' \
  --safetensors-load-strategy lazy \
  --master-port "$PD_PREFILL_MASTER_PORT_BASE" \
  --max-num-seqs "$PD_PREFILL_MAX_NUM_SEQS" \
  --max-num-batched-tokens "$PD_PREFILL_MAX_NUM_BATCHED_TOKENS" \
  --enforce-eager \
  --enable-prefix-caching \
  --kv-transfer-config.kv_connector MooncakeHybridConnector \
  --kv-transfer-config.kv_connector_extra_config.prefill.dp_size "$PD_PREFILL_DP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.prefill.tp_size "$PD_PREFILL_TP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.decode.dp_size "$PD_DECODE_DP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.decode.tp_size "$PD_DECODE_TP_SIZE" \
  --kv-transfer-config.kv_role kv_producer \
  --kv-transfer-config.kv_port "$PD_PREFILL_KV_PORT_BASE" \
  --additional-config.enable_fused_mc2 1 \
  --additional-config.enable_dsa_cp true \
  --additional-config.enable_flashcomm1 true \
  --additional-config.enable_shared_expert_dp true
