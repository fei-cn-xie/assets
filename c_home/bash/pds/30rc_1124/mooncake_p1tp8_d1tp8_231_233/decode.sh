#!/usr/bin/env bash
# Decode engine — 76.76.26.233, NPU 8-15 as 1 DP x 8 TP.
#
# The mirror image of prefill.sh: same flags except the KV role, the master /
# DP rpc ports, prefix caching off and the FULL_DECODE_ONLY ACL Graph, plus
# --host 0.0.0.0 so the proxy on 231 can reach this API server across hosts.
# The consumer only connects out, so its kv_port base just has to stay clear of
# the producer's range.
#
# Flags follow the DeepSeek-V4.1-Flash A3 1P1D recipe: asynchronous scheduling,
# DSpark with five draft tokens (the draft runs eager), Engram tables in host
# memory without dp_shared_memory (one DP rank per host).
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
pd_log_env
pd_runtime_env
pd_host_env decode

if ((PD_DECODE_DP_SIZE != 1)); then
  printf '[pd][preflight] ERROR: decode.sh launches one engine; PD_DECODE_DP_SIZE must be 1 (got %s)\n' "$PD_DECODE_DP_SIZE" >&2
  exit 2
fi

devices=$(pd_rank_devices 0 "$PD_DECODE_TP_SIZE")
export ASCEND_RT_VISIBLE_DEVICES="$devices"
unset HCCL_OP_EXPANSION_MODE
export HCCL_INTRA_ROCE_ENABLE="${HCCL_INTRA_ROCE_ENABLE:-1}"
export HCCL_BUFFSIZE=1800

ports=("$PD_DECODE_PORT_BASE" "$PD_DECODE_DP_RPC_PORT")
for ((index = 0; index < PD_DECODE_TP_SIZE; index++)); do
  ports+=("$((PD_DECODE_KV_PORT_BASE + index))")
done
pd_preflight "${ports[@]}"

pd_run decode-rank0 "$PD_PYTHON" -m vllm.entrypoints.cli.main serve "$PD_DECODE_MODEL" \
  --served-model-name "$PD_SERVED_MODEL_NAME" \
  --master-addr "$PD_DECODE_HOST" \
  --pipeline-parallel-size 1 \
  --api-server-count 1 \
  --max-model-len "$PD_MAX_MODEL_LEN" \
  --gpu-memory-utilization "$PD_DECODE_GPU_MEM_UTIL" \
  --block-size "$PD_BLOCK_SIZE" \
  --quantization ascend \
  --tokenizer-mode deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --trust-remote-code \
  --additional-config.enable_cpu_binding true \
  --host 0.0.0.0 \
  --port "$PD_DECODE_PORT_BASE" \
  --data-parallel-size "$PD_DECODE_DP_SIZE" \
  --data-parallel-size-local 1 \
  --data-parallel-address "$PD_DECODE_HOST" \
  --data-parallel-rpc-port "$PD_DECODE_DP_RPC_PORT" \
  --tensor-parallel-size "$PD_DECODE_TP_SIZE" \
  --prefill-context-parallel-size 1 \
  --enable-expert-parallel \
  --seed 1024 \
  --async-scheduling \
  --speculative-config.method dspark \
  --speculative-config.num_speculative_tokens "$PD_NUM_SPECULATIVE_TOKENS" \
  --speculative-config.enforce_eager true \
  --engram-config '{"cpu_offload":true}' \
  --safetensors-load-strategy lazy \
  --master-port "$PD_DECODE_MASTER_PORT_BASE" \
  --max-num-seqs "$PD_DECODE_MAX_NUM_SEQS" \
  --max-num-batched-tokens "$PD_DECODE_MAX_NUM_BATCHED_TOKENS" \
  --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config.kv_connector MooncakeHybridConnector \
  --kv-transfer-config.kv_connector_extra_config.prefill.dp_size "$PD_PREFILL_DP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.prefill.tp_size "$PD_PREFILL_TP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.decode.dp_size "$PD_DECODE_DP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.decode.tp_size "$PD_DECODE_TP_SIZE" \
  --kv-transfer-config.kv_role kv_consumer \
  --kv-transfer-config.kv_port "$PD_DECODE_KV_PORT_BASE" \
  --additional-config.ascend_compilation_config '{"enable_npugraph_ex":true,"enable_static_kernel":false}' \
  --additional-config.multistream_overlap_shared_expert true \
  --additional-config.recompute_scheduler_enable true
