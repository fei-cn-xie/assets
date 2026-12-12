#!/usr/bin/env bash
# Cloud 1 (decode) — 76.76.26.233, NPU 8-15 as 1 DP x 8 TP.
#
# One engine process, the mirror image of cloud_p.sh: same flags except the KV
# role, the master / DP rpc ports, prefix caching off and the FULL_DECODE_ONLY
# ACL Graph. The consumer only connects out, so its kv_port base just has to
# stay clear of the producer's range.
#
# Flags follow the DeepSeek-V4.1-Flash A3 1P1D recipe: asynchronous scheduling,
# DSpark with five draft tokens (the draft runs eager), Engram tables in host
# memory without dp_shared_memory (one DP rank per host).
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_log_env
lwd_runtime_env
lwd_host_env decode
lwd_require_ucx_runtime

if ((LWD_DECODE_DP_SIZE != 1)); then
  printf '[lwd][preflight] ERROR: cloud_d.sh launches one engine; LWD_DECODE_DP_SIZE must be 1 (got %s)\n' "$LWD_DECODE_DP_SIZE" >&2
  exit 2
fi

export VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE=1

devices=$(lwd_rank_devices 0 "$LWD_DECODE_TP_SIZE")
export ASCEND_RT_VISIBLE_DEVICES="$devices"
unset HCCL_OP_EXPANSION_MODE
export HCCL_INTRA_ROCE_ENABLE="${HCCL_INTRA_ROCE_ENABLE:-1}"
export HCCL_BUFFSIZE=1800

ports=(
  "$LWD_DECODE_PORT_BASE"
  "$LWD_DECODE_DP_RPC_PORT"
  "$LWD_DECODE_CTRL_PORT_BASE"
  "$LWD_DECODE_DATA_PORT_BASE"
  "$LWD_DECODE_COORD_PORT_BASE"
)
for ((index = 0; index < LWD_DECODE_TP_SIZE; index++)); do
  ports+=("$((LWD_DECODE_KV_PORT_BASE + index))")
done
lwd_preflight "${ports[@]}"

lwd_run decode-rank0 "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve "$LWD_DECODE_MODEL" \
  --served-model-name "$LWD_SERVED_MODEL_NAME" \
  --master-addr "$LWD_DECODE_HOST" \
  --pipeline-parallel-size 1 \
  --api-server-count 1 \
  --max-model-len "$LWD_MAX_MODEL_LEN" \
  --gpu-memory-utilization "$LWD_DECODE_GPU_MEM_UTIL" \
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
  --port "$LWD_DECODE_PORT_BASE" \
  --data-parallel-size "$LWD_DECODE_DP_SIZE" \
  --data-parallel-size-local 1 \
  --data-parallel-address "$LWD_DECODE_HOST" \
  --data-parallel-rpc-port "$LWD_DECODE_DP_RPC_PORT" \
  --tensor-parallel-size "$LWD_DECODE_TP_SIZE" \
  --prefill-context-parallel-size 1 \
  --enable-expert-parallel \
  --additional-config.lwd_config.role cloud \
  --seed 1024 \
  --async-scheduling \
  --speculative-config.method dspark \
  --speculative-config.num_speculative_tokens "$LWD_NUM_SPECULATIVE_TOKENS" \
  --speculative-config.enforce_eager true \
  --engram-config '{"cpu_offload":true}' \
  --safetensors-load-strategy lazy \
  --master-port "$LWD_DECODE_MASTER_PORT_BASE" \
  --max-num-seqs "$LWD_DECODE_MAX_NUM_SEQS" \
  --max-num-batched-tokens "$LWD_DECODE_MAX_NUM_BATCHED_TOKENS" \
  --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-transfer-config.kv_connector MooncakeHybridConnector \
  --kv-transfer-config.kv_connector_extra_config.prefill.dp_size "$LWD_PREFILL_DP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.prefill.tp_size "$LWD_PREFILL_TP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.decode.dp_size "$LWD_DECODE_DP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.decode.tp_size "$LWD_DECODE_TP_SIZE" \
  --kv-transfer-config.kv_role kv_consumer \
  --kv-transfer-config.kv_port "$LWD_DECODE_KV_PORT_BASE" \
  --additional-config.lwd_config.instance_id 1 \
  --additional-config.ascend_compilation_config '{"enable_npugraph_ex":true,"enable_static_kernel":false}' \
  --additional-config.multistream_overlap_shared_expert true \
  --additional-config.recompute_scheduler_enable true
