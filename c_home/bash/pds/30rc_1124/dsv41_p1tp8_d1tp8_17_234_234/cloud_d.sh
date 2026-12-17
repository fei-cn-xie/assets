#!/usr/bin/env bash
# Cloud 1 (decode) — 76.76.26.234, NPU 8-15 as 1 DP x 8 TP.
#
# One engine process on the same host as prefill, on the other eight cards.
# Its API port is 7101 because prefill already holds 7100 here. The consumer
# only connects out, so its kv_port base just has to stay clear of the
# producer's range.
#
# Flags follow the DeepSeek-V4.1-Flash A3 1P1D recipe: asynchronous
# scheduling, prefix caching off, the FULL_DECODE_ONLY ACL Graph, DSpark with
# five draft tokens (the draft runs eager). --engram-config keeps the Engram
# table in host memory without dp_shared_memory (one DP rank per host).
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

devices=$(lwd_stage_devices "$LWD_DECODE_DEVICE_OFFSET" "$LWD_DECODE_TP_SIZE")
export ASCEND_RT_VISIBLE_DEVICES="$devices"
unset HCCL_OP_EXPANSION_MODE
export HCCL_INTRA_ROCE_ENABLE="${HCCL_INTRA_ROCE_ENABLE:-1}"
export HCCL_BUFFSIZE=1800

lwd_preflight \
  "$LWD_DECODE_PORT_BASE" \
  "$LWD_DECODE_CTRL_PORT_BASE" \
  "$LWD_DECODE_DATA_PORT_BASE" \
  "$LWD_DECODE_COORD_PORT_BASE"

lwd_run decode "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve "$LWD_DECODE_MODEL" \
  --host 0.0.0.0 \
  --port "$LWD_DECODE_PORT_BASE" \
  --data-parallel-size "$LWD_DECODE_DP_SIZE" \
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
  --engram-config '{"cpu_offload":true}' \
  --additional-config.enable_cpu_binding true \
  --additional-config.ascend_compilation_config '{"enable_npugraph_ex":true,"enable_static_kernel":false}' \
  --additional-config.multistream_overlap_shared_expert true \
  --additional-config.recompute_scheduler_enable true \
  --additional-config.lwd_config.path "$LWD_TOPOLOGY" \
  --additional-config.lwd_config.role cloud \
  --additional-config.lwd_config.instance_id 1
