#!/usr/bin/env bash
# Cloud 1 (decode) — 76.76.26.234, NPU 8-15 as 1 DP x 8 TP.
#
# One engine process on the same host as prefill, on the other eight cards.
# Its API port is 7101 because prefill already holds 7100 here. The consumer
# only connects out, so its kv_port base just has to stay clear of the
# producer's range.
#
# Flags follow the DeepSeek-V4.1-Flash A3 recipe of v0.32.0rc (section 5.1):
# asynchronous scheduling, the FULL_DECODE_ONLY ACL Graph, DSpark with five
# draft tokens, SWA bounded replay off. Prefix caching is off, as in every PD
# deployment of the recipe: the prompt KV arrives from prefill.
# The recipe's Engram, fused MC2 and shared-expert DP settings are changed for
# one DP rank per host, as in cloud_p.sh. The decode tail crosses the
# edge/cloud boundary as a token id (deployment.pd.decode_tail_token_id), the
# only mode in which a V2 decode cloud can restore the Engram lookback.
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

devices=$(lwd_stage_devices "$LWD_DECODE_DEVICE_OFFSET" "$LWD_DECODE_TP_SIZE")
export ASCEND_RT_VISIBLE_DEVICES="$devices"
# The A3 clouds of this repository run with RoCE inside the node; an
# exported value overrides this.
export HCCL_INTRA_ROCE_ENABLE="${HCCL_INTRA_ROCE_ENABLE:-1}"

lwd_preflight \
  "$LWD_DECODE_PORT_BASE" \
  "$LWD_DECODE_CTRL_PORT_BASE" \
  "$LWD_DECODE_DATA_PORT_BASE" \
  "$LWD_DECODE_COORD_PORT_BASE"

lwd_run decode "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve "$LWD_DECODE_MODEL" \
  --host 127.0.0.1 \
  --port "$LWD_DECODE_PORT_BASE" \
  --master-addr "$LWD_DECODE_HOST" \
  --master-port "$LWD_DECODE_MASTER_PORT" \
  --pipeline-parallel-size 1 \
  --api-server-count 1 \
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
  --no-swa-bounded-replay \
  --trust-remote-code \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --safetensors-load-strategy lazy \
  --gpu-memory-utilization "$LWD_DECODE_GPU_MEM_UTIL" \
  --quantization ascend \
  --speculative-config '{"method":"dspark","num_speculative_tokens":'"$LWD_NUM_SPECULATIVE_TOKENS"'}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --engram-config '{"cpu_offload":true}' \
  --additional-config.enable_cpu_binding true \
  --additional-config.enable_fused_mc2 0 \
  --additional-config.enable_flashcomm1 false \
  --additional-config.enable_shared_expert_dp false \
  --additional-config.ascend_compilation_config '{"enable_npugraph_ex":true,"enable_static_kernel":false}' \
  --additional-config.lwd_config.path "$LWD_TOPOLOGY" \
  --additional-config.lwd_config.role cloud \
  --additional-config.lwd_config.instance_id 1 \
  --kv-transfer-config.kv_connector MooncakeConnectorV2 \
  --kv-transfer-config.kv_role kv_consumer \
  --kv-transfer-config.kv_port "$LWD_DECODE_KV_PORT_BASE" \
  --kv-transfer-config.kv_connector_extra_config.prefill.dp_size "$LWD_PREFILL_DP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.prefill.tp_size "$LWD_PREFILL_TP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.decode.dp_size "$LWD_DECODE_DP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.decode.tp_size "$LWD_DECODE_TP_SIZE"
