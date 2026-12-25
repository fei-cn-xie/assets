#!/usr/bin/env bash
# Cloud 0 (prefill) — 76.76.26.234, NPU 0-7 as 1 DP x 8 TP.
#
# One engine process. It binds its control listener (ctrl_port 6260), its UCX
# data listener (data_port 7260) and its coordination endpoint (coord_port
# 8460), and never waits for the edge. The producer binds one Mooncake
# handshake port per TP rank, 30000-30007.
#
# Flags follow the DeepSeek-V4.1-Flash A3 recipe of v0.32.0rc (section 5.1):
# DSpark with five draft tokens, prefix caching on, lazy safetensors loading,
# SWA bounded replay off. A prefill stage never needs an ACL graph, so it runs
# eager and without asynchronous scheduling, as the recipe's own 1P1D prefill
# does.
# Three recipe settings are changed for one DP rank per host:
#   * --engram-config keeps the Engram table in host memory but leaves out
#     dp_shared_memory, which requires more than one DP rank per host;
#   * fused MC2 and shared-expert DP are off: they need sequence-parallel
#     MoE, which needs DP > 1;
#   * the KV connector is MooncakeConnectorV2, which the LWD PD path requires.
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

devices=$(lwd_stage_devices "$LWD_PREFILL_DEVICE_OFFSET" "$LWD_PREFILL_TP_SIZE")
export ASCEND_RT_VISIBLE_DEVICES="$devices"
# The A3 clouds of this repository run with RoCE inside the node; an
# exported value overrides this.
export HCCL_INTRA_ROCE_ENABLE="${HCCL_INTRA_ROCE_ENABLE:-1}"

ports=(
  "$LWD_PREFILL_PORT_BASE"
  "$LWD_PREFILL_CTRL_PORT_BASE"
  "$LWD_PREFILL_DATA_PORT_BASE"
  "$LWD_PREFILL_COORD_PORT_BASE"
)
for ((index = 0; index < LWD_PREFILL_TP_SIZE; index++)); do
  ports+=("$((LWD_PREFILL_KV_PORT_BASE + index))")
done
lwd_preflight "${ports[@]}"

lwd_run prefill "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve "$LWD_PREFILL_MODEL" \
  --host 127.0.0.1 \
  --port "$LWD_PREFILL_PORT_BASE" \
  --master-addr "$LWD_PREFILL_HOST" \
  --master-port "$LWD_PREFILL_MASTER_PORT" \
  --pipeline-parallel-size 1 \
  --api-server-count 1 \
  --data-parallel-size "$LWD_PREFILL_DP_SIZE" \
  --tensor-parallel-size "$LWD_PREFILL_TP_SIZE" \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name "$LWD_SERVED_MODEL_NAME" \
  --max-model-len "$LWD_MAX_MODEL_LEN" \
  --max-num-batched-tokens "$LWD_PREFILL_MAX_NUM_BATCHED_TOKENS" \
  --max-num-seqs "$LWD_PREFILL_MAX_NUM_SEQS" \
  --speculative-config '{"method":"dspark","num_speculative_tokens":'"$LWD_NUM_SPECULATIVE_TOKENS"'}' \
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
  --no-swa-bounded-replay \
  --engram-config '{"cpu_offload":true}' \
  --additional-config.enable_cpu_binding true \
  --additional-config.enable_fused_mc2 0 \
  --additional-config.enable_flashcomm1 false \
  --additional-config.enable_shared_expert_dp false \
  --additional-config.lwd_config.path "$LWD_TOPOLOGY" \
  --additional-config.lwd_config.role cloud \
  --additional-config.lwd_config.instance_id 0 \
  --kv-transfer-config.kv_connector MooncakeConnectorV2 \
  --kv-transfer-config.kv_role kv_producer \
  --kv-transfer-config.kv_port "$LWD_PREFILL_KV_PORT_BASE" \
  --kv-transfer-config.kv_connector_extra_config.prefill.dp_size "$LWD_PREFILL_DP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.prefill.tp_size "$LWD_PREFILL_TP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.decode.dp_size "$LWD_DECODE_DP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.decode.tp_size "$LWD_DECODE_TP_SIZE"
