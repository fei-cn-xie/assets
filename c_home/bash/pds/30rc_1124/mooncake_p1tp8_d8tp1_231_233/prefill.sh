#!/usr/bin/env bash
# Prefill engine — 76.76.26.231, NPU 8-15 as 1 DP x 8 TP.
#
# Same flags as ../dsv4_p1tp8_d8tp1_17_231_233/cloud_p.sh, minus the three
# lwd_config flags, and with --host 0.0.0.0: the proxy on 17 reaches this API
# server across hosts, where the LWD proxy talked to a coordination port on
# loopback instead. The producer binds its Mooncake handshake at kv_port 31000.
#
# The engine runs eager: a prefill stage never needs an ACL graph.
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
export HCCL_BUFFSIZE=1200
export HCCL_OP_EXPANSION_MODE=AIV

# --kv-cache-dtype only when a KV cache dtype is set (it is empty by default),
# --data-parallel-rank only for a stage with more than one DP rank (prefill has
# one): the same rules as the edge/cloud package.
optional_args=()
if [[ -n $PD_KV_CACHE_DTYPE ]]; then
  optional_args+=(--kv-cache-dtype "$PD_KV_CACHE_DTYPE")
fi

pd_preflight "$PD_PREFILL_PORT_BASE" "$PD_PREFILL_DP_RPC_PORT" "$PD_PREFILL_KV_PORT_BASE"

pd_run prefill-rank0 "$PD_PYTHON" -m vllm.entrypoints.cli.main serve "$PD_PREFILL_MODEL" \
  --served-model-name "$PD_SERVED_MODEL_NAME" \
  --master-addr "$PD_PREFILL_HOST" \
  --pipeline-parallel-size 1 \
  --api-server-count 1 \
  --max-model-len "$PD_MAX_MODEL_LEN" \
  --async-scheduling \
  --gpu-memory-utilization "$PD_PREFILL_GPU_MEM_UTIL" \
  --block-size "$PD_BLOCK_SIZE" \
  --quantization ascend \
  --tokenizer-mode deepseek_v4 \
  --tool-call-parser deepseek_v4 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v4 \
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
  --attention_config.indexer_kv_dtype "$PD_INDEXER_KV_DTYPE" \
  --no-disable-hybrid-kv-cache-manager \
  --speculative-config.method dspark \
  --speculative-config.num_speculative_tokens "$PD_NUM_SPECULATIVE_TOKENS" \
  --kv-transfer-config.kv_connector MooncakeConnectorV2 \
  --kv-transfer-config.kv_connector_extra_config.prefill.dp_size "$PD_PREFILL_DP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.prefill.tp_size "$PD_PREFILL_TP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.decode.dp_size "$PD_DECODE_DP_SIZE" \
  --kv-transfer-config.kv_connector_extra_config.decode.tp_size "$PD_DECODE_TP_SIZE" \
  ${optional_args[@]+"${optional_args[@]}"} \
  --master-port "$PD_PREFILL_MASTER_PORT_BASE" \
  --max-num-seqs "$PD_PREFILL_MAX_NUM_SEQS" \
  --max-num-batched-tokens "$PD_PREFILL_MAX_NUM_BATCHED_TOKENS" \
  --enforce-eager \
  --enable-prefix-caching \
  --kv-transfer-config.kv_role kv_producer \
  --kv-transfer-config.kv_port "$PD_PREFILL_KV_PORT_BASE" \
  --additional-config.enable_fused_mc2 0 \
  --additional-config.multistream_overlap_shared_expert true \
  --additional-config.enable_shared_expert_dp false \
  --additional-config.enable_dsa_cp true
