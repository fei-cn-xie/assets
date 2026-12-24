#!/usr/bin/env bash
# Prefill engine — 76.76.26.248, NPU 0-7 as one DP=1 TP=8 engine.
#
# The whole stage is a single `vllm serve` process: rank 0 owns all eight
# cards, API port 9000, DP rpc 12321, torch master port 29525 and the KV
# handshake base 36010. With --data-parallel-size 1 there is no DP rank to
# declare, so --data-parallel-rank is left out, as the reference launcher does
# for dp-size 1.
#
# The engine runs eager: a prefill stage never needs an ACL graph.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
pd_runtime_env
pd_host_env prefill

ports=("$PD_PREFILL_DP_RPC_PORT" "$PD_PREFILL_MASTER_PORT")
for ((rank = 0; rank < PD_PREFILL_DP_SIZE; rank++)); do
  ports+=("$((PD_PREFILL_PORT_BASE + rank))")
done
kv_span=$(pd_kv_port_span "$PD_PREFILL_DP_SIZE" "$PD_PREFILL_TP_SIZE")
for ((index = 0; index < kv_span; index++)); do
  ports+=("$((PD_PREFILL_KV_PORT_BASE + index))")
done
pd_preflight "${ports[@]}"

pd_prefill_rank() {
  local rank=$1 devices kv_span
  local -a args

  devices=$(pd_rank_devices "$rank" "$PD_PREFILL_TP_SIZE")
  export ASCEND_RT_VISIBLE_DEVICES="$devices"

  args=(
    "$PD_PYTHON" -m vllm.entrypoints.cli.main serve "$PD_PREFILL_MODEL"
    --served-model-name "$PD_SERVED_MODEL_NAME"
    --host "$PD_PREFILL_HOST"
    --port "$((PD_PREFILL_PORT_BASE + rank))"
    --master-addr "$PD_PREFILL_HOST"
    --master-port "$PD_PREFILL_MASTER_PORT"
    --data-parallel-size "$PD_PREFILL_DP_SIZE"
  )
  # A stage with one DP rank has no rank to declare.
  if ((PD_PREFILL_DP_SIZE > 1)); then
    args+=(--data-parallel-rank "$rank")
  fi
  args+=(
    --data-parallel-address "$PD_PREFILL_HOST"
    --data-parallel-rpc-port "$PD_PREFILL_DP_RPC_PORT"
    --tensor-parallel-size "$PD_PREFILL_TP_SIZE"
    --prefill-context-parallel-size "$PD_PCP_SIZE"
    --pipeline-parallel-size 1
    --api-server-count 1
    --enable-expert-parallel
    --max-model-len "$PD_MAX_MODEL_LEN"
    --max-num-seqs "$PD_PREFILL_MAX_NUM_SEQS"
    --max-num-batched-tokens "$PD_PREFILL_MAX_NUM_BATCHED_TOKENS"
    --async-scheduling
    --gpu-memory-utilization "$PD_GPU_MEM_UTIL"
    --block-size "$PD_BLOCK_SIZE"
    --tokenizer-mode deepseek_v4
    --tool-call-parser deepseek_v4
    --enable-auto-tool-choice
    --reasoning-parser deepseek_v4
    --trust-remote-code
    --kv-cache-dtype "$PD_KV_CACHE_DTYPE"
    --attention_config.indexer_kv_dtype "$PD_INDEXER_KV_DTYPE"
    --no-disable-hybrid-kv-cache-manager
    --speculative-config.method dspark
    --speculative-config.num_speculative_tokens "$PD_NUM_SPECULATIVE_TOKENS"
    --kv-transfer-config.kv_connector MooncakeConnectorV2
    --kv-transfer-config.kv_role kv_producer
    --kv-transfer-config.kv_port "$PD_PREFILL_KV_PORT_BASE"
    --kv-transfer-config.kv_connector_extra_config.prefill.dp_size "$PD_PREFILL_DP_SIZE"
    --kv-transfer-config.kv_connector_extra_config.prefill.tp_size "$PD_PREFILL_TP_SIZE"
    --kv-transfer-config.kv_connector_extra_config.decode.dp_size "$PD_DECODE_DP_SIZE"
    --kv-transfer-config.kv_connector_extra_config.decode.tp_size "$PD_DECODE_TP_SIZE"
    --enforce-eager
    --enable-prefix-caching
    --additional-config.enable_cpu_binding true
    --additional-config.enable_fused_mc2 0
    --additional-config.multistream_overlap_shared_expert true
    --additional-config.enable_shared_expert_dp false
    --additional-config.enable_dsa_cp true
  )
  pd_run "prefill-rank$rank" "${args[@]}"
}

pd_run_ranks pd_prefill_rank "$PD_PREFILL_DP_SIZE"
