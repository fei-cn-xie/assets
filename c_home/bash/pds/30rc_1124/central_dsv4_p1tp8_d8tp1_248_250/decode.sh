#!/usr/bin/env bash
# Decode engines — 76.76.26.250, NPU 0-7 as 8 DP x 1 TP.
#
# One `vllm serve` per DP rank: rank r owns NPU r and API port 9100+r. Every
# rank passes the same DP rpc port 12325, torch master port 29526 and KV
# handshake base 37010; the connector adds the per-rank offsets.
#
# Flags that differ from prefill: no prefix caching, the FULL_DECODE_ONLY ACL
# graph instead of eager, multithreaded weight loading, and the decode-only
# keys of --additional-config.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
pd_runtime_env
pd_host_env decode

ports=("$PD_DECODE_DP_RPC_PORT" "$PD_DECODE_MASTER_PORT")
for ((rank = 0; rank < PD_DECODE_DP_SIZE; rank++)); do
  ports+=("$((PD_DECODE_PORT_BASE + rank))")
done
kv_span=$(pd_kv_port_span "$PD_DECODE_DP_SIZE" "$PD_DECODE_TP_SIZE")
for ((index = 0; index < kv_span; index++)); do
  ports+=("$((PD_DECODE_KV_PORT_BASE + index))")
done
pd_preflight "${ports[@]}"

pd_decode_rank() {
  local rank=$1 devices
  local -a args

  devices=$(pd_rank_devices "$rank" "$PD_DECODE_TP_SIZE")
  export ASCEND_RT_VISIBLE_DEVICES="$devices"

  args=(
    "$PD_PYTHON" -m vllm.entrypoints.cli.main serve "$PD_DECODE_MODEL"
    --served-model-name "$PD_SERVED_MODEL_NAME"
    --host "$PD_DECODE_HOST"
    --port "$((PD_DECODE_PORT_BASE + rank))"
    --master-addr "$PD_DECODE_HOST"
    --master-port "$PD_DECODE_MASTER_PORT"
    --data-parallel-size "$PD_DECODE_DP_SIZE"
    --data-parallel-rank "$rank"
    --data-parallel-address "$PD_DECODE_HOST"
    --data-parallel-rpc-port "$PD_DECODE_DP_RPC_PORT"
    --tensor-parallel-size "$PD_DECODE_TP_SIZE"
    --prefill-context-parallel-size "$PD_PCP_SIZE"
    --pipeline-parallel-size 1
    --api-server-count 1
    --enable-expert-parallel
    --max-model-len "$PD_MAX_MODEL_LEN"
    --max-num-seqs "$PD_DECODE_MAX_NUM_SEQS"
    --max-num-batched-tokens "$PD_DECODE_MAX_NUM_BATCHED_TOKENS"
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
    --kv-transfer-config.kv_role kv_consumer
    --kv-transfer-config.kv_port "$PD_DECODE_KV_PORT_BASE"
    --kv-transfer-config.kv_connector_extra_config.prefill.dp_size "$PD_PREFILL_DP_SIZE"
    --kv-transfer-config.kv_connector_extra_config.prefill.tp_size "$PD_PREFILL_TP_SIZE"
    --kv-transfer-config.kv_connector_extra_config.decode.dp_size "$PD_DECODE_DP_SIZE"
    --kv-transfer-config.kv_connector_extra_config.decode.tp_size "$PD_DECODE_TP_SIZE"
    --no-enable-prefix-caching
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}'
    --additional-config.enable_cpu_binding true
    --additional-config.ascend_compilation_config '{"enable_npugraph_ex":true,"enable_static_kernel":false}'
    --additional-config.multistream_overlap_shared_expert true
    --additional-config.recompute_scheduler_enable true
    --additional-config.enable_shared_expert_dp true
    --additional-config.combine_quant_mode 4
  )
  pd_run "decode-rank$rank" "${args[@]}"
}

pd_run_ranks pd_decode_rank "$PD_DECODE_DP_SIZE"
