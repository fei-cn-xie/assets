#!/usr/bin/env bash
# Decode engines — 76.76.26.233, NPU 8-15 as 8 DP x 1 TP.
#
# One engine process per DP rank, each with its own card, API port, master port
# and KV port, exactly as ../dsv4_p1tp8_d8tp1_17_231_233/cloud_d.sh does. The
# flags are the same minus the three lwd_config flags, with --host 0.0.0.0 so
# the proxy on 17 can reach every rank's API server. The proxy gets one decoder
# endpoint per rank.
#
# All ranks share this terminal and write logs/decode-rank<N>.log. The script
# waits for every rank and exits 1 if any of them exited non-zero; it does not
# stop the others. Ctrl+C reaches the whole foreground process group.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
pd_log_env
pd_runtime_env
pd_host_env decode

ports=("$PD_DECODE_DP_RPC_PORT")
for ((rank = 0; rank < PD_DECODE_DP_SIZE; rank++)); do
  ports+=(
    "$((PD_DECODE_PORT_BASE + rank))"
    "$((PD_DECODE_KV_PORT_BASE + rank * 100))"
  )
done
pd_preflight "${ports[@]}"

pd_decode_rank() {
  local rank=$1 devices
  local -a rank_args=()

  # --kv-cache-dtype only when a KV cache dtype is set (it is empty by default),
  # --data-parallel-rank only for a stage with more than one DP rank: the same
  # rules as the edge/cloud package.
  if [[ -n $PD_KV_CACHE_DTYPE ]]; then
    rank_args+=(--kv-cache-dtype "$PD_KV_CACHE_DTYPE")
  fi
  if ((PD_DECODE_DP_SIZE > 1)); then
    rank_args+=(--data-parallel-rank "$rank")
  fi

  devices=$(pd_rank_devices "$rank" "$PD_DECODE_TP_SIZE")
  export ASCEND_RT_VISIBLE_DEVICES="$devices"
  unset HCCL_OP_EXPANSION_MODE
  export HCCL_INTRA_ROCE_ENABLE="${HCCL_INTRA_ROCE_ENABLE:-1}"
  export HCCL_BUFFSIZE=1800

  pd_run "decode-rank$rank" "$PD_PYTHON" -m vllm.entrypoints.cli.main serve "$PD_DECODE_MODEL" \
    --served-model-name "$PD_SERVED_MODEL_NAME" \
    --master-addr "$PD_DECODE_HOST" \
    --pipeline-parallel-size 1 \
    --api-server-count 1 \
    --max-model-len "$PD_MAX_MODEL_LEN" \
    --async-scheduling \
    --gpu-memory-utilization "$PD_DECODE_GPU_MEM_UTIL" \
    --block-size "$PD_BLOCK_SIZE" \
    --quantization ascend \
    --tokenizer-mode deepseek_v4 \
    --tool-call-parser deepseek_v4 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v4 \
    --trust-remote-code \
    --additional-config.enable_cpu_binding true \
    --host 0.0.0.0 \
    --port "$((PD_DECODE_PORT_BASE + rank))" \
    --data-parallel-size "$PD_DECODE_DP_SIZE" \
    --data-parallel-size-local 1 \
    --data-parallel-address "$PD_DECODE_HOST" \
    --data-parallel-rpc-port "$PD_DECODE_DP_RPC_PORT" \
    --tensor-parallel-size "$PD_DECODE_TP_SIZE" \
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
    ${rank_args[@]+"${rank_args[@]}"} \
    --master-port "$((PD_DECODE_MASTER_PORT_BASE + rank))" \
    --max-num-seqs "$PD_DECODE_MAX_NUM_SEQS" \
    --max-num-batched-tokens "$PD_DECODE_MAX_NUM_BATCHED_TOKENS" \
    --no-enable-prefix-caching \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
    --kv-transfer-config.kv_role kv_consumer \
    --kv-transfer-config.kv_port "$((PD_DECODE_KV_PORT_BASE + rank * 100))" \
    --additional-config.ascend_compilation_config '{"enable_npugraph_ex":true,"enable_static_kernel":false}' \
    --additional-config.multistream_overlap_shared_expert true \
    --additional-config.recompute_scheduler_enable true
}

pids=()
for ((rank = 0; rank < PD_DECODE_DP_SIZE; rank++)); do
  # A subshell per rank, also in --dry-run: every rank must resolve its command
  # from the same starting environment.
  if [[ $PD_DRY_RUN == 1 ]]; then
    ( pd_decode_rank "$rank" )
  else
    pd_decode_rank "$rank" &
    pids+=("$!")
  fi
done
if [[ $PD_DRY_RUN == 1 ]]; then
  exit 0
fi

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"
