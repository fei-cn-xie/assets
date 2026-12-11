#!/usr/bin/env bash
# Cloud 1 (decode) — 76.76.26.233, NPU 8-15 as 8 DP x 1 TP.
#
# One engine process per DP rank, each with its own card, API port, master
# port, KV port and LWD control/data/coordination ports (base + rank). The
# source kit spawned them from launch_online_dp.py; the loop below does the
# same in shell.
#
# All ranks share this terminal and write logs/decode-rank<N>.log. The script
# waits for every rank and exits 1 if any of them exited non-zero; it does not
# stop the others. Ctrl+C reaches the whole foreground process group.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_log_env
lwd_runtime_env
lwd_host_env decode
lwd_require_ucx_runtime

export VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE=1

ports=("$LWD_DECODE_DP_RPC_PORT")
for ((rank = 0; rank < LWD_DECODE_DP_SIZE; rank++)); do
  ports+=(
    "$((LWD_DECODE_PORT_BASE + rank))"
    "$((LWD_DECODE_KV_PORT_BASE + rank * 100))"
    "$((LWD_DECODE_CTRL_PORT_BASE + rank))"
    "$((LWD_DECODE_DATA_PORT_BASE + rank))"
    "$((LWD_DECODE_COORD_PORT_BASE + rank))"
  )
done
lwd_preflight "${ports[@]}"

lwd_decode_rank() {
  local rank=$1 devices
  local -a rank_args=()

  # The source kit passes --kv-cache-dtype only when a KV cache dtype is set
  # (it is empty by default) and --data-parallel-rank only for a stage with
  # more than one DP rank.
  if [[ -n $LWD_KV_CACHE_DTYPE ]]; then
    rank_args+=(--kv-cache-dtype "$LWD_KV_CACHE_DTYPE")
  fi
  if ((LWD_DECODE_DP_SIZE > 1)); then
    rank_args+=(--data-parallel-rank "$rank")
  fi

  devices=$(lwd_rank_devices "$rank" "$LWD_DECODE_TP_SIZE")
  export ASCEND_RT_VISIBLE_DEVICES="$devices"
  unset HCCL_OP_EXPANSION_MODE
  export HCCL_INTRA_ROCE_ENABLE="${HCCL_INTRA_ROCE_ENABLE:-1}"
  export HCCL_BUFFSIZE=1800

  lwd_run "decode-rank$rank" "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve "$LWD_DECODE_MODEL" \
    --served-model-name "$LWD_SERVED_MODEL_NAME" \
    --master-addr "$LWD_DECODE_HOST" \
    --pipeline-parallel-size 1 \
    --api-server-count 1 \
    --max-model-len "$LWD_MAX_MODEL_LEN" \
    --async-scheduling \
    --gpu-memory-utilization "$LWD_DECODE_GPU_MEM_UTIL" \
    --block-size "$LWD_BLOCK_SIZE" \
    --quantization ascend \
    --tokenizer-mode deepseek_v4 \
    --tool-call-parser deepseek_v4 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v4 \
    --trust-remote-code \
    --additional-config.enable_cpu_binding true \
    --additional-config.lwd_config.path "$LWD_TOPOLOGY" \
    --host 127.0.0.1 \
    --port "$((LWD_DECODE_PORT_BASE + rank))" \
    --data-parallel-size "$LWD_DECODE_DP_SIZE" \
    --data-parallel-size-local 1 \
    --data-parallel-address "$LWD_DECODE_HOST" \
    --data-parallel-rpc-port "$LWD_DECODE_DP_RPC_PORT" \
    --tensor-parallel-size "$LWD_DECODE_TP_SIZE" \
    --prefill-context-parallel-size 1 \
    --additional-config.lwd_config.role cloud \
    --enable-expert-parallel \
    --attention_config.indexer_kv_dtype "$LWD_INDEXER_KV_DTYPE" \
    --no-disable-hybrid-kv-cache-manager \
    --speculative-config.method dspark \
    --speculative-config.num_speculative_tokens "$LWD_NUM_SPECULATIVE_TOKENS" \
    --kv-transfer-config.kv_connector MooncakeConnectorV2 \
    --kv-transfer-config.kv_connector_extra_config.prefill.dp_size "$LWD_PREFILL_DP_SIZE" \
    --kv-transfer-config.kv_connector_extra_config.prefill.tp_size "$LWD_PREFILL_TP_SIZE" \
    --kv-transfer-config.kv_connector_extra_config.decode.dp_size "$LWD_DECODE_DP_SIZE" \
    --kv-transfer-config.kv_connector_extra_config.decode.tp_size "$LWD_DECODE_TP_SIZE" \
    ${rank_args[@]+"${rank_args[@]}"} \
    --master-port "$((LWD_DECODE_MASTER_PORT_BASE + rank))" \
    --max-num-seqs "$LWD_DECODE_MAX_NUM_SEQS" \
    --max-num-batched-tokens "$LWD_DECODE_MAX_NUM_BATCHED_TOKENS" \
    --no-enable-prefix-caching \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
    --kv-transfer-config.kv_role kv_consumer \
    --kv-transfer-config.kv_port "$((LWD_DECODE_KV_PORT_BASE + rank * 100))" \
    --additional-config.lwd_config.instance_id 1 \
    --additional-config.ascend_compilation_config '{"enable_npugraph_ex":true,"enable_static_kernel":false}' \
    --additional-config.multistream_overlap_shared_expert true \
    --additional-config.recompute_scheduler_enable true
}

pids=()
for ((rank = 0; rank < LWD_DECODE_DP_SIZE; rank++)); do
  # A subshell per rank, also in --dry-run: every rank must resolve its command
  # from the same starting environment.
  if [[ $LWD_DRY_RUN == 1 ]]; then
    ( lwd_decode_rank "$rank" )
  else
    lwd_decode_rank "$rank" &
    pids+=("$!")
  fi
done
if [[ $LWD_DRY_RUN == 1 ]]; then
  exit 0
fi

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"
