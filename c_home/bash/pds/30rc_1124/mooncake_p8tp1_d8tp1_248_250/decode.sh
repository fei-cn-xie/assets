#!/usr/bin/env bash
# Decode engines — 76.76.26.250, NPU 0-7 as 8 DP x 1 TP.
#
# The recipe's 950DT decode command (section 5.2.1.2), one `vllm serve` per DP
# rank: rank r owns NPU r and API port 7100+r. The consumer only connects out,
# so its kv_port base just has to stay clear of the producer's range.
#
# Flags that differ from prefill: the FULL_DECODE_ONLY ACL Graph instead of
# eager, a draft model that runs with graphs, and the decode-only keys of
# --additional-config.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
pd_runtime_env
pd_host_env decode

ports=("$PD_DECODE_DP_RPC_PORT")
for ((rank = 0; rank < PD_DECODE_DP_SIZE; rank++)); do
  ports+=("$((PD_DECODE_PORT_BASE + rank))")
done
pd_preflight "${ports[@]}"

pd_decode_rank() {
  local rank=$1 devices

  devices=$(pd_rank_devices "$rank" "$PD_DECODE_TP_SIZE")
  export ASCEND_RT_VISIBLE_DEVICES="$devices"
  export HCCL_BUFFSIZE=1600

  pd_run "decode-rank$rank" "$PD_PYTHON" -m vllm.entrypoints.cli.main serve "$PD_DECODE_MODEL" \
    --host "$PD_DECODE_HOST" \
    --port "$((PD_DECODE_PORT_BASE + rank))" \
    --served-model-name "$PD_SERVED_MODEL_NAME" \
    --data-parallel-size "$PD_DECODE_DP_SIZE" \
    --data-parallel-size-local 1 \
    --data-parallel-rank "$rank" \
    --data-parallel-address "$PD_DECODE_HOST" \
    --data-parallel-rpc-port "$PD_DECODE_DP_RPC_PORT" \
    --tensor-parallel-size "$PD_DECODE_TP_SIZE" \
    --enable-expert-parallel \
    --max-model-len "$PD_MAX_MODEL_LEN" \
    --max-num-batched-tokens "$PD_DECODE_MAX_NUM_BATCHED_TOKENS" \
    --max-num-seqs "$PD_DECODE_MAX_NUM_SEQS" \
    --gpu-memory-utilization "$PD_DECODE_GPU_MEM_UTIL" \
    --block-size "$PD_BLOCK_SIZE" \
    --quantization deepseek_v4_fp8 \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --tokenizer-mode deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --trust-remote-code \
    --enable-prefix-caching \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":'"$PD_NUM_SPECULATIVE_TOKENS"',"enforce_eager":false}' \
    --additional-config '{"enable_cpu_binding":true,"multistream_engram_overlap":true,"multistream_overlap_shared_expert":true,"multistream_dsv4_dsa_overlap":true,"combine_quant_mode":4,"scheduler_config":{"recompute_scheduler_enable":true}}' \
    --kv-transfer-config '{"kv_connector":"MooncakeHybridConnector","kv_role":"kv_consumer","kv_port":'"$PD_DECODE_KV_PORT_BASE"',"kv_connector_extra_config":{"prefill":{"dp_size":'"$PD_PREFILL_DP_SIZE"',"tp_size":'"$PD_PREFILL_TP_SIZE"'},"decode":{"dp_size":'"$PD_DECODE_DP_SIZE"',"tp_size":'"$PD_DECODE_TP_SIZE"'}}}'
}

pd_run_ranks pd_decode_rank "$PD_DECODE_DP_SIZE"
