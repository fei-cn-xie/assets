#!/usr/bin/env bash
# Edge instance 0 of 1 — 76.76.26.17, NPU 0.
#
# Start this LAST: the edge is the only side that blocks waiting for its links.
#
# The edge runs TP=1 and DP=1 by construction: it owns the embedding/sampling
# ends and never listens, so the topology gives it no ctrl_port/data_port/
# coord_port. It carries no KV connector, no speculative config and no Engram
# config: the Engram tables are cloud-owned, the edge only hashes the prompt.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_log_env
lwd_runtime_env
lwd_host_env edge
lwd_require_ucx_runtime

export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake"
export ASCEND_RT_VISIBLE_DEVICES="$LWD_EDGE_DEVICES"
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE=1

# The tenant key is read while the edge engine assembles; a missing or short
# file kills it at startup instead of at the first request. Create it once on
# 17, see README.md.
if [[ ! -r $LWD_TENANT_KEY_FILE || $(wc -c < "$LWD_TENANT_KEY_FILE") -lt 16 ]]; then
  if [[ $LWD_DRY_RUN == 1 ]]; then
    printf '[lwd][preflight] (dry-run) tenant key not inspected: %s\n' "$LWD_TENANT_KEY_FILE" >&2
  else
    printf '[lwd][preflight] ERROR: the edge needs a tenant key of at least 16 bytes at %s\n' "$LWD_TENANT_KEY_FILE" >&2
    printf '[lwd][preflight]        create it once on %s: (umask 077; head -c 32 /dev/urandom > %s)\n' "$LWD_EDGE_HOST" "$LWD_TENANT_KEY_FILE" >&2
    exit 1
  fi
fi

lwd_preflight "$LWD_EDGE_PORT"

lwd_run edge "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve "$LWD_EDGE_MODEL" \
  --served-model-name "$LWD_SERVED_MODEL_NAME" \
  --master-addr "$LWD_EDGE_HOST" \
  --pipeline-parallel-size 1 \
  --api-server-count 1 \
  --max-model-len "$LWD_MAX_MODEL_LEN" \
  --async-scheduling \
  --gpu-memory-utilization "$LWD_EDGE_GPU_MEM_UTIL" \
  --block-size "$LWD_BLOCK_SIZE" \
  --quantization ascend \
  --tokenizer-mode deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --trust-remote-code \
  --additional-config.enable_cpu_binding true \
  --additional-config.lwd_config.path "$LWD_TOPOLOGY" \
  --host "$LWD_EDGE_HOST" \
  --port "$LWD_EDGE_PORT" \
  --master-port "$LWD_EDGE_MASTER_PORT" \
  --data-parallel-size 1 \
  --tensor-parallel-size 1 \
  --max-num-seqs "$LWD_EDGE_MAX_NUM_SEQS" \
  --max-num-batched-tokens "$LWD_EDGE_MAX_NUM_BATCHED_TOKENS" \
  --enforce-eager \
  --safetensors-load-strategy lazy \
  --enable-prefix-caching \
  --additional-config.lwd_config.role edge \
  --additional-config.lwd_config.instance_id 0
