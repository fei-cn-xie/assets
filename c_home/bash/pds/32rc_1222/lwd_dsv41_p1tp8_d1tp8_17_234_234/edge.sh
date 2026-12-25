#!/usr/bin/env bash
# Edge instance 0 of 1 — 76.76.26.17, NPU 7.
#
# Start this LAST: the edge is the only side that blocks waiting for its links.
#
# The edge runs TP=1 and DP=1 by construction: it owns the embedding/unembed
# ends and never listens, so the topology gives it no ctrl_port/data_port/
# coord_port. It carries no KV connector, no speculative config and no Engram
# config: the Engram tables are cloud-owned, the edge only hashes the prompt.
# Its scheduler limits are the recipe's A3 single-node values (section 5.1).
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_log_env
lwd_runtime_env
lwd_host_env edge
lwd_require_ucx_runtime

export ASCEND_RT_VISIBLE_DEVICES="$LWD_EDGE_DEVICES"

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
  --host "$LWD_EDGE_HOST" \
  --port "$LWD_EDGE_PORT" \
  --master-addr "$LWD_EDGE_HOST" \
  --master-port "$LWD_EDGE_MASTER_PORT" \
  --pipeline-parallel-size 1 \
  --api-server-count 1 \
  --served-model-name "$LWD_SERVED_MODEL_NAME" \
  --max-model-len "$LWD_MAX_MODEL_LEN" \
  --max-num-batched-tokens "$LWD_EDGE_MAX_NUM_BATCHED_TOKENS" \
  --max-num-seqs "$LWD_EDGE_MAX_NUM_SEQS" \
  --gpu-memory-utilization "$LWD_EDGE_GPU_MEM_UTIL" \
  --data-parallel-size 1 \
  --tensor-parallel-size 1 \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --safetensors-load-strategy lazy \
  --quantization ascend \
  --block-size "$LWD_BLOCK_SIZE" \
  --async-scheduling \
  --trust-remote-code \
  --enforce-eager \
  --enable-prefix-caching \
  --no-swa-bounded-replay \
  --additional-config.enable_cpu_binding true \
  --additional-config.lwd_config.path "$LWD_TOPOLOGY" \
  --additional-config.lwd_config.role edge \
  --additional-config.lwd_config.instance_id 0
