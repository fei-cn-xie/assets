#!/usr/bin/env bash
# Client-facing proxy — 76.76.26.248:9060 (no edge, no LWD).
#
# This is the proxy the recipe's section 5.2.1.4 prescribes: the load-balance
# proxy shipped with vllm-ascend, called here by path and never vendored:
#
#   examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py
#     - sets kv_transfer_params={"do_remote_decode": true, ...} on the prefill hop
#     - forwards the prefill response's kv_transfer_params to the decode hop
#
# It gets one endpoint per DP rank: prefill 76.76.26.248:7100-7107 and decode
# 76.76.26.250:7100-7107. No NPU, no model and no Mooncake are needed here;
# $PD_PYTHON must be able to import fastapi, httpx and uvicorn.
#
# The recipe starts the proxy once every engine is ready. This script waits for
# all 16 /v1/models endpoints itself, so a parallel launch is deterministic;
# PD_SKIP_BACKEND_WAIT=1 skips the wait.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

if [[ ! -f $PD_PROXY_SCRIPT ]]; then
  printf '[pd][preflight] ERROR: %s not found.\n' "$PD_PROXY_SCRIPT" >&2
  printf '[pd][preflight]        expected inside the vllm-ascend checkout at %s\n' "$CODEBASE_DIR/vllm-ascend" >&2
  printf '[pd][preflight]        check the branch: examples/disaggregated_prefill_v1/ must exist.\n' >&2
  if [[ $PD_DRY_RUN != 1 ]]; then
    exit 5
  fi
fi

pd_preflight "$PD_PROXY_PORT"

prefiller_hosts=()
prefiller_ports=()
for ((rank = 0; rank < PD_PREFILL_DP_SIZE; rank++)); do
  prefiller_hosts+=("$PD_PREFILL_HOST")
  prefiller_ports+=("$((PD_PREFILL_PORT_BASE + rank))")
done
decoder_hosts=()
decoder_ports=()
for ((rank = 0; rank < PD_DECODE_DP_SIZE; rank++)); do
  decoder_hosts+=("$PD_DECODE_HOST")
  decoder_ports+=("$((PD_DECODE_PORT_BASE + rank))")
done

if [[ $PD_DRY_RUN != 1 && $PD_SKIP_BACKEND_WAIT != 1 ]]; then
  deadline=$((SECONDS + PD_PROXY_WAIT_S))
  announced=0
  while :; do
    ready=1
    for ((index = 0; index < PD_PREFILL_DP_SIZE; index++)); do
      if ! curl --noproxy '*' -fsS -m 5 "http://${prefiller_hosts[index]}:${prefiller_ports[index]}/v1/models" >/dev/null 2>&1; then
        ready=0
      fi
    done
    for ((index = 0; index < PD_DECODE_DP_SIZE; index++)); do
      if ! curl --noproxy '*' -fsS -m 5 "http://${decoder_hosts[index]}:${decoder_ports[index]}/v1/models" >/dev/null 2>&1; then
        ready=0
      fi
    done
    if [[ $ready == 1 ]]; then
      break
    fi
    if [[ $announced == 0 ]]; then
      printf '[pd] waiting for all %s Prefill and %s Decode /v1/models endpoints (timeout %ss)\n' \
        "$PD_PREFILL_DP_SIZE" "$PD_DECODE_DP_SIZE" "$PD_PROXY_WAIT_S" >&2
      announced=1
    fi
    if ((SECONDS >= deadline)); then
      printf '[pd][error] P/D endpoints are not all ready; inspect logs/ or set PD_SKIP_BACKEND_WAIT=1\n' >&2
      exit 7
    fi
    sleep 5
  done
fi

pd_run proxy "$PD_PYTHON" "$PD_PROXY_SCRIPT" \
  --host 0.0.0.0 \
  --port "$PD_PROXY_PORT" \
  --prefiller-hosts "${prefiller_hosts[@]}" \
  --prefiller-ports "${prefiller_ports[@]}" \
  --decoder-hosts "${decoder_hosts[@]}" \
  --decoder-ports "${decoder_ports[@]}"
