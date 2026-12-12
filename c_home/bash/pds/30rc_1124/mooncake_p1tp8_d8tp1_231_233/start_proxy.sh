#!/usr/bin/env bash
# Client-facing proxy — 76.76.26.231:9060 (no edge, no LWD).
#
# This is NOT the LWD control-plane proxy of ../dsv4_p1tp8_d8tp1_17_231_233.
# A centralized deployment uses the load-balance proxy shipped with vllm-ascend,
# called here by path and never vendored:
#
#   examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py
#     - sets kv_transfer_params={"do_remote_decode": true, ...} on the prefill hop
#     - forwards the prefill response's kv_transfer_params to the decode hop
#
# It gets one prefill endpoint and one decoder endpoint per decode DP rank
# (8370-8377 on 233), because every rank is its own `vllm serve` process with
# its own API port.
#
# Start it after both engines are up. No NPU, no model and no Mooncake are
# needed here; $PD_PYTHON must be able to import fastapi, httpx and uvicorn.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
pd_log_env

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

pd_run proxy "$PD_PYTHON" "$PD_PROXY_SCRIPT" \
  --host "$PD_PROXY_HOST" \
  --port "$PD_PROXY_PORT" \
  --prefiller-hosts "${prefiller_hosts[@]}" \
  --prefiller-ports "${prefiller_ports[@]}" \
  --decoder-hosts "${decoder_hosts[@]}" \
  --decoder-ports "${decoder_ports[@]}" \
  --log-level ERROR
