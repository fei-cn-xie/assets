#!/usr/bin/env bash
# Centralized PD proxy on 76.76.26.248:1999. This is the upstream Mooncake PD
# proxy, not the LWD proxy used by the old three-node package.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

PROXY="$PD_ASCEND_DIR/load_balance_proxy_server_example.py"
if [[ ! -f $PROXY && $PD_DRY_RUN != 1 ]]; then
  pd_error "$PROXY not found"
  pd_error "use the vllm-ascend v0.30.0 checkout, or set PD_ASCEND_DIR to its examples/disaggregated_prefill_v1 directory"
  exit 5
fi
pd_preflight "$PD_PROXY_PORT"

prefiller_hosts=()
prefiller_ports=()
decoder_hosts=()
decoder_ports=()
for ((rank = 0; rank < PD_PREFILL_DP_SIZE; rank++)); do
  prefiller_hosts+=("$PD_PREFILL_HOST")
  prefiller_ports+=("$((PD_PREFILL_PORT_BASE + rank))")
done
for ((rank = 0; rank < PD_DECODE_DP_SIZE; rank++)); do
  decoder_hosts+=("$PD_DECODE_HOST")
  decoder_ports+=("$((PD_DECODE_PORT_BASE + rank))")
done

# The official deployment starts the proxy after every P/D engine is ready.
# Waiting here as well makes an automated parallel launch deterministic.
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
      pd_info "waiting for all 8 Prefill and 8 Decode /v1/models endpoints (timeout ${PD_PROXY_WAIT_S}s)"
      announced=1
    fi
    if ((SECONDS >= deadline)); then
      pd_error "P/D endpoints are not all ready; inspect logs/ or set PD_SKIP_BACKEND_WAIT=1"
      exit 7
    fi
    sleep 5
  done
fi

pd_run proxy "$PD_PYTHON" "$PROXY" \
  --host 0.0.0.0 \
  --port "$PD_PROXY_PORT" \
  --prefiller-hosts "${prefiller_hosts[@]}" \
  --prefiller-ports "${prefiller_ports[@]}" \
  --decoder-hosts "${decoder_hosts[@]}" \
  --decoder-ports "${decoder_ports[@]}"
