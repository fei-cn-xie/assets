#!/usr/bin/env bash
# Read-only post-startup check for the centralized 248-250 deployment.
#
#   bash verify_dp.sh                  # auto-detect: 248 = prefill + proxy, 250 = decode
#   bash verify_dp.sh --role decode    # check one role only (proxy | prefill | decode)
#   bash verify_dp.sh --quick          # skip the request through the proxy
#
# Run it after the engines printed "Application startup complete.". The script
# writes nothing and starts or stops nothing.
#
# What separates this deployment from a look-alike:
#   * 248 runs 1 EngineCore process with 8 workers (1 DP x 8 TP) and the proxy
#   * 250 runs 8 EngineCore processes (EngineCore_DP0..7) with 1 worker each (8 DP x 1 TP)
#   * 248 answers on API 9000, 250 on API 9100-9107
#   * 248 reserves KV ports 36010-36018, 250 reserves 37010-37025
#   * the proxy on 248 answers on 9060 and reaches both stages
set -uo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

ROLE=""
QUICK=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --role) ROLE=${2:-}; shift 2 ;;
    --role=*) ROLE=${1#*=}; shift ;;
    --quick) QUICK=1; shift ;;
    *) printf 'Usage: bash %s [--role proxy|prefill|decode] [--quick]\n' "$0" >&2; exit 2 ;;
  esac
done
set --
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

pass=0
fail=0
ok() { printf '  [ OK ] %s\n' "$*"; pass=$((pass + 1)); }
bad() { printf '  [FAIL] %s\n' "$*"; fail=$((fail + 1)); }
note() { printf '  ...    %s\n' "$*"; }

local_ips=$(hostname -I 2>/dev/null || true)

case $ROLE in
  "" | auto)
    # The proxy shares the prefill host, so one host can carry two roles.
    roles=()
    [[ $local_ips == *"$PD_PREFILL_HOST"* ]] && roles+=(prefill)
    [[ $local_ips == *"$PD_DECODE_HOST"* ]] && roles+=(decode)
    [[ $local_ips == *"$PD_PROXY_HOST"* ]] && roles+=(proxy)
    if ((${#roles[@]} == 0)); then
      printf '[verify] cannot tell which role this host has: %s (prefill, proxy) or %s (decode);\n' \
        "$PD_PREFILL_HOST" "$PD_DECODE_HOST" >&2
      printf '[verify] hostname -I reports: %s\n' "${local_ips:-<empty>}" >&2
      printf '[verify] pass --role proxy, prefill or decode explicitly.\n' >&2
      exit 2
    fi
    ;;
  proxy | prefill | decode)
    roles=("$ROLE")
    ;;
  *)
    printf 'Usage: bash %s [--role proxy|prefill|decode] [--quick]\n' "$0" >&2
    exit 2
    ;;
esac
echo "== host roles: ${roles[*]} =="

port_listening() { # port -> 0 when a local process listens on it
  ss -ltnH "sport = :$1" 2>/dev/null | grep -q .
}

check_engine_cores() { # expected-count
  local cores
  cores=$(pgrep -fc 'VLLM::EngineCore' 2>/dev/null)
  cores=${cores:-0}
  if [[ $cores -eq $1 ]]; then
    ok "${cores} EngineCore process(es)"
  else
    bad "expected $1 EngineCore process(es), found ${cores}"
    note "a missing rank means its handshake failed: look for"
    note "  'Did not receive response from front-end process' in the rank's log"
  fi
}

check_workers() { # expected-count
  local workers
  workers=$(pgrep -fc 'VLLM::Worker' 2>/dev/null)
  workers=${workers:-0}
  if [[ $workers -ge $1 ]]; then
    ok "${workers} VLLM::Worker process(es) (expected >= $1)"
  else
    bad "expected at least $1 worker processes, found ${workers}"
  fi
}

check_api() { # host port
  if curl --noproxy '*' -sf -m 5 "http://$1:$2/v1/models" >/dev/null 2>&1; then
    ok "API server on $1:$2 answers /v1/models"
  else
    bad "API server on $1:$2 did not answer /v1/models"
  fi
}

check_kv_ports() { # role host base span workers
  local role=$1 host=$2 base=$3 span=$4 workers=$5 index listening=0
  if [[ $local_ips != *"$host"* ]]; then
    note "run locally on ${host} to check KV ports ${base}-$((base + span - 1))"
  elif ! command -v ss >/dev/null 2>&1; then
    note "ss not available, port check skipped"
  else
    for ((index = 0; index < span; index++)); do
      if port_listening "$((base + index))"; then
        listening=$((listening + 1))
      fi
    done
    # The span is worker handshake ports followed by scheduler control ports;
    # at least the worker handshake ports (one per DP x TP) must be listening.
    if [[ $listening -ge $workers ]]; then
      ok "${role} listens on ${listening}/${span} reserved KV ports ${base}-$((base + span - 1))"
    else
      bad "${role} listens on only ${listening}/${span} reserved KV ports ${base}-$((base + span - 1))"
    fi
  fi
}

check_stage() { # dp-size tp-size host api-port-base
  local dp_size=$1 tp_size=$2 host=$3 port_base=$4 rank

  echo "-- engine core processes (one per DP rank) --"
  check_engine_cores "$dp_size"

  echo "-- worker processes --"
  check_workers "$((dp_size * tp_size))"

  echo "-- API server of every rank --"
  for ((rank = 0; rank < dp_size; rank++)); do
    check_api "$host" "$((port_base + rank))"
  done
}

check_proxy() {
  echo "-- proxy (host ${PD_PROXY_HOST}) --"
  if curl --noproxy '*' -sf -m 5 "http://${PD_PROXY_HOST}:${PD_PROXY_PORT}/healthcheck" >/dev/null 2>&1; then
    ok "proxy ${PD_PROXY_PORT} answers /healthcheck"
  else
    bad "proxy ${PD_PROXY_PORT} did not answer /healthcheck"
  fi
  # /v1/models is forwarded to a backend, so it proves the proxy reaches an engine.
  check_api "$PD_PROXY_HOST" "$PD_PROXY_PORT"

  if [[ $QUICK -eq 0 ]]; then
    echo "-- one request through the proxy --"
    reply=$(curl --noproxy '*' -s -m 240 "http://${PD_PROXY_HOST}:${PD_PROXY_PORT}/v1/chat/completions" \
      -H 'Content-Type: application/json' \
      -d '{"model":"'"$PD_SERVED_MODEL_NAME"'","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"temperature":0,"max_tokens":32}' 2>/dev/null)
    if grep -q '"choices"' <<<"$reply"; then
      ok "proxy answered: $(head -c 120 <<<"$reply" | tr -d '\n')"
    else
      bad "proxy did not answer with choices: $(head -c 200 <<<"$reply")"
      note "inspect the P/D logs for MooncakeConnectorV2 transfer errors"
    fi
  fi
}

for role in "${roles[@]}"; do
  case $role in
    prefill)
      echo "== prefill (host ${PD_PREFILL_HOST}) =="
      check_stage "$PD_PREFILL_DP_SIZE" "$PD_PREFILL_TP_SIZE" "$PD_PREFILL_HOST" "$PD_PREFILL_PORT_BASE"

      echo "-- KV ports --"
      check_kv_ports prefill "$PD_PREFILL_HOST" "$PD_PREFILL_KV_PORT_BASE" \
        "$(pd_kv_port_span "$PD_PREFILL_DP_SIZE" "$PD_PREFILL_TP_SIZE")" \
        "$((PD_PREFILL_DP_SIZE * PD_PREFILL_TP_SIZE))"
      ;;
    decode)
      echo "== decode (host ${PD_DECODE_HOST}) =="
      check_stage "$PD_DECODE_DP_SIZE" "$PD_DECODE_TP_SIZE" "$PD_DECODE_HOST" "$PD_DECODE_PORT_BASE"

      echo "-- KV ports --"
      check_kv_ports decode "$PD_DECODE_HOST" "$PD_DECODE_KV_PORT_BASE" \
        "$(pd_kv_port_span "$PD_DECODE_DP_SIZE" "$PD_DECODE_TP_SIZE")" \
        "$((PD_DECODE_DP_SIZE * PD_DECODE_TP_SIZE))"
      ;;
    proxy)
      echo "== proxy (host ${PD_PROXY_HOST}) =="
      check_proxy
      ;;
  esac
done

echo
printf '== %d ok, %d failed ==\n' "$pass" "$fail"
[[ $fail -eq 0 ]]
