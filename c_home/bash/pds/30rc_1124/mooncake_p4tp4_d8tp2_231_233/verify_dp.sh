#!/usr/bin/env bash
# Read-only post-startup check for the centralized 231-233 deployment.
#
#   bash verify_dp.sh                  # auto-detect: 231 = prefill + proxy, 233 = decode
#   bash verify_dp.sh --role decode    # check one role only (proxy | prefill | decode)
#   bash verify_dp.sh --quick          # skip the request through the proxy
#
# Run it after the engines finished starting; at the ERROR log level of this
# package the "Application startup complete" line is not printed. The script
# writes nothing and starts or stops nothing.
#
# What separates this deployment from a look-alike:
#   * 231 runs 4 EngineCore processes (EngineCore_DP0..3) with 4 workers each (4 DP x 4 TP) and the proxy
#   * 233 runs 8 EngineCore processes (EngineCore_DP0..7) with 2 workers each (8 DP x 2 TP)
#   * 231 answers on API 7100-7103, 233 on API 7100-7107
#   * the proxy on 231 answers on 9060 and reaches both stages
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

case $ROLE in
  "" | auto)
    # The proxy shares the prefill host, so one host can carry two roles.
    local_ips=$(hostname -I 2>/dev/null || true)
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
      -d '{"model":"'"$PD_SERVED_MODEL_NAME"'","messages":[{"role":"user","content":"ping"}],"max_tokens":8}' 2>/dev/null)
    if grep -q '"choices"' <<<"$reply"; then
      ok "proxy answered: $(head -c 120 <<<"$reply" | tr -d '\n')"
    else
      bad "proxy did not answer with choices: $(head -c 200 <<<"$reply")"
    fi
  fi
}

for role in "${roles[@]}"; do
  case $role in
    prefill)
      echo "== prefill (host ${PD_PREFILL_HOST}) =="
      check_stage "$PD_PREFILL_DP_SIZE" "$PD_PREFILL_TP_SIZE" "$PD_PREFILL_HOST" "$PD_PREFILL_PORT_BASE"

      echo "-- producer KV handshake ports --"
      if ! command -v ss >/dev/null 2>&1; then
        note "ss not available, port check skipped"
      else
        kv_ports=$((PD_PREFILL_DP_SIZE * PD_PREFILL_TP_SIZE))
        kv_listening=0
        for ((index = 0; index < kv_ports; index++)); do
          if port_listening "$((PD_PREFILL_KV_PORT_BASE + index))"; then
            kv_listening=$((kv_listening + 1))
          fi
        done
        if [[ $kv_listening -eq $kv_ports ]]; then
          ok "prefill binds all ${kv_ports} KV handshake ports ${PD_PREFILL_KV_PORT_BASE}-$((PD_PREFILL_KV_PORT_BASE + kv_ports - 1))"
        else
          bad "only ${kv_listening}/${kv_ports} prefill KV handshake ports are listening"
        fi
      fi
      ;;
    decode)
      echo "== decode (host ${PD_DECODE_HOST}) =="
      check_stage "$PD_DECODE_DP_SIZE" "$PD_DECODE_TP_SIZE" "$PD_DECODE_HOST" "$PD_DECODE_PORT_BASE"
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
