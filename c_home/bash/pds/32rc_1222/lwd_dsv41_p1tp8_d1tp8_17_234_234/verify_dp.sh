#!/usr/bin/env bash
# Read-only post-startup check for the 17-234 edge/cloud deployment.
#
#   bash verify_dp.sh                # auto-detect the host (17 = edge, 234 = both cloud stages)
#   bash verify_dp.sh --role cloud   # force a role (edge | cloud)
#   bash verify_dp.sh --quick        # skip the request through the edge
#
# Run it after the engines finished starting; at the INFO log level of this
# package every engine prints "Application startup complete". The script
# writes nothing and starts or stops nothing.
#
# What separates this deployment from a look-alike:
#   * 234 runs 2 EngineCore processes with 8 workers each (prefill 1 DP x 8 TP
#     on cards 0-7, decode 1 DP x 8 TP on cards 8-15) and the proxy
#   * 234 answers on API 7100 (prefill) and 7101 (decode) on loopback, and on
#     coord 8460 / 8470
#   * 17 runs 1 worker, answers on 9060 and reaches the proxy on 234:8650
#
# Note: the LWD proxy only registers POST /v1/chat/completions — it has no
# /health or /v1/models — so a TCP connect is the only cheap liveness probe for it.
set -uo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

ROLE=""
QUICK=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --role) ROLE=${2:-}; shift 2 ;;
    --role=*) ROLE=${1#*=}; shift ;;
    --quick) QUICK=1; shift ;;
    *) printf 'Usage: bash %s [--role edge|cloud] [--quick]\n' "$0" >&2; exit 2 ;;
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

if [[ -z $ROLE ]]; then
  local_ips=$(hostname -I 2>/dev/null || true)
  if [[ $local_ips == *"$LWD_PREFILL_HOST"* || $local_ips == *"$LWD_DECODE_HOST"* ]]; then
    ROLE=cloud
  elif [[ $local_ips == *"$LWD_EDGE_HOST"* ]]; then
    ROLE=edge
  else
    printf '[verify] cannot tell whether this host is %s (edge) or %s (both cloud stages);\n' \
      "$LWD_EDGE_HOST" "$LWD_PREFILL_HOST" >&2
    printf '[verify] hostname -I reports: %s\n' "${local_ips:-<empty>}" >&2
    printf '[verify] pass --role edge or cloud explicitly.\n' >&2
    exit 2
  fi
fi
echo "== host role: ${ROLE} =="

tcp_open() { # host port -> 0 when something accepts a TCP connection
  timeout 3 bash -c "exec 3<>/dev/tcp/$1/$2" 2>/dev/null
}

port_listening() { # port -> 0 when a local process listens on it
  ss -ltnH "sport = :$1" 2>/dev/null | grep -q .
}

count_processes() { # pattern -> number of matching processes
  local count
  count=$(pgrep -fc "$1" 2>/dev/null)
  printf '%s' "${count:-0}"
}

check_count() { # pattern expected what
  local found
  found=$(count_processes "$1")
  if [[ $found -eq $2 ]]; then
    ok "${found} $3"
  else
    bad "expected $2 $3, found ${found}"
    note "a missing process means its handshake failed: look for"
    note "  'Did not receive response from front-end process' in its log"
  fi
}

check_api() { # port what
  if curl --noproxy '*' -sf -m 5 "http://127.0.0.1:$1/v1/models" >/dev/null 2>&1; then
    ok "$2 API server on 127.0.0.1:$1 answers /v1/models"
  else
    bad "$2 API server on 127.0.0.1:$1 did not answer /v1/models"
  fi
}

check_coord() { # host port what
  if tcp_open "$1" "$2"; then
    ok "$3 coord_port $2 accepts connections"
  else
    bad "$3 coord_port $2 is not listening (engine not up?)"
  fi
}

if [[ $ROLE == cloud ]]; then
  echo "== 1. one engine per stage =="
  check_count 'VLLM::EngineCore' 2 "EngineCore process(es)"
  # The two stages differ only by their KV role on the serve command line.
  for role in kv_producer kv_consumer; do
    if pgrep -fa 'vllm.entrypoints.cli.main serve' 2>/dev/null | grep -q -- "--kv-transfer-config.kv_role $role"; then
      ok "one serve process with --kv-transfer-config.kv_role $role"
    else
      bad "no serve process with --kv-transfer-config.kv_role $role"
    fi
  done
  if pgrep -fa 'vllm.entrypoints.cli.main serve' 2>/dev/null | grep -q -- "--kv-transfer-config.kv_connector MooncakeConnectorV2"; then
    ok "both stages use MooncakeConnectorV2"
  else
    bad "no serve process with --kv-transfer-config.kv_connector MooncakeConnectorV2"
  fi

  echo "== 2. worker processes =="
  workers=$(count_processes 'VLLM::Worker')
  expected=$((LWD_PREFILL_TP_SIZE + LWD_DECODE_TP_SIZE))
  if [[ $workers -ge $expected ]]; then
    ok "${workers} VLLM::Worker process(es) (expected >= $expected)"
  else
    bad "expected at least $expected worker processes, found ${workers}"
  fi

  echo "== 3. API servers =="
  check_api "$LWD_PREFILL_PORT_BASE" prefill
  check_api "$LWD_DECODE_PORT_BASE" decode

  echo "== 4. topology coord ports =="
  check_coord "$LWD_PREFILL_HOST" "$LWD_PREFILL_COORD_PORT_BASE" prefill
  check_coord "$LWD_DECODE_HOST" "$LWD_DECODE_COORD_PORT_BASE" decode

  echo "== 5. producer KV handshake ports =="
  if ! command -v ss >/dev/null 2>&1; then
    note "ss not available, port check skipped"
  else
    kv_listening=0
    for ((index = 0; index < LWD_PREFILL_TP_SIZE; index++)); do
      if port_listening "$((LWD_PREFILL_KV_PORT_BASE + index))"; then
        kv_listening=$((kv_listening + 1))
      fi
    done
    if [[ $kv_listening -eq $LWD_PREFILL_TP_SIZE ]]; then
      ok "prefill binds all ${LWD_PREFILL_TP_SIZE} KV handshake ports ${LWD_PREFILL_KV_PORT_BASE}-$((LWD_PREFILL_KV_PORT_BASE + LWD_PREFILL_TP_SIZE - 1))"
    else
      bad "only ${kv_listening}/${LWD_PREFILL_TP_SIZE} prefill KV handshake ports are listening"
    fi
  fi

  echo "== 6. proxy =="
  if tcp_open "$LWD_PROXY_HOST" "$LWD_PROXY_PORT"; then
    ok "LWD proxy ${LWD_PROXY_HOST}:${LWD_PROXY_PORT} accepts connections (it only serves POST /v1/chat/completions)"
  else
    bad "LWD proxy ${LWD_PROXY_HOST}:${LWD_PROXY_PORT} is not listening"
  fi
else
  echo "== edge checks (host ${LWD_EDGE_HOST}) =="
  workers=$(count_processes 'VLLM::Worker')
  if [[ $workers -ge 1 ]]; then
    ok "${workers} VLLM::Worker process(es)"
  else
    bad "no VLLM::Worker process"
  fi

  if curl --noproxy '*' -sf -m 5 "http://${LWD_EDGE_HOST}:${LWD_EDGE_PORT}/v1/models" >/dev/null 2>&1; then
    ok "edge ${LWD_EDGE_PORT} answers /v1/models"
  else
    bad "edge ${LWD_EDGE_PORT} did not answer /v1/models"
  fi

  if tcp_open "$LWD_PROXY_HOST" "$LWD_PROXY_PORT"; then
    ok "LWD proxy ${LWD_PROXY_HOST}:${LWD_PROXY_PORT} accepts connections (it only serves POST /v1/chat/completions)"
  else
    bad "LWD proxy ${LWD_PROXY_HOST}:${LWD_PROXY_PORT} is not listening"
  fi

  if [[ $QUICK -eq 0 ]]; then
    echo "== one request straight to the edge =="
    reply=$(curl --noproxy '*' -s -m 240 "http://${LWD_EDGE_HOST}:${LWD_EDGE_PORT}/v1/chat/completions" \
      -H 'Content-Type: application/json' \
      -d '{"model":"'"$LWD_SERVED_MODEL_NAME"'","messages":[{"role":"user","content":"ping"}],"max_tokens":8}' 2>/dev/null)
    if grep -q '"choices"' <<<"$reply"; then
      ok "edge answered: $(head -c 120 <<<"$reply" | tr -d '\n')"
    else
      bad "edge did not answer with choices: $(head -c 200 <<<"$reply")"
    fi
  fi
fi

echo
printf '== %d ok, %d failed ==\n' "$pass" "$fail"
[[ $fail -eq 0 ]]
