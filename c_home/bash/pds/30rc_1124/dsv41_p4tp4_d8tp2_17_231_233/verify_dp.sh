#!/usr/bin/env bash
# Read-only post-startup check for the 17-231-233 edge/cloud deployment.
#
#   bash verify_dp.sh                  # auto-detect the host (17 = edge, 231 = prefill, 233 = decode)
#   bash verify_dp.sh --role decode    # force a role (edge | prefill | decode)
#   bash verify_dp.sh --quick          # skip the request through the edge
#
# Run it after the engines finished starting; at the ERROR log level of this
# package the "Application startup complete" line is not printed. The script
# writes nothing and starts or stops nothing.
#
# What separates this deployment from a look-alike:
#   * 231 runs 4 EngineCore processes (EngineCore_DP0..3) with 4 workers each (4 DP x 4 TP)
#   * 233 runs 8 EngineCore processes (EngineCore_DP0..7) with 2 workers each (8 DP x 2 TP)
#   * 231 answers on API 7100-7103 and coord 8460-8463, 233 on API 7100-7107 and coord 8470-8477
#   * 17 runs 1 worker, answers on 9060 and reaches the proxy on 231:8650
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
    *) printf 'Usage: bash %s [--role edge|prefill|decode] [--quick]\n' "$0" >&2; exit 2 ;;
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
  if [[ $local_ips == *"$LWD_DECODE_HOST"* ]]; then
    ROLE=decode
  elif [[ $local_ips == *"$LWD_PREFILL_HOST"* ]]; then
    ROLE=prefill
  elif [[ $local_ips == *"$LWD_EDGE_HOST"* ]]; then
    ROLE=edge
  else
    printf '[verify] cannot tell whether this host is %s (edge), %s (prefill) or %s (decode);\n' \
      "$LWD_EDGE_HOST" "$LWD_PREFILL_HOST" "$LWD_DECODE_HOST" >&2
    printf '[verify] hostname -I reports: %s\n' "${local_ips:-<empty>}" >&2
    printf '[verify] pass --role edge, prefill or decode explicitly.\n' >&2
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

check_api() { # port
  if curl --noproxy '*' -sf -m 5 "http://127.0.0.1:$1/v1/models" >/dev/null 2>&1; then
    ok "API server on 127.0.0.1:$1 answers /v1/models"
  else
    bad "API server on 127.0.0.1:$1 did not answer /v1/models"
  fi
}

check_coord() { # host port
  if tcp_open "$1" "$2"; then
    ok "coord_port $2 accepts connections"
  else
    bad "coord_port $2 is not listening (cloud DP not up?)"
  fi
}

check_cloud() { # dp-size tp-size host api-port-base coord-port-base
  local dp_size=$1 tp_size=$2 host=$3 port_base=$4 coord_base=$5 rank

  echo "== 1. engine core processes (one per DP rank) =="
  check_engine_cores "$dp_size"

  echo "== 2. worker processes =="
  check_workers "$((dp_size * tp_size))"

  echo "== 3. API server of every rank =="
  for ((rank = 0; rank < dp_size; rank++)); do
    check_api "$((port_base + rank))"
  done

  echo "== 4. topology coord ports (one per DP rank) =="
  for ((rank = 0; rank < dp_size; rank++)); do
    check_coord "$host" "$((coord_base + rank))"
  done
}

if [[ $ROLE == decode ]]; then
  check_cloud "$LWD_DECODE_DP_SIZE" "$LWD_DECODE_TP_SIZE" "$LWD_DECODE_HOST" \
    "$LWD_DECODE_PORT_BASE" "$LWD_DECODE_COORD_PORT_BASE"
elif [[ $ROLE == prefill ]]; then
  check_cloud "$LWD_PREFILL_DP_SIZE" "$LWD_PREFILL_TP_SIZE" "$LWD_PREFILL_HOST" \
    "$LWD_PREFILL_PORT_BASE" "$LWD_PREFILL_COORD_PORT_BASE"

  echo "== 5. producer KV handshake ports =="
  if ! command -v ss >/dev/null 2>&1; then
    note "ss not available, port check skipped"
  else
    kv_ports=$((LWD_PREFILL_DP_SIZE * LWD_PREFILL_TP_SIZE))
    kv_listening=0
    for ((index = 0; index < kv_ports; index++)); do
      if port_listening "$((LWD_PREFILL_KV_PORT_BASE + index))"; then
        kv_listening=$((kv_listening + 1))
      fi
    done
    if [[ $kv_listening -eq $kv_ports ]]; then
      ok "prefill binds all ${kv_ports} KV handshake ports ${LWD_PREFILL_KV_PORT_BASE}-$((LWD_PREFILL_KV_PORT_BASE + kv_ports - 1))"
    else
      bad "only ${kv_listening}/${kv_ports} prefill KV handshake ports are listening"
    fi
  fi
else
  echo "== edge checks (host ${LWD_EDGE_HOST}) =="
  check_workers 1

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
