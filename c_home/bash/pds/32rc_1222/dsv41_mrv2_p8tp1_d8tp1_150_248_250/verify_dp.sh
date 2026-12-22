#!/usr/bin/env bash
# Read-only post-startup check. Run on 150, 248 or 250.
#   bash verify_dp.sh [--role edge|prefill|decode|proxy] [--quick]
set -uo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

ROLE=auto
QUICK=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --role)
      ROLE=${2:-}
      shift 2
      ;;
    --quick) QUICK=1; shift ;;
    *) printf 'Usage: bash %s [--role edge|prefill|decode|proxy] [--quick]\n' "$0" >&2; exit 2 ;;
  esac
done
set --
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

if [[ $ROLE == auto ]]; then
  addresses=$(hostname -I 2>/dev/null || true)
  if [[ $addresses == *"$LWD_EDGE_HOST"* ]]; then
    ROLE=edge
  elif [[ $addresses == *"$LWD_PREFILL_HOST"* ]]; then
    ROLE=prefill
  elif [[ $addresses == *"$LWD_DECODE_HOST"* ]]; then
    ROLE=decode
  else
    ROLE=proxy
  fi
fi

pass=0
fail=0
ok() { printf '  [ OK ] %s\n' "$*"; pass=$((pass + 1)); }
bad() { printf '  [FAIL] %s\n' "$*"; fail=$((fail + 1)); }

probe() {
  local host=$1 port=$2 path=$3
  curl --noproxy '*' -fsS -m 8 "http://${host}:${port}${path}" >/dev/null 2>&1
}

tcp_open() {
  timeout 3 bash -c "exec 3<>/dev/tcp/$1/$2" 2>/dev/null
}

check_engines() {
  local role=$1 host=$2 base=$3 rank port
  echo "== $role API endpoints =="
  for ((rank = 0; rank < 8; rank++)); do
    port=$((base + rank))
    if probe "$host" "$port" /v1/models; then
      ok "$role rank $rank answers $host:$port/v1/models"
    else
      bad "$role rank $rank does not answer $host:$port/v1/models"
    fi
  done
}

check_coord() {
  local role=$1 host=$2 base=$3 rank
  echo "== $role coord ports =="
  for ((rank = 0; rank < 8; rank++)); do
    if tcp_open "$host" "$((base + rank))"; then
      ok "$role coord port $((base + rank)) accepts connections"
    else
      bad "$role coord port $((base + rank)) is not listening"
    fi
  done
}

case $ROLE in
  edge)
    echo "== edge =="
    if probe "$LWD_EDGE_HOST" "$LWD_EDGE_PORT" /v1/models; then
      ok "edge answers $LWD_EDGE_HOST:$LWD_EDGE_PORT/v1/models"
    else
      bad "edge does not answer $LWD_EDGE_HOST:$LWD_EDGE_PORT/v1/models"
    fi
    if tcp_open "$LWD_PROXY_HOST" "$LWD_PROXY_PORT"; then
      ok "LWD proxy $LWD_PROXY_HOST:$LWD_PROXY_PORT accepts connections"
    else
      bad "LWD proxy $LWD_PROXY_HOST:$LWD_PROXY_PORT is not listening"
    fi
    ;;
  prefill)
    check_engines prefill "$LWD_PREFILL_HOST" "$LWD_PREFILL_PORT_BASE"
    check_coord prefill "$LWD_PREFILL_HOST" "$LWD_PREFILL_COORD_PORT_BASE"
    ;;
  decode)
    check_engines decode "$LWD_DECODE_HOST" "$LWD_DECODE_PORT_BASE"
    check_coord decode "$LWD_DECODE_HOST" "$LWD_DECODE_COORD_PORT_BASE"
    ;;
  proxy)
    if tcp_open "$LWD_PROXY_HOST" "$LWD_PROXY_PORT"; then
      ok "LWD proxy $LWD_PROXY_HOST:$LWD_PROXY_PORT accepts connections"
    else
      bad "LWD proxy $LWD_PROXY_HOST:$LWD_PROXY_PORT is not listening"
    fi
    ;;
  *) printf '[verify] invalid role: %s\n' "$ROLE" >&2; exit 2 ;;
esac

if [[ $QUICK == 0 && $ROLE == edge ]]; then
  echo "== one request through the edge =="
  reply=$(curl --noproxy '*' -fsS -m 300 "http://${LWD_EDGE_HOST}:${LWD_EDGE_PORT}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"'"$LWD_SERVED_MODEL_NAME"'","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"temperature":0,"max_completion_tokens":32}' 2>/dev/null)
  if printf '%s' "$reply" | "$LWD_PYTHON" -c 'import json, sys
data = json.load(sys.stdin)
choices = data.get("choices")
assert isinstance(choices, list) and choices, data' 2>/dev/null; then
    ok "edge returned HTTP success with a non-empty choices array"
  else
    bad "edge request failed: $(head -c 300 <<<"$reply")"
  fi
fi

echo
printf '== role=%s: %d ok, %d failed ==\n' "$ROLE" "$pass" "$fail"
[[ $fail -eq 0 ]]
