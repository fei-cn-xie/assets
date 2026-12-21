#!/usr/bin/env bash
# Read-only post-startup verification. Run on 248, 250, or a host that can
# reach the proxy. Nothing is started, stopped or written by this script.
set -uo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

ROLE=auto
QUICK=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --role)
      [[ $# -ge 2 ]] || { printf 'Usage: bash %s [--role auto|prefill|decode|proxy] [--quick]\n' "$0" >&2; exit 2; }
      ROLE=$2
      shift 2
      ;;
    --quick) QUICK=1; shift ;;
    *) printf 'Usage: bash %s [--role auto|prefill|decode|proxy] [--quick]\n' "$0" >&2; exit 2 ;;
  esac
done
# env.sh validates positional parameters; verification options are not for it.
set --
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

if [[ $ROLE == auto ]]; then
  addresses=$(hostname -I 2>/dev/null || true)
  if command -v ip >/dev/null 2>&1; then
    addresses="$addresses $(ip -o -4 addr show 2>/dev/null)"
  fi
  if [[ $addresses == *"$PD_PREFILL_HOST"* ]]; then
    ROLE=prefill
  elif [[ $addresses == *"$PD_DECODE_HOST"* ]]; then
    ROLE=decode
  else
    ROLE=proxy
  fi
fi
if [[ $ROLE != prefill && $ROLE != decode && $ROLE != proxy ]]; then
  printf '[verify] invalid role: %s\n' "$ROLE" >&2
  exit 2
fi

pass=0
fail=0
ok() { printf '  [ OK ] %s\n' "$*"; pass=$((pass + 1)); }
bad() { printf '  [FAIL] %s\n' "$*"; fail=$((fail + 1)); }
note() { printf '  ...    %s\n' "$*"; }

probe() {
  local host=$1 port=$2 path=$3
  curl --noproxy '*' -fsS -m 8 "http://${host}:${port}${path}" >/dev/null 2>&1
}

check_engines() {
  local role=$1 host=$2 base=$3
  local rank port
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

check_proxy() {
  local body
  echo "== proxy =="
  if body=$(curl --noproxy '*' -fsS -m 8 "http://${PD_PROXY_HOST}:${PD_PROXY_PORT}/healthcheck" 2>/dev/null) && \
    printf '%s' "$body" | "$PD_PYTHON" -c 'import json, sys
data = json.load(sys.stdin)
assert data.get("status") == "ok", data
assert data.get("prefill_instances") == 8, data
assert data.get("decode_instances") == 8, data' 2>/dev/null; then
    ok "proxy is healthy with 8 Prefill + 8 Decode registered instances"
  else
    bad "proxy healthcheck is not status=ok with 8P + 8D: ${body:-<no response>}"
  fi
}

case $ROLE in
  prefill)
    check_engines prefill "$PD_PREFILL_HOST" "$PD_PREFILL_PORT_BASE"
    echo "== Prefill KV handshake listeners =="
    if command -v ss >/dev/null 2>&1 && [[ $(hostname -I 2>/dev/null) == *"$PD_PREFILL_HOST"* ]]; then
      for ((rank = 0; rank < 8; rank++)); do
        port=$((PD_PREFILL_KV_PORT_BASE + rank))
        if [[ -n $(ss -ltnH "sport = :${port}" 2>/dev/null) ]]; then
          ok "KV producer port $port is listening"
        else
          bad "KV producer port $port is not listening"
        fi
      done
    else
      note "run locally on 248 with ss installed to check ports ${PD_PREFILL_KV_PORT_BASE}-$((PD_PREFILL_KV_PORT_BASE + 7))"
    fi
    check_proxy
    ;;
  decode)
    check_engines decode "$PD_DECODE_HOST" "$PD_DECODE_PORT_BASE"
    ;;
  proxy)
    check_proxy
    ;;
esac

if [[ $QUICK == 0 && $ROLE != decode ]]; then
  echo "== one request through the proxy =="
  reply=$(curl --noproxy '*' -fsS -m 300 "http://${PD_PROXY_HOST}:${PD_PROXY_PORT}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"'"$PD_SERVED_MODEL_NAME"'","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"temperature":0,"max_completion_tokens":32}' 2>/dev/null)
  if printf '%s' "$reply" | "$PD_PYTHON" -c 'import json, sys
data = json.load(sys.stdin)
choices = data.get("choices")
assert isinstance(choices, list) and choices, data' 2>/dev/null; then
    ok "proxy returned HTTP success with a non-empty choices array"
  else
    bad "proxy request failed: $(head -c 300 <<<"$reply")"
    note "inspect the P/D logs for MooncakeHybridConnector transfer errors"
  fi
fi

echo
printf '== role=%s: %d ok, %d failed ==\n' "$ROLE" "$pass" "$fail"
[[ $fail -eq 0 ]]
