#!/usr/bin/env bash
# Shared environment for centralized DeepSeek-V4.1-Flash PD disaggregation:
#   prefill 76.76.26.248  NPU 0-7  DP=8 TP=1  kv_producer 28010-28017
#   decode  76.76.26.250  NPU 0-7  DP=8 TP=1  kv_consumer 29010
#   proxy   76.76.26.248:9060
#
# Engine flags follow the native 950DT DP8/TP1 recipe in vllm-ascend v0.30.0
# DeepSeek-V4.1-Flash section 5.2.1. KV base ports move out of the eight-NPU
# reserved range as required by the same tag's generic PD guide; see README.md.
#
# Sourced, never executed. Hosts, model paths, ports, NICs and code locations
# may be overridden with the PD_* variables below. DP/TP are fixed because the
# directory name records this package's shape.
export PD_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PD_PYTHON="${PD_PYTHON:-python3}"
export CODEBASE_DIR="${CODEBASE_DIR:-/vllm-workspace}"
export PD_ASCEND_DIR="${PD_ASCEND_DIR:-$CODEBASE_DIR/vllm-ascend/examples/disaggregated_prefill_v1}"
export PYTHONPATH="$CODEBASE_DIR/vllm-ascend:$CODEBASE_DIR/vllm${PYTHONPATH:+:$PYTHONPATH}"

export PD_PREFILL_HOST="${PD_PREFILL_HOST:-76.76.26.248}"
export PD_DECODE_HOST="${PD_DECODE_HOST:-76.76.26.250}"
export PD_PROXY_HOST="${PD_PROXY_HOST:-$PD_PREFILL_HOST}"
export PD_MODEL="${PD_MODEL:-/weight/DeepSeek-V4.1-Flash-1214}"
export PD_PREFILL_MODEL="${PD_PREFILL_MODEL:-$PD_MODEL}"
export PD_DECODE_MODEL="${PD_DECODE_MODEL:-$PD_MODEL}"
export PD_SERVED_MODEL_NAME="${PD_SERVED_MODEL_NAME:-dsv41}"

# enp145s0f0 is the RoCE NIC on both 248 and 250 (confirmed by the operator).
# The official minimal containers need not contain iproute2, so do not rely on
# auto-detection by default. Set any of these explicitly empty to auto-detect
# with `ip`, or set them to another NIC. Unset and empty are intentionally
# different here, hence ${name-default} instead of ${name:-default}.
export PD_NIC_NAME="${PD_NIC_NAME-enp145s0f0}"
export PD_PREFILL_NIC="${PD_PREFILL_NIC-$PD_NIC_NAME}"
export PD_DECODE_NIC="${PD_DECODE_NIC-$PD_NIC_NAME}"

export PD_PREFILL_DP_SIZE=8
export PD_PREFILL_TP_SIZE=1
export PD_DECODE_DP_SIZE=8
export PD_DECODE_TP_SIZE=1
export PD_DEVICE_OFFSET="${PD_DEVICE_OFFSET:-0}"

export PD_MAX_MODEL_LEN="${PD_MAX_MODEL_LEN:-1048576}"
export PD_BLOCK_SIZE="${PD_BLOCK_SIZE:-128}"
export PD_ENABLE_DSPARK="${PD_ENABLE_DSPARK:-1}"
export PD_NUM_SPECULATIVE_TOKENS="${PD_NUM_SPECULATIVE_TOKENS:-5}"
export PD_PREFILL_GPU_MEM_UTIL="${PD_PREFILL_GPU_MEM_UTIL:-0.90}"
export PD_DECODE_GPU_MEM_UTIL="${PD_DECODE_GPU_MEM_UTIL:-0.92}"
export PD_PREFILL_MAX_NUM_SEQS="${PD_PREFILL_MAX_NUM_SEQS:-16}"
export PD_DECODE_MAX_NUM_SEQS="${PD_DECODE_MAX_NUM_SEQS:-64}"
export PD_PREFILL_MAX_NUM_BATCHED_TOKENS="${PD_PREFILL_MAX_NUM_BATCHED_TOKENS:-4096}"
export PD_DECODE_MAX_NUM_BATCHED_TOKENS="${PD_DECODE_MAX_NUM_BATCHED_TOKENS:-1024}"

export PD_PROXY_PORT="${PD_PROXY_PORT:-9060}"
export PD_PREFILL_PORT_BASE="${PD_PREFILL_PORT_BASE:-7100}"
export PD_DECODE_PORT_BASE="${PD_DECODE_PORT_BASE:-7100}"
export PD_PREFILL_DP_RPC_PORT="${PD_PREFILL_DP_RPC_PORT:-12321}"
export PD_DECODE_DP_RPC_PORT="${PD_DECODE_DP_RPC_PORT:-12321}"
# On an eight-NPU node AscendDirectTransport reserves 20000-27999. The native
# recipe's 26010/27010 fall in that range, so use the closest safe bases instead.
export PD_PREFILL_KV_PORT_BASE="${PD_PREFILL_KV_PORT_BASE:-28010}"
export PD_DECODE_KV_PORT_BASE="${PD_DECODE_KV_PORT_BASE:-29010}"

# Atlas 950 SuperPod default UB parameter plane. Automatic configuration
# requires HIXL >= 9.1.0. Empty global config selects the default; for UBoE an
# operator may explicitly supply {"comm_resource_config.protocol_desc":["uboe:device"]}.
export PD_ASCEND_LOCAL_COMM_RES="${PD_ASCEND_LOCAL_COMM_RES:-{\"version\":\"1.3\"}}"
export PD_ASCEND_GLOBAL_RESOURCE_CONFIG="${PD_ASCEND_GLOBAL_RESOURCE_CONFIG:-}"

export PD_LOG_DIR="${PD_LOG_DIR:-$PD_SCRIPT_DIR/logs}"
export PD_PROXY_WAIT_S="${PD_PROXY_WAIT_S:-36000}"
export PD_SKIP_BACKEND_WAIT="${PD_SKIP_BACKEND_WAIT:-0}"

PD_DRY_RUN=0
if [[ $# == 1 && $1 == --dry-run ]]; then
  PD_DRY_RUN=1
elif [[ $# != 0 ]]; then
  printf 'Usage: bash %s [--dry-run]\n' "$0" >&2
  exit 2
fi

pd_info() { printf '[pd] %s\n' "$*" >&2; }
pd_error() { printf '[pd][error] %s\n' "$*" >&2; }

# Resolve one role's local address, checkpoint and NIC, then set the runtime
# environment shared by all ranks. No UCX/LWD variables are used here: this is
# centralized Mooncake PD, not an edge/cloud LWD deployment.
pd_runtime_env() {
  local role=$1 host nic
  case $role in
    prefill)
      host=$PD_PREFILL_HOST nic=$PD_PREFILL_NIC PD_LOCAL_MODEL=$PD_PREFILL_MODEL
      ;;
    decode)
      host=$PD_DECODE_HOST nic=$PD_DECODE_NIC PD_LOCAL_MODEL=$PD_DECODE_MODEL
      ;;
    *) pd_error "role must be prefill or decode, got $role"; return 2 ;;
  esac
  export PD_LOCAL_HOST=$host PD_LOCAL_MODEL

  if [[ -z $nic ]] && command -v ip >/dev/null 2>&1; then
    nic=$(ip -o -4 addr show | awk -v ip="$host" '{split($4, a, "/"); if (a[1] == ip) {print $2; exit}}')
  fi
  if [[ -z $nic ]]; then
    if [[ $PD_DRY_RUN == 1 ]]; then
      nic='<auto-detect-on-host>'
    else
      if ! command -v ip >/dev/null 2>&1; then
        pd_error "the ip command is unavailable; set PD_${role^^}_NIC explicitly (enp145s0f0 on this host)"
      else
        pd_error "cannot find a NIC owning $host; set PD_${role^^}_NIC explicitly"
      fi
      exit 6
    fi
  fi
  if [[ $PD_DRY_RUN != 1 && -d /sys/class/net && ! -d /sys/class/net/$nic ]]; then
    pd_error "NIC $nic does not exist under /sys/class/net; set PD_${role^^}_NIC to the service NIC"
    exit 6
  fi
  export PD_LOCAL_NIC=$nic

  unset ftp_proxy https_proxy http_proxy all_proxy FTP_PROXY HTTPS_PROXY HTTP_PROXY ALL_PROXY
  export VLLM_HOST_IP=$host
  export HCCL_IF_IP=$host
  export GLOO_SOCKET_IFNAME=$nic
  export TP_SOCKET_IFNAME=$nic
  export HCCL_SOCKET_IFNAME=$nic
  export VLLM_USE_V2_MODEL_RUNNER=1
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
  export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
  export HCCL_OP_EXPANSION_MODE=CCU_SCHED
  export HCCL_EXEC_TIMEOUT=2040
  export HCCL_CONNECT_TIMEOUT=1200
  export OMP_PROC_BIND=false
  export OMP_NUM_THREADS=10
  export ASCEND_LOCAL_COMM_RES=$PD_ASCEND_LOCAL_COMM_RES
  if [[ -n $PD_ASCEND_GLOBAL_RESOURCE_CONFIG ]]; then
    export ASCEND_GLOBAL_RESOURCE_CONFIG=$PD_ASCEND_GLOBAL_RESOURCE_CONFIG
  else
    unset ASCEND_GLOBAL_RESOURCE_CONFIG
  fi
  # Ascend 950PR/950DT do not support HCCL_INTRA_ROCE_ENABLE. The A3 reference
  # package sets it to 1, but here it makes HCCL select invalid config addresses.
  unset HCCL_INTRA_ROCE_ENABLE
}

pd_require_model() {
  local model=$1
  if [[ -f $model/config.json ]]; then
    return 0
  fi
  if [[ $PD_DRY_RUN == 1 ]]; then
    pd_info "(dry-run) checkpoint not inspected: $model"
    return 0
  fi
  pd_error "no config.json under $model"
  pd_error "set PD_MODEL, PD_PREFILL_MODEL or PD_DECODE_MODEL to the local MXFP checkpoint"
  exit 8
}

# Refuse to start a real engine when one of its externally visible ports is
# already occupied. Dry-run only reports the collision and remains host-neutral.
pd_preflight() {
  local port
  for port in "$@"; do
    if command -v ss >/dev/null 2>&1 && [[ -n $(ss -ltnH "sport = :${port}" 2>/dev/null) ]]; then
      if [[ $PD_DRY_RUN == 1 ]]; then
        pd_info "(dry-run) port $port is currently occupied on this machine"
      else
        pd_error "port $port is already in use:"
        ss -ltnp "sport = :${port}" >&2 || true
        exit 1
      fi
    fi
  done
}

# One TP=1 rank owns one logical device. Keep the generic formula so dry-run
# proves that rank r maps to device offset+r on both stages.
pd_rank_devices() {
  local rank=$1 tp=$2 card list=""
  local first=$((PD_DEVICE_OFFSET + rank * tp))
  local last=$((first + tp - 1))
  for ((card = first; card <= last; card++)); do
    list+="${list:+,}$card"
  done
  printf '%s' "$list"
}

# Start one independent vllm process per external DP rank. Each rank writes its
# own log; Ctrl+C reaches the whole foreground process group. The first rank to
# fail stops the other ranks so a partial group cannot remain serving traffic.
pd_run_ranks() {
  local launcher=$1 dp_size=$2 rank pid status remaining
  local -a pids=()
  for ((rank = 0; rank < dp_size; rank++)); do
    if [[ $PD_DRY_RUN == 1 ]]; then
      ( "$launcher" "$rank" )
    else
      "$launcher" "$rank" &
      pids+=("$!")
    fi
  done
  if [[ $PD_DRY_RUN == 1 ]]; then
    return 0
  fi

  # wait -n without IDs reaps any one of this script's rank children. There are
  # no other background jobs in the launcher, so dp_size calls reap all ranks.
  remaining=$dp_size
  while ((remaining > 0)); do
    status=0
    if wait -n; then
      status=0
    else
      status=$?
    fi
    remaining=$((remaining - 1))
    if [[ $status == 0 ]]; then
      continue
    fi
    pd_error "a DP rank exited with status $status; stopping the other ranks"
    kill "${pids[@]}" >/dev/null 2>&1 || true
    for pid in "${pids[@]}"; do
      wait "$pid" 2>/dev/null || true
    done
    return "$status"
  done
  return 0
}

# Run one service, or emit one compact JSON record in dry-run mode. JSON-valued
# flags are parsed during dry-run so malformed quoting fails before using NPUs.
pd_run() {
  local label=$1 command
  shift
  unset ftp_proxy https_proxy http_proxy all_proxy FTP_PROXY HTTPS_PROXY HTTP_PROXY ALL_PROXY
  if [[ $PD_DRY_RUN == 1 ]]; then
    LD_PRELOAD= "$PD_PYTHON" - "$label" "$@" <<'PY'
import json
import os
import sys

label, argv = sys.argv[1], sys.argv[2:]
for index, flag in enumerate(argv[:-1]):
    if flag in {
        "--additional-config",
        "--compilation-config",
        "--engram-config",
        "--kv-transfer-config",
        "--speculative-config",
    }:
        try:
            json.loads(argv[index + 1])
        except ValueError as exc:
            print("invalid JSON after %s: %s" % (flag, exc), file=sys.stderr)
            sys.exit(2)
names = (
    "PYTHONPATH", "VLLM_HOST_IP", "MASTER_ADDR", "HCCL_IF_IP",
    "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME",
    "ASCEND_RT_VISIBLE_DEVICES", "ASCEND_LOCAL_COMM_RES",
    "ASCEND_GLOBAL_RESOURCE_CONFIG", "VLLM_USE_V2_MODEL_RUNNER",
    "VLLM_WORKER_MULTIPROC_METHOD", "VLLM_ENGINE_READY_TIMEOUT_S",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "VLLM_LOGGING_LEVEL",
    "HCCL_EXEC_TIMEOUT", "HCCL_CONNECT_TIMEOUT", "HCCL_BUFFSIZE",
    "HCCL_OP_EXPANSION_MODE", "HCCL_INTRA_ROCE_ENABLE", "OMP_PROC_BIND",
    "OMP_NUM_THREADS", "TASK_QUEUE_ENABLE", "PYTORCH_NPU_ALLOC_CONF",
    "LD_LIBRARY_PATH", "LD_PRELOAD",
)
print(json.dumps({
    "label": label,
    "command": argv,
    "environment": {name: os.environ.get(name) for name in names},
}, ensure_ascii=False))
PY
    return 0
  fi
  mkdir -p "$PD_LOG_DIR"
  printf '[pd] %s -> %s/%s.log\n' "$label" "$PD_LOG_DIR" "$label" >&2
  printf -v command '%q ' "$@"
  printf '%s\n' "${command% }" >"$PD_LOG_DIR/$label.log"
  # In a rank subshell exec preserves its PID for the engine itself, so the
  # first-error handling above signals the engine rather than a tee wrapper.
  exec "$@" > >(tee -a "$PD_LOG_DIR/$label.log") 2>&1
}
