#!/usr/bin/env bash
# Restricted LWD edge/cloud PD deployment of DeepSeek-V4.1-Flash-1214 on
# feat/lwd-cloud-v2:
#   edge    76.76.26.150  NPU 1    TP=1 DP=1   -> client API 9060
#   cloud 0 76.76.26.248  NPU 0-7  DP=8 TP=1   prefill, Mooncake producer
#   cloud 1 76.76.26.250  NPU 0-7  DP=8 TP=1   decode, Mooncake consumer
#   proxy   76.76.26.248:8650                  LWD PD proxy (CPU only)
#
# V2 is enabled only on the A5 clouds. The A2 edge stays on V1. DSpark and all
# other speculation are disabled on every role, and PD uses tail token IDs.
CODEBASE_DIR="${CODEBASE_DIR:-/vllm-workspace}"
LWD_PYTHON="${LWD_PYTHON:-python3}"
LWD_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LWD_TOPOLOGY="${LWD_TOPOLOGY:-$LWD_SCRIPT_DIR/pd_host_topology.yaml}"
export LWD_TOPOLOGY
LWD_PROXY_CONFIG="${LWD_PROXY_CONFIG:-$LWD_SCRIPT_DIR/pd_proxy.json}"
LWD_LOG_DIR="${LWD_LOG_DIR:-$LWD_SCRIPT_DIR/logs}"

LWD_EDGE_HOST="${LWD_EDGE_HOST:-76.76.26.150}"
LWD_EDGE_NIC="${LWD_EDGE_NIC:-enp131s0f0}"
LWD_EDGE_UCX_DEVICES="${LWD_EDGE_UCX_DEVICES:-rocep131s0f0:1,enp131s0f0}"
LWD_EDGE_MODEL="${LWD_EDGE_MODEL:-/home/weight/DeepSeek-V4.1-Flash-1214}"
LWD_PREFILL_HOST="${LWD_PREFILL_HOST:-76.76.26.248}"
LWD_PREFILL_NIC="${LWD_PREFILL_NIC:-enp145s0f0}"
LWD_PREFILL_UCX_DEVICES="${LWD_PREFILL_UCX_DEVICES:-rocep145s0f0:1,enp145s0f0}"
LWD_PREFILL_MODEL="${LWD_PREFILL_MODEL:-/weight/DeepSeek-V4.1-Flash-1214}"
LWD_DECODE_HOST="${LWD_DECODE_HOST:-76.76.26.250}"
LWD_DECODE_NIC="${LWD_DECODE_NIC:-enp145s0f0}"
LWD_DECODE_UCX_DEVICES="${LWD_DECODE_UCX_DEVICES:-rocep145s0f0:1,enp145s0f0}"
LWD_DECODE_MODEL="${LWD_DECODE_MODEL:-/weight/DeepSeek-V4.1-Flash-1214}"
LWD_PROXY_HOST="${LWD_PROXY_HOST:-76.76.26.248}"
LWD_TENANT_KEY_FILE="${LWD_TENANT_KEY_FILE:-/vllm-workspace/lwd_tenant.key}"

LWD_EDGE_DEVICES="${LWD_EDGE_DEVICES:-1}"
LWD_PREFILL_DP_SIZE=8
LWD_PREFILL_TP_SIZE=1
LWD_DECODE_DP_SIZE=8
LWD_DECODE_TP_SIZE=1
LWD_DEVICE_OFFSET="${LWD_DEVICE_OFFSET:-0}"

LWD_SERVED_MODEL_NAME="${LWD_SERVED_MODEL_NAME:-dsv41}"
LWD_MAX_MODEL_LEN="${LWD_MAX_MODEL_LEN:-1048576}"
LWD_BLOCK_SIZE="${LWD_BLOCK_SIZE:-128}"
LWD_EDGE_GPU_MEM_UTIL="${LWD_EDGE_GPU_MEM_UTIL:-0.90}"
LWD_EDGE_MAX_NUM_SEQS="${LWD_EDGE_MAX_NUM_SEQS:-16}"
LWD_EDGE_MAX_NUM_BATCHED_TOKENS="${LWD_EDGE_MAX_NUM_BATCHED_TOKENS:-4096}"
LWD_PREFILL_GPU_MEM_UTIL="${LWD_PREFILL_GPU_MEM_UTIL:-0.90}"
LWD_PREFILL_MAX_NUM_SEQS="${LWD_PREFILL_MAX_NUM_SEQS:-16}"
LWD_PREFILL_MAX_NUM_BATCHED_TOKENS="${LWD_PREFILL_MAX_NUM_BATCHED_TOKENS:-4096}"
LWD_DECODE_GPU_MEM_UTIL="${LWD_DECODE_GPU_MEM_UTIL:-0.92}"
LWD_DECODE_MAX_NUM_SEQS="${LWD_DECODE_MAX_NUM_SEQS:-64}"
LWD_DECODE_MAX_NUM_BATCHED_TOKENS="${LWD_DECODE_MAX_NUM_BATCHED_TOKENS:-1024}"

LWD_EDGE_PORT="${LWD_EDGE_PORT:-9060}"
LWD_PROXY_PORT="${LWD_PROXY_PORT:-8650}"
LWD_PREFILL_PORT_BASE="${LWD_PREFILL_PORT_BASE:-7100}"
LWD_PREFILL_DP_RPC_PORT="${LWD_PREFILL_DP_RPC_PORT:-12321}"
LWD_PREFILL_KV_PORT_BASE="${LWD_PREFILL_KV_PORT_BASE:-28010}"
LWD_PREFILL_CTRL_PORT_BASE="${LWD_PREFILL_CTRL_PORT_BASE:-6260}"
LWD_PREFILL_DATA_PORT_BASE="${LWD_PREFILL_DATA_PORT_BASE:-7260}"
LWD_PREFILL_COORD_PORT_BASE="${LWD_PREFILL_COORD_PORT_BASE:-8460}"
LWD_PREFILL_MASTER_PORT="${LWD_PREFILL_MASTER_PORT:-29525}"
LWD_DECODE_PORT_BASE="${LWD_DECODE_PORT_BASE:-7100}"
LWD_DECODE_DP_RPC_PORT="${LWD_DECODE_DP_RPC_PORT:-12321}"
LWD_DECODE_KV_PORT_BASE="${LWD_DECODE_KV_PORT_BASE:-29010}"
LWD_DECODE_CTRL_PORT_BASE="${LWD_DECODE_CTRL_PORT_BASE:-6270}"
LWD_DECODE_DATA_PORT_BASE="${LWD_DECODE_DATA_PORT_BASE:-7270}"
LWD_DECODE_COORD_PORT_BASE="${LWD_DECODE_COORD_PORT_BASE:-8470}"
LWD_DECODE_MASTER_PORT="${LWD_DECODE_MASTER_PORT:-29526}"
LWD_EDGE_MASTER_PORT="${LWD_EDGE_MASTER_PORT:-29527}"

UCX_TLS=rc_verbs,tcp,self
LWD_UCX_LIB_DIR="${LWD_UCX_LIB_DIR:-$CODEBASE_DIR/ucx/lib}"
LWD_MOONCAKE_LIB="${LWD_MOONCAKE_LIB:-/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake}"

LWD_DRY_RUN=0
if [[ $# == 1 && $1 == --dry-run ]]; then
  LWD_DRY_RUN=1
elif [[ $# != 0 ]]; then
  printf 'Usage: bash %s [--dry-run]\n' "$0" >&2
  exit 2
fi

lwd_log_env() {
  export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
  export VLLM_LWD_LOG_LEVEL="${VLLM_LWD_LOG_LEVEL:-INFO}"
}

lwd_error() { printf '[lwd][error] %s\n' "$*" >&2; }

lwd_runtime_env() {
  export VLLM_WORKER_MULTIPROC_METHOD=spawn
  export VLLM_ENGINE_READY_TIMEOUT_S=36000
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
  export HCCL_CONNECT_TIMEOUT=1200
  export HCCL_EXEC_TIMEOUT=2040
  export HCCL_OP_EXPANSION_MODE=CCU_SCHED
  export OMP_PROC_BIND=false
  export OMP_NUM_THREADS=10
  export TASK_QUEUE_ENABLE=1
  export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
  export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
  unset ASCEND_GLOBAL_RESOURCE_CONFIG HCCL_INTRA_ROCE_ENABLE
}

lwd_host_env() {
  local role=$1 host nic ucx_devices
  case $role in
    edge) host=$LWD_EDGE_HOST nic=$LWD_EDGE_NIC ucx_devices=$LWD_EDGE_UCX_DEVICES ;;
    prefill) host=$LWD_PREFILL_HOST nic=$LWD_PREFILL_NIC ucx_devices=$LWD_PREFILL_UCX_DEVICES ;;
    decode) host=$LWD_DECODE_HOST nic=$LWD_DECODE_NIC ucx_devices=$LWD_DECODE_UCX_DEVICES ;;
    *) lwd_error "lwd_host_env: unknown role $role"; return 2 ;;
  esac
  export VLLM_HOST_IP="$host"
  export MASTER_ADDR="$host"
  export GLOO_SOCKET_IFNAME="$nic"
  export TP_SOCKET_IFNAME="$nic"
  export HCCL_SOCKET_IFNAME="$nic"
  if [[ $role == edge ]]; then
    export HCCL_IF_IP="$host"
    unset UCX_IB_GID_INDEX
  else
    # enp145s0f0 owns 51.x, not the 76.x service address. Let HCCL use the NIC's
    # own address instead of forcing the unrelated service IP onto it.
    unset HCCL_IF_IP
    export UCX_IB_GID_INDEX=0
  fi
  export UCX_TLS
  export UCX_NET_DEVICES="$ucx_devices"
  unset UCX_IB_NUM_PATHS UCX_MAX_RNDV_LANES
  export UCX_IB_MTU=1024
  export UCX_RNDV_THRESH=512
  export UCX_PROTO_ENABLE=n
  export UCX_RNDV_SCHEME=put_zcopy
  export LD_LIBRARY_PATH="$LWD_UCX_LIB_DIR:/usr/local/lib:$LWD_MOONCAKE_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

lwd_require_ucx_runtime() {
  local role=$1
  if [[ $LWD_DRY_RUN == 1 ]]; then
    return 0
  fi
  if ! ls "$LWD_UCX_LIB_DIR"/libucp.so* >/dev/null 2>&1; then
    lwd_error "libucp not found under $LWD_UCX_LIB_DIR"
    exit 5
  fi
  if [[ $role == edge ]]; then
    return 0
  fi
  lwd_check_rootinfo
}

# Compare every RootInfo EID with the current NPU dev_info output. This catches
# stale image-baked rootinfo (for example df00 vs the current df01) before the
# model reaches hcclCommInitRootInfoConfig.
lwd_check_rootinfo() {
  if [[ ! -f /etc/hccl_rootinfo.json ]]; then
    lwd_error "/etc/hccl_rootinfo.json is missing; bind-mount the host's current file read-only"
    exit 6
  fi
  if ! command -v hccn_tool >/dev/null 2>&1; then
    lwd_error "hccn_tool is unavailable; cannot validate RootInfo against the current NPU EIDs"
    exit 6
  fi
  "$LWD_PYTHON" - <<'PY'
import json
import re
import subprocess
import sys

path = "/etc/hccl_rootinfo.json"
with open(path, encoding="utf-8") as f:
    root = json.load(f)

normalize = lambda value: value.replace(":", "").lower()
actual = {}
for device in range(8):
    result = subprocess.run(
        ["hccn_tool", "-g", "-dev_info", "-i", str(device)],
        check=True,
        capture_output=True,
        text=True,
    )
    actual[device] = {
        normalize(value)
        for value in re.findall(r"\b[0-9a-f]{4}(?::[0-9a-f]{4}){7}\b", result.stdout)
    }

missing = []
for rank in root.get("rank_list", []):
    device = int(rank["device_id"])
    current = actual.get(device, set())
    for level in rank.get("level_list", []):
        for item in level.get("rank_addr_list", []):
            if item.get("addr_type") != "EID":
                continue
            eid = normalize(item["addr"])
            if eid not in current:
                missing.append((device, item.get("ports"), eid))

if missing:
    print("[lwd][error] RootInfo EIDs do not match current hccn_tool dev_info:", file=sys.stderr)
    for device, ports, eid in missing[:12]:
        print(f"  device={device} ports={ports} stale_eid={eid}", file=sys.stderr)
    print("  Rebuild the container with the host's current RootInfo mounted read-only:", file=sys.stderr)
    print("  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro", file=sys.stderr)
    print("  Do not copy one host's RootInfo to another host or hand-edit EIDs.", file=sys.stderr)
    sys.exit(1)
print("[lwd][preflight] RootInfo EIDs match all 8 NPUs")
PY
}

lwd_require_model() {
  local role=$1 model
  case $role in
    edge) model=$LWD_EDGE_MODEL ;;
    prefill) model=$LWD_PREFILL_MODEL ;;
    decode) model=$LWD_DECODE_MODEL ;;
  esac
  if [[ ! -f $model/config.json && $LWD_DRY_RUN != 1 ]]; then
    lwd_error "no config.json under $model"
    exit 8
  fi
}

lwd_require_tenant_key() {
  if [[ $LWD_DRY_RUN == 1 ]]; then
    return 0
  fi
  if [[ ! -r $LWD_TENANT_KEY_FILE || $(wc -c <"$LWD_TENANT_KEY_FILE") -lt 16 ]]; then
    lwd_error "create a tenant key of at least 16 bytes on $LWD_EDGE_HOST:"
    lwd_error "(umask 077; head -c 32 /dev/urandom > $LWD_TENANT_KEY_FILE)"
    exit 9
  fi
}

lwd_preflight() {
  local port
  for port in "$@"; do
    if command -v ss >/dev/null 2>&1 && [[ -n $(ss -ltnH "sport = :${port}" 2>/dev/null) ]]; then
      lwd_error "port $port is already in use:"
      ss -ltnp "sport = :${port}" >&2 || true
      if [[ $LWD_DRY_RUN != 1 ]]; then
        exit 1
      fi
    fi
  done
}

lwd_wait_cloud_listeners() {
  if [[ $LWD_DRY_RUN == 1 ]]; then
    return 0
  fi
  local deadline=$((SECONDS + 3600)) rank ready
  while :; do
    ready=1
    for rank in 0 1 2 3 4 5 6 7; do
      for spec in \
        "$LWD_PREFILL_HOST $((LWD_PREFILL_CTRL_PORT_BASE + rank))" \
        "$LWD_PREFILL_HOST $((LWD_PREFILL_DATA_PORT_BASE + rank))" \
        "$LWD_PREFILL_HOST $((LWD_PREFILL_COORD_PORT_BASE + rank))" \
        "$LWD_DECODE_HOST $((LWD_DECODE_CTRL_PORT_BASE + rank))" \
        "$LWD_DECODE_HOST $((LWD_DECODE_DATA_PORT_BASE + rank))" \
        "$LWD_DECODE_HOST $((LWD_DECODE_COORD_PORT_BASE + rank))"; do
        if ! timeout 3 bash -c "exec 3<>/dev/tcp/${spec% *}/${spec#* }" 2>/dev/null; then
          ready=0
        fi
      done
    done
    if ! timeout 3 bash -c "exec 3<>/dev/tcp/$LWD_PROXY_HOST/$LWD_PROXY_PORT" 2>/dev/null; then
      ready=0
    fi
    if [[ $ready == 1 ]]; then
      return 0
    fi
    if ((SECONDS >= deadline)); then
      lwd_error "cloud listeners or the LWD proxy are not ready"
      exit 7
    fi
    sleep 5
  done
}

lwd_rank_devices() {
  local rank=$1 tp=$2 card list=""
  local first=$((LWD_DEVICE_OFFSET + rank * tp))
  local last=$((first + tp - 1))
  for ((card = first; card <= last; card++)); do
    list+="${list:+,}$card"
  done
  printf '%s' "$list"
}

lwd_topology_json() {
  "$LWD_PYTHON" -c 'import json, os; print(json.dumps(os.environ["LWD_TOPOLOGY"]))'
}

lwd_run_ranks() {
  local launcher=$1 dp_size=$2 rank pid status remaining
  local -a pids=()
  for ((rank = 0; rank < dp_size; rank++)); do
    if [[ $LWD_DRY_RUN == 1 ]]; then
      ( "$launcher" "$rank" )
    else
      "$launcher" "$rank" &
      pids+=("$!")
    fi
  done
  if [[ $LWD_DRY_RUN == 1 ]]; then
    return 0
  fi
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
    lwd_error "a DP rank exited with status $status; stopping the other ranks"
    kill "${pids[@]}" >/dev/null 2>&1 || true
    for pid in "${pids[@]}"; do
      wait "$pid" 2>/dev/null || true
    done
    return "$status"
  done
  return 0
}

lwd_run() {
  local label=$1 command
  shift
  unset ftp_proxy https_proxy http_proxy all_proxy FTP_PROXY HTTPS_PROXY HTTP_PROXY ALL_PROXY
  export PYTHONPATH="$CODEBASE_DIR/vllm-ascend:$CODEBASE_DIR/vllm${PYTHONPATH:+:$PYTHONPATH}"
  if [[ $LWD_DRY_RUN == 1 ]]; then
    "$LWD_PYTHON" - "$label" "$@" <<'PY'
import json
import os
import sys

label, argv = sys.argv[1], sys.argv[2:]
for index, flag in enumerate(argv[:-1]):
    if flag in {"--additional-config", "--compilation-config", "--engram-config", "--kv-transfer-config", "--speculative-config"}:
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
    "VLLM_LWD_LOG_LEVEL", "VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE",
    "UCX_TLS", "UCX_NET_DEVICES", "UCX_IB_GID_INDEX", "UCX_IB_MTU",
    "UCX_RNDV_THRESH", "UCX_PROTO_ENABLE", "UCX_RNDV_SCHEME",
    "HCCL_EXEC_TIMEOUT", "HCCL_CONNECT_TIMEOUT", "HCCL_BUFFSIZE",
    "HCCL_OP_EXPANSION_MODE", "HCCL_INTRA_ROCE_ENABLE", "OMP_PROC_BIND",
    "OMP_NUM_THREADS", "TASK_QUEUE_ENABLE", "PYTORCH_NPU_ALLOC_CONF",
    "LD_LIBRARY_PATH",
)
print(json.dumps({
    "label": label,
    "command": argv,
    "environment": {name: os.environ.get(name) for name in names},
}, ensure_ascii=False))
PY
    return 0
  fi
  mkdir -p "$LWD_LOG_DIR"
  printf '[lwd] %s -> %s/%s.log\n' "$label" "$LWD_LOG_DIR" "$label" >&2
  printf -v command '%q ' "$@"
  printf '%s\n' "${command% }" >"$LWD_LOG_DIR/$label.log"
  exec "$@" > >(tee -a "$LWD_LOG_DIR/$label.log") 2>&1
}
