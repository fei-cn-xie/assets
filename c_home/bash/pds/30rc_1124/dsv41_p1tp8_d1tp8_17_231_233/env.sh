#!/usr/bin/env bash
# Shared environment for the edge/cloud (LWD) PD deployment of
# DeepSeek-V4.1-Flash-1017-w4a8 on feat/pd-sep-lwd-v0.30.0:
#
#   edge    76.76.26.17   NPU 0     TP=1 DP=1   -> client-facing API 9060
#   cloud 0 76.76.26.231  NPU 8-15  DP=1 TP=8   prefill, MooncakeHybridConnector kv_producer
#   cloud 1 76.76.26.233  NPU 8-15  DP=1 TP=8   decode,  MooncakeHybridConnector kv_consumer
#   proxy   76.76.26.231:8650                     LWD PD proxy (CPU only)
#
# The same directory runs on all three hosts. The edge tokenizes, embeds and
# samples; prefill and decode each run every transformer layer on their own
# cards. The edge posts each request to the proxy, the proxy registers it with
# the prefill DP and the decode DP (their coord_port), and the KV cache moves
# P -> D through the Mooncake connector.
#
# Engine flags follow the vllm-ascend DeepSeek-V4.1-Flash A3 1P1D recipe
# (docs/source/tutorials/models/DeepSeek-V4.1-Flash.md, section 5.2.2), adapted
# to one engine per cloud with TP=8. Hosts, NICs, NPU cards, ports, the LWD
# topology and the UCX data plane follow ../dsv4_p1tp8_d8tp1_17_231_233, the
# package this one was derived from (V4 0731: prefill 8 TP, decode 8 DP x 1 TP).
#
# Sourced, never executed. Every constant below may be overridden by exporting
# it beforehand (CODEBASE_DIR, LWD_PYTHON, LWD_TOPOLOGY, LWD_PROXY_CONFIG,
# LWD_LOG_DIR, LWD_UCX_LIB_DIR, LWD_DEVICE_OFFSET, LWD_TENANT_KEY_FILE, every
# LWD_* constant). None of them is exported here: the engine processes must see
# exactly the environment of the source kit, and nothing in vLLM reads an LWD_*
# variable. The runtime environment of the engines (UCX_*, HCCL_*, OMP_*,
# VLLM_*) is assigned unconditionally, exactly as in the source kit: an ambient
# value of the same name does not survive.
CODEBASE_DIR="${CODEBASE_DIR:-/vllm-workspace}"
LWD_PYTHON="${LWD_PYTHON:-python3}"
# v30_rc invokes the module entry point rather than the `vllm` script, so the
# interpreter is explicit and independent of PATH.

LWD_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# One topology file for all roles; it must be identical on all three hosts
# (LwdTopology hashes it, every process logs "[LWD][config] ... digest=").
LWD_TOPOLOGY="${LWD_TOPOLOGY:-$LWD_SCRIPT_DIR/pd_host_topology.yaml}"
LWD_PROXY_CONFIG="${LWD_PROXY_CONFIG:-$LWD_SCRIPT_DIR/pd_proxy.json}"
# One log per service, each starting with the command that was run:
# logs/{edge,proxy,prefill-rank0,decode-rank0}.log
LWD_LOG_DIR="${LWD_LOG_DIR:-$LWD_SCRIPT_DIR/logs}"

# --- hosts, NICs and checkpoints ---------------------------------------------
# The three hosts do not share a filesystem, so the checkpoint path is per
# role. The edge reads only the tensors it owns (embedding, lm_head, visual);
# both clouds read every layer.
LWD_EDGE_HOST="${LWD_EDGE_HOST:-76.76.26.17}"
LWD_EDGE_NIC="${LWD_EDGE_NIC:-enp189s0f0}"
LWD_EDGE_UCX_DEVICES="${LWD_EDGE_UCX_DEVICES:-rocep67s0f0:1,enp67s0f0np0}"
LWD_EDGE_MODEL="${LWD_EDGE_MODEL:-/home/extra/DeepSeek-V4.1-Flash-1017-w4a8}"
LWD_PREFILL_HOST="${LWD_PREFILL_HOST:-76.76.26.231}"
LWD_PREFILL_NIC="${LWD_PREFILL_NIC:-enp196s0f0}"
LWD_PREFILL_UCX_DEVICES="${LWD_PREFILL_UCX_DEVICES:-rocep162s0f0:1,enp162s0f0}"
LWD_PREFILL_MODEL="${LWD_PREFILL_MODEL:-/weight/DeepSeek-V4.1-Flash-1017-w4a8}"
LWD_DECODE_HOST="${LWD_DECODE_HOST:-76.76.26.233}"
LWD_DECODE_NIC="${LWD_DECODE_NIC:-enp196s0f0}"
LWD_DECODE_UCX_DEVICES="${LWD_DECODE_UCX_DEVICES:-rocep162s0f0:1,enp162s0f0}"
LWD_DECODE_MODEL="${LWD_DECODE_MODEL:-/weight/DeepSeek-V4.1-Flash-1017-w4a8}"
# The proxy runs on the prefill host.
LWD_PROXY_HOST="${LWD_PROXY_HOST:-76.76.26.231}"
# Read by the edge while its engine assembles; must equal
# edges[0].coordination.tenant_key_file in the topology.
LWD_TENANT_KEY_FILE="${LWD_TENANT_KEY_FILE:-/vllm-workspace/lwd_tenant.key}"

# --- parallelism and devices -------------------------------------------------
LWD_EDGE_DEVICES="${LWD_EDGE_DEVICES:-0}"
LWD_PREFILL_DP_SIZE="${LWD_PREFILL_DP_SIZE:-1}"
LWD_PREFILL_TP_SIZE="${LWD_PREFILL_TP_SIZE:-8}"
LWD_DECODE_DP_SIZE="${LWD_DECODE_DP_SIZE:-1}"
LWD_DECODE_TP_SIZE="${LWD_DECODE_TP_SIZE:-8}"
# Card index offset of the cloud roles: both clouds own cards offset ..
# offset + TP - 1, i.e. 8-15, one engine each.
LWD_DEVICE_OFFSET="${LWD_DEVICE_OFFSET:-8}"

# --- knobs of the three engines ----------------------------------------------
LWD_SERVED_MODEL_NAME="${LWD_SERVED_MODEL_NAME:-dsv41}"
LWD_MAX_MODEL_LEN="${LWD_MAX_MODEL_LEN:-1048576}"
LWD_BLOCK_SIZE="${LWD_BLOCK_SIZE:-128}"
LWD_EDGE_GPU_MEM_UTIL="${LWD_EDGE_GPU_MEM_UTIL:-0.94}"
LWD_PREFILL_GPU_MEM_UTIL="${LWD_PREFILL_GPU_MEM_UTIL:-0.9}"
LWD_DECODE_GPU_MEM_UTIL="${LWD_DECODE_GPU_MEM_UTIL:-0.95}"
# The edge keeps the values of the V4 0731 package; the clouds take the
# DeepSeek-V4.1-Flash A3 1P1D recipe (prefill favors prompt throughput, decode
# favors concurrency).
LWD_EDGE_MAX_NUM_SEQS="${LWD_EDGE_MAX_NUM_SEQS:-448}"
LWD_EDGE_MAX_NUM_BATCHED_TOKENS="${LWD_EDGE_MAX_NUM_BATCHED_TOKENS:-8192}"
LWD_PREFILL_MAX_NUM_SEQS="${LWD_PREFILL_MAX_NUM_SEQS:-16}"
LWD_PREFILL_MAX_NUM_BATCHED_TOKENS="${LWD_PREFILL_MAX_NUM_BATCHED_TOKENS:-8192}"
LWD_DECODE_MAX_NUM_SEQS="${LWD_DECODE_MAX_NUM_SEQS:-72}"
LWD_DECODE_MAX_NUM_BATCHED_TOKENS="${LWD_DECODE_MAX_NUM_BATCHED_TOKENS:-512}"

# --- cloud-only knobs --------------------------------------------------------
# DSpark speculative decoding, cloud side only. DeepSeek V4.1 has no classic
# MTP head; dspark is its only draft.
LWD_NUM_SPECULATIVE_TOKENS="${LWD_NUM_SPECULATIVE_TOKENS:-5}"

# --- ports -------------------------------------------------------------------
# A per-rank port is its base plus the DP rank (both clouds run one rank). The
# LWD control, data and coordination ports must equal pd_host_topology.yaml
# (check_configs.py asserts it).
LWD_EDGE_PORT="${LWD_EDGE_PORT:-9060}"
LWD_EDGE_MASTER_PORT="${LWD_EDGE_MASTER_PORT:-29537}"
LWD_PROXY_PORT="${LWD_PROXY_PORT:-8650}"

LWD_PREFILL_PORT_BASE="${LWD_PREFILL_PORT_BASE:-8360}"
LWD_PREFILL_MASTER_PORT_BASE="${LWD_PREFILL_MASTER_PORT_BASE:-29701}"
LWD_PREFILL_DP_RPC_PORT="${LWD_PREFILL_DP_RPC_PORT:-13445}"
# The producer binds one Mooncake handshake port per TP rank: 31000-31007.
LWD_PREFILL_KV_PORT_BASE="${LWD_PREFILL_KV_PORT_BASE:-31000}"
LWD_PREFILL_CTRL_PORT_BASE="${LWD_PREFILL_CTRL_PORT_BASE:-6260}"
LWD_PREFILL_DATA_PORT_BASE="${LWD_PREFILL_DATA_PORT_BASE:-7260}"
LWD_PREFILL_COORD_PORT_BASE="${LWD_PREFILL_COORD_PORT_BASE:-8460}"

LWD_DECODE_PORT_BASE="${LWD_DECODE_PORT_BASE:-8370}"
LWD_DECODE_MASTER_PORT_BASE="${LWD_DECODE_MASTER_PORT_BASE:-29711}"
LWD_DECODE_DP_RPC_PORT="${LWD_DECODE_DP_RPC_PORT:-13446}"
LWD_DECODE_KV_PORT_BASE="${LWD_DECODE_KV_PORT_BASE:-31100}"
LWD_DECODE_CTRL_PORT_BASE="${LWD_DECODE_CTRL_PORT_BASE:-6270}"
LWD_DECODE_DATA_PORT_BASE="${LWD_DECODE_DATA_PORT_BASE:-7270}"
LWD_DECODE_COORD_PORT_BASE="${LWD_DECODE_COORD_PORT_BASE:-8470}"

# --- UCX ---------------------------------------------------------------------
# lwd_host_env exports it for the engines, exactly as the source kit does.
UCX_TLS=rc_verbs,tcp,self
# libucp is loaded by name through LD_LIBRARY_PATH, so this directory has to
# hold libucp.so* on every host.
LWD_UCX_LIB_DIR="${LWD_UCX_LIB_DIR:-$CODEBASE_DIR/ucx/lib}"

LWD_DRY_RUN=0
if [[ $# == 1 && $1 == --dry-run ]]; then
  LWD_DRY_RUN=1
elif [[ $# != 0 ]]; then
  printf 'Usage: bash %s [--dry-run]\n' "$0" >&2
  exit 2
fi

# Log levels of every service. ERROR for the general vLLM logger and for the
# independent LWD logger (VLLM_LWD_LOG_LEVEL, silent by default); the proxy
# logger is a child of the "vllm" logger and follows the first one. Assigned
# unconditionally: this deployment runs at ERROR.
lwd_log_env() {
  export VLLM_LOGGING_LEVEL=ERROR
  export VLLM_LWD_LOG_LEVEL=ERROR
}

# Runtime environment common to the three engine processes. The per-role
# scripts add their own HCCL settings afterwards.
lwd_runtime_env() {
  # DeepSeek V4.1 has no model runner V2 on A2/A3.
  export VLLM_USE_V2_MODEL_RUNNER=0
  export VLLM_WORKER_MULTIPROC_METHOD=spawn
  # 552B weights: the recipe allows ten hours for loading and graph capture.
  export VLLM_ENGINE_READY_TIMEOUT_S=36000
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
  export HCCL_EXEC_TIMEOUT=204
  export HCCL_CONNECT_TIMEOUT=120
  export HCCL_BUFFSIZE=1024
  export OMP_PROC_BIND=false
  export OMP_NUM_THREADS=10
  export TASK_QUEUE_ENABLE=1
  export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
}

# Per-host addressing and UCX tuning: role is "edge" (17), "prefill" (231) or
# "decode" (233). The NIC serves Gloo, TP and HCCL; the UCX device list is the
# RoCE device plus its netdev.
lwd_host_env() {
  local role=$1 host nic ucx_devices
  case $role in
    edge)
      host=$LWD_EDGE_HOST nic=$LWD_EDGE_NIC ucx_devices=$LWD_EDGE_UCX_DEVICES
      ;;
    prefill)
      host=$LWD_PREFILL_HOST nic=$LWD_PREFILL_NIC ucx_devices=$LWD_PREFILL_UCX_DEVICES
      ;;
    decode)
      host=$LWD_DECODE_HOST nic=$LWD_DECODE_NIC ucx_devices=$LWD_DECODE_UCX_DEVICES
      ;;
    *)
      printf '[lwd][error] lwd_host_env: role must be edge, prefill or decode, got %s\n' "$role" >&2
      return 2
      ;;
  esac
  export VLLM_HOST_IP="$host"
  export HCCL_IF_IP="$host"
  export MASTER_ADDR="$host"
  export GLOO_SOCKET_IFNAME="$nic"
  export TP_SOCKET_IFNAME="$nic"
  export HCCL_SOCKET_IFNAME="$nic"
  export UCX_TLS
  export UCX_NET_DEVICES="$ucx_devices"
  unset UCX_IB_NUM_PATHS UCX_MAX_RNDV_LANES
  export UCX_IB_MTU=1024
  export UCX_RNDV_THRESH=512
  export UCX_PROTO_ENABLE=n
  export UCX_RNDV_SCHEME=put_zcopy
  export LD_LIBRARY_PATH="$LWD_UCX_LIB_DIR:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

# Fail fast when libucp is absent: the host data plane loads it by name, and
# without it the engine only dies at the LWD handshake timeout.
lwd_require_ucx_runtime() {
  if [[ $LWD_DRY_RUN == 1 ]]; then
    return 0
  fi
  if ! ls "$LWD_UCX_LIB_DIR"/libucp.so* >/dev/null 2>&1; then
    printf '[lwd][preflight] ERROR: libucp not found under %s\n' "$LWD_UCX_LIB_DIR" >&2
    printf '[lwd][preflight]        LWD_UCX_LIB_DIR points at the UCX tree on this host.\n' >&2
    printf '[lwd][preflight]        without it the host data plane fails only at the handshake timeout.\n' >&2
    exit 5
  fi
}

# Refuse to start when a port this role needs is taken, naming the owner.
lwd_preflight() {
  local port
  for port in "$@"; do
    if command -v ss >/dev/null 2>&1 && [[ -n $(ss -ltnH "sport = :${port}" 2>/dev/null) ]]; then
      printf '[lwd][preflight] ERROR: port %s is already in use:\n' "$port" >&2
      ss -ltnp "sport = :${port}" >&2 || true
      if [[ $LWD_DRY_RUN != 1 ]]; then
        exit 1
      fi
    fi
  done
}

# Comma-separated ASCEND_RT_VISIBLE_DEVICES of one cloud DP rank: cards
# offset + rank*tp .. offset + (rank+1)*tp - 1.
lwd_rank_devices() {
  local rank=$1 tp=$2 card list=""
  local first=$((LWD_DEVICE_OFFSET + rank * tp))
  local last=$((first + tp - 1))
  for ((card = first; card <= last; card++)); do
    list+="${list:+,}$card"
  done
  printf '%s' "$list"
}

# Run one service, or print its resolved argv and environment in --dry-run mode.
# label is the log file name: logs/<label>.log starts with the command line.
lwd_run() {
  local label=$1 logdir="$LWD_LOG_DIR" command
  shift
  unset ftp_proxy https_proxy http_proxy all_proxy FTP_PROXY HTTPS_PROXY HTTP_PROXY ALL_PROXY
  export PYTHONPATH="$CODEBASE_DIR/vllm-ascend:$CODEBASE_DIR/vllm${PYTHONPATH:+:$PYTHONPATH}"
  if [[ $LWD_DRY_RUN == 1 ]]; then
    "$LWD_PYTHON" - "$label" "$@" <<'PY'
import json
import os
import sys

label, argv = sys.argv[1], sys.argv[2:]
names = (
    "PYTHONPATH", "VLLM_HOST_IP", "MASTER_ADDR", "HCCL_IF_IP",
    "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME",
    "ASCEND_RT_VISIBLE_DEVICES", "UCX_TLS", "UCX_NET_DEVICES", "UCX_IB_MTU",
    "UCX_RNDV_THRESH", "UCX_PROTO_ENABLE", "UCX_RNDV_SCHEME",
    "UCX_IB_NUM_PATHS", "UCX_MAX_RNDV_LANES", "LD_LIBRARY_PATH",
    "VLLM_USE_V2_MODEL_RUNNER",
    "VLLM_WORKER_MULTIPROC_METHOD", "VLLM_ENGINE_READY_TIMEOUT_S",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "VLLM_LOGGING_LEVEL",
    "VLLM_LWD_LOG_LEVEL", "VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE",
    "HCCL_EXEC_TIMEOUT", "HCCL_CONNECT_TIMEOUT", "HCCL_BUFFSIZE",
    "HCCL_OP_EXPANSION_MODE", "HCCL_INTRA_ROCE_ENABLE", "OMP_PROC_BIND",
    "OMP_NUM_THREADS", "TASK_QUEUE_ENABLE", "PYTORCH_NPU_ALLOC_CONF",
)
print(json.dumps({
    "label": label,
    "command": argv,
    "environment": {name: os.environ.get(name) for name in names},
}, ensure_ascii=False, indent=2))
PY
    return 0
  fi
  mkdir -p "$logdir"
  echo "[$label] $logdir/$label.log" >&2
  printf -v command '%q ' "$@"
  {
    printf '%s\n' "${command% }"
    "$@"
  } 2>&1 | tee "$logdir/$label.log"
}
