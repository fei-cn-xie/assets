#!/usr/bin/env bash
# Shared environment for the edge/cloud (LWD) PD deployment of
# DeepSeek-V4.1-Flash-1017-w4a8 on feat/lwd-pd-v0.32.0 (vLLM / vLLM-Ascend
# v0.32.0), with both cloud stages on one A3 host:
#
#   edge    76.76.26.17   NPU 7      TP=1 DP=1   -> client-facing API 9060
#   cloud 0 76.76.26.234  NPU 0-7    DP=1 TP=8   prefill, MooncakeConnectorV2 kv_producer
#   cloud 1 76.76.26.234  NPU 8-15   DP=1 TP=8   decode,  MooncakeConnectorV2 kv_consumer
#   proxy   76.76.26.234:8650                      LWD PD proxy (CPU only)
#
# The same directory runs on both hosts. The edge tokenizes, embeds and
# reconstructs the sampled tokens; prefill and decode each run every
# transformer layer on their own cards. The edge posts each request to the
# proxy, the proxy registers it with the prefill instance and the decode
# instance (their coord_port), and the KV cache moves P -> D through the
# Mooncake connector.
#
# Engine flags follow the vllm-ascend DeepSeek-V4.1-Flash A3 single-node
# recipe of v0.32.0rc (docs/source/tutorials/models/DeepSeek-V4.1-Flash.md,
# section 5.1), with one engine per cloud at TP=8 instead of the recipe's
# DP4 x TP4, and the PD role adjustments listed in README.md. Every role
# runs Model Runner V2: the branch wires V2 runners for the edge and for the
# cloud, and the LWD handshake refuses a mixed edge/cloud pair.
#
# Sourced, never executed. Every constant below may be overridden by exporting
# it beforehand (CODEBASE_DIR, LWD_PYTHON, LWD_TOPOLOGY, LWD_PROXY_CONFIG,
# LWD_LOG_DIR, LWD_UCX_LIB_DIR, LWD_TENANT_KEY_FILE, every LWD_* constant).
# None of them is exported here: the engine processes must see exactly the
# environment of the recipe, and nothing in vLLM reads an LWD_* variable. The
# runtime environment of the engines (UCX_*, HCCL_*, OMP_*, VLLM_*) is assigned
# unconditionally: an ambient value of the same name does not survive, with
# these exceptions, which have a default below and may be exported
# beforehand: UCX_TLS (UCP backend), VLLM_LOGGING_LEVEL, VLLM_LWD_LOG_LEVEL
# and, on the clouds, HCCL_INTRA_ROCE_ENABLE.
CODEBASE_DIR="${CODEBASE_DIR:-/vllm-workspace}"
LWD_PYTHON="${LWD_PYTHON:-python3}"
# v30_rc invokes the module entry point rather than the `vllm` script, so the
# interpreter is explicit and independent of PATH.

LWD_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# One topology file for all roles; it must be identical on both hosts
# (LwdTopology hashes it, every process logs "[LWD][config] ... digest=").
LWD_TOPOLOGY="${LWD_TOPOLOGY:-$LWD_SCRIPT_DIR/pd_host_topology.yaml}"
LWD_PROXY_CONFIG="${LWD_PROXY_CONFIG:-$LWD_SCRIPT_DIR/pd_proxy.json}"
# One log per service, each starting with the command that was run:
# logs/{edge,proxy,prefill,decode}.log
LWD_LOG_DIR="${LWD_LOG_DIR:-$LWD_SCRIPT_DIR/logs}"

# --- hosts, NICs and checkpoints ---------------------------------------------
# The two hosts do not share a filesystem, so the checkpoint path is per role.
# The edge reads only the tensors it owns (embedding, lm_head, visual); both
# clouds read every layer. The two cloud stages share host 234, so they share
# its NIC and its checkpoint path.
#
# Each role's UCX device list is its RoCE device with the RoCE netdev, then
# the service NIC. UCX takes RoCE when both sides reach each other over it;
# the service NIC is the TCP pair that stays reachable when a side has no RoCE
# device in its container or sits on another RoCE subnet.
LWD_EDGE_HOST="${LWD_EDGE_HOST:-76.76.26.17}"
LWD_EDGE_NIC="${LWD_EDGE_NIC:-enp189s0f0}"
LWD_EDGE_UCX_DEVICES="${LWD_EDGE_UCX_DEVICES:-rocep67s0f0:1,enp67s0f0np0,enp189s0f0}"
LWD_EDGE_MODEL="${LWD_EDGE_MODEL:-/home/extra/DeepSeek-V4.1-Flash-1017-w4a8}"
LWD_PREFILL_HOST="${LWD_PREFILL_HOST:-76.76.26.234}"
LWD_PREFILL_NIC="${LWD_PREFILL_NIC:-enp196s0f0}"
LWD_PREFILL_UCX_DEVICES="${LWD_PREFILL_UCX_DEVICES:-rocep162s0f0:1,enp162s0f0,enp196s0f0}"
LWD_PREFILL_MODEL="${LWD_PREFILL_MODEL:-/weight/DeepSeek-V4.1-Flash-1017-w4a8}"
LWD_DECODE_HOST="${LWD_DECODE_HOST:-76.76.26.234}"
LWD_DECODE_NIC="${LWD_DECODE_NIC:-enp196s0f0}"
LWD_DECODE_UCX_DEVICES="${LWD_DECODE_UCX_DEVICES:-rocep162s0f0:1,enp162s0f0,enp196s0f0}"
LWD_DECODE_MODEL="${LWD_DECODE_MODEL:-/weight/DeepSeek-V4.1-Flash-1017-w4a8}"
# The proxy runs on the cloud host, as in ../dsv41_p1tp8_d1tp8_17_231_233 it
# runs on the prefill host.
LWD_PROXY_HOST="${LWD_PROXY_HOST:-76.76.26.234}"
# Read by the edge while its engine assembles; must equal
# edges[0].coordination.tenant_key_file in the topology.
LWD_TENANT_KEY_FILE="${LWD_TENANT_KEY_FILE:-/vllm-workspace/lwd_tenant.key}"

# --- parallelism and devices -------------------------------------------------
LWD_EDGE_DEVICES="${LWD_EDGE_DEVICES:-7}"
LWD_PREFILL_DP_SIZE="${LWD_PREFILL_DP_SIZE:-1}"
LWD_PREFILL_TP_SIZE="${LWD_PREFILL_TP_SIZE:-8}"
LWD_DECODE_DP_SIZE="${LWD_DECODE_DP_SIZE:-1}"
LWD_DECODE_TP_SIZE="${LWD_DECODE_TP_SIZE:-8}"
# First card of each cloud stage. One engine per stage, so prefill owns cards
# 0-7 and decode owns cards 8-15; the two stages never share a card.
LWD_PREFILL_DEVICE_OFFSET="${LWD_PREFILL_DEVICE_OFFSET:-0}"
LWD_DECODE_DEVICE_OFFSET="${LWD_DECODE_DEVICE_OFFSET:-8}"

# --- knobs of the three engines ----------------------------------------------
# Model Runner V2 on every role (the recipe's VLLM_USE_V2_MODEL_RUNNER=1).
# The LWD handshake rejects a mixed edge/cloud pair, so this is one switch
# for the whole deployment and not a per-role one. 0 selects the V1 runners.
LWD_USE_V2_MODEL_RUNNER="${LWD_USE_V2_MODEL_RUNNER:-1}"
LWD_SERVED_MODEL_NAME="${LWD_SERVED_MODEL_NAME:-dsv41}"
# 150000, 8192, 32 and 0.9 are the recipe's A3 single-node values
# (section 5.1); all three roles start from them. The recipe's own 1P1D
# deployment gives Decode 512 / 72 / 0.95 instead, see README.md.
LWD_MAX_MODEL_LEN="${LWD_MAX_MODEL_LEN:-150000}"
LWD_BLOCK_SIZE="${LWD_BLOCK_SIZE:-128}"
LWD_EDGE_GPU_MEM_UTIL="${LWD_EDGE_GPU_MEM_UTIL:-0.9}"
LWD_EDGE_MAX_NUM_SEQS="${LWD_EDGE_MAX_NUM_SEQS:-32}"
LWD_EDGE_MAX_NUM_BATCHED_TOKENS="${LWD_EDGE_MAX_NUM_BATCHED_TOKENS:-8192}"
LWD_PREFILL_GPU_MEM_UTIL="${LWD_PREFILL_GPU_MEM_UTIL:-0.9}"
LWD_PREFILL_MAX_NUM_SEQS="${LWD_PREFILL_MAX_NUM_SEQS:-32}"
LWD_PREFILL_MAX_NUM_BATCHED_TOKENS="${LWD_PREFILL_MAX_NUM_BATCHED_TOKENS:-8192}"
LWD_DECODE_GPU_MEM_UTIL="${LWD_DECODE_GPU_MEM_UTIL:-0.9}"
LWD_DECODE_MAX_NUM_SEQS="${LWD_DECODE_MAX_NUM_SEQS:-32}"
LWD_DECODE_MAX_NUM_BATCHED_TOKENS="${LWD_DECODE_MAX_NUM_BATCHED_TOKENS:-8192}"

# --- cloud-only knobs --------------------------------------------------------
# DSpark speculative decoding, cloud side only. DeepSeek V4.1 has no classic
# MTP head; dspark is its only draft. The edge carries no draft.
LWD_NUM_SPECULATIVE_TOKENS="${LWD_NUM_SPECULATIVE_TOKENS:-5}"

# --- ports -------------------------------------------------------------------
# The recipe's own ports: API 7100 on prefill, KV handshake base 30000
# (producer) and 30100 (consumer, connects only). Decode's API port is 7101,
# not the recipe's 7100: both stages run on 234, so the two API servers cannot
# bind the same port. No DP rpc port: one process per stage, no external DP.
# The LWD control, data and coordination ports must equal
# pd_host_topology.yaml. The master ports are each engine's --master-port;
# a single-node, single-DP engine does not bind them, the three roles still
# get their own.
LWD_EDGE_PORT="${LWD_EDGE_PORT:-9060}"
LWD_PROXY_PORT="${LWD_PROXY_PORT:-8650}"

LWD_PREFILL_PORT_BASE="${LWD_PREFILL_PORT_BASE:-7100}"
# The producer binds one handshake port per TP rank: 30000-30007.
LWD_PREFILL_KV_PORT_BASE="${LWD_PREFILL_KV_PORT_BASE:-30000}"
LWD_PREFILL_CTRL_PORT_BASE="${LWD_PREFILL_CTRL_PORT_BASE:-6260}"
LWD_PREFILL_DATA_PORT_BASE="${LWD_PREFILL_DATA_PORT_BASE:-7260}"
LWD_PREFILL_COORD_PORT_BASE="${LWD_PREFILL_COORD_PORT_BASE:-8460}"
LWD_PREFILL_MASTER_PORT="${LWD_PREFILL_MASTER_PORT:-29525}"

LWD_DECODE_PORT_BASE="${LWD_DECODE_PORT_BASE:-7101}"
LWD_DECODE_KV_PORT_BASE="${LWD_DECODE_KV_PORT_BASE:-30100}"
LWD_DECODE_CTRL_PORT_BASE="${LWD_DECODE_CTRL_PORT_BASE:-6270}"
LWD_DECODE_DATA_PORT_BASE="${LWD_DECODE_DATA_PORT_BASE:-7270}"
LWD_DECODE_COORD_PORT_BASE="${LWD_DECODE_COORD_PORT_BASE:-8470}"
LWD_DECODE_MASTER_PORT="${LWD_DECODE_MASTER_PORT:-29526}"

LWD_EDGE_MASTER_PORT="${LWD_EDGE_MASTER_PORT:-29527}"

# --- host data plane ---------------------------------------------------------
# The transport kernel of the topology's data_plane_host.backend. Both peers
# of a link must run the same one, so this must equal the backend written in
# pd_host_topology.yaml:
#   ucp  tagged transfers through libucp (UHC1 wire); RoCE with a TCP
#        fallback on the service NIC
#   uct  direct libuct (UHC3 wire); RoCE only
# The default is ucp: 17 and 234 do not always reach each other over RoCE,
# and only ucp falls back to the service network (see README.md).
LWD_HOST_BACKEND="${LWD_HOST_BACKEND:-ucp}"
# libucp (ucp) or libuct and libucs (uct) are loaded by name through
# LD_LIBRARY_PATH, so this directory has to hold them on every host.
LWD_UCX_LIB_DIR="${LWD_UCX_LIB_DIR:-$CODEBASE_DIR/ucx/lib}"
# Only read with the ucp backend: the transports it may use, in the order of
# preference. Override to pin one, for example UCX_TLS=tcp,self when the
# container has no RoCE device at all.
UCX_TLS="${UCX_TLS:-rc_verbs,tcp,self}"

LWD_DRY_RUN=0
if [[ $# == 1 && $1 == --dry-run ]]; then
  LWD_DRY_RUN=1
elif [[ $# != 0 ]]; then
  printf 'Usage: bash %s [--dry-run]\n' "$0" >&2
  exit 2
fi

# Log levels of every service. INFO on both loggers: a first start on a new
# branch needs the LWD lines ("[LWD][config] digest=", "[LWD][ucx-block]",
# "[cloud-params]"). Set VLLM_LWD_LOG_LEVEL=ERROR to silence the LWD logger,
# which is silent by default. The proxy logger is a child of the "vllm"
# logger and follows the first one.
lwd_log_env() {
  export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
  export VLLM_LWD_LOG_LEVEL="${VLLM_LWD_LOG_LEVEL:-INFO}"
  # PD needs the real DOWN frames and the edge reconstruction of the sampled
  # tokens: both diagnostic bypasses must stay off on every role, an engine
  # refuses to start otherwise.
  export VLLM_ASCEND_LWD_DISABLE_DOWN=0
  export VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE=0
}

# Runtime environment common to the three engine processes. The per-role
# scripts add their own device list afterwards.
lwd_runtime_env() {
  export VLLM_USE_V2_MODEL_RUNNER="$LWD_USE_V2_MODEL_RUNNER"
  export VLLM_WORKER_MULTIPROC_METHOD=spawn
  # 552B weights: the recipe allows ten hours for loading and graph capture.
  export VLLM_ENGINE_READY_TIMEOUT_S=36000
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
  export HCCL_EXEC_TIMEOUT=204
  export HCCL_CONNECT_TIMEOUT=120
  # The recipe's A3 values: 1024 MiB of HCCL buffer and the AIV expansion.
  export HCCL_BUFFSIZE=1024
  export HCCL_OP_EXPANSION_MODE=AIV
  export OMP_PROC_BIND=false
  export OMP_NUM_THREADS=10
  export TASK_QUEUE_ENABLE=1
  export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
}

# Per-host addressing and UCX tuning: role is "edge" (17), "prefill" (234) or
# "decode" (234). The NIC serves Gloo, TP and HCCL; the UCX device list is the
# RoCE device plus its netdev, then the service NIC. VLLM_HOST_IP pins the
# address vLLM derives its peer addresses from, so it must be the host's own
# service IP.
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
  # The service NIC is the last list entry: Gloo, TP and HCCL already use it
  # through the socket variables above, and UCP falls back to it when a side
  # has no RoCE device in its container or sits on another RoCE subnet. UCT
  # takes the RDMA entries in front of it.
  unset UCX_IB_MTU
  export UCX_IB_PATH_MTU=1024
  case $LWD_HOST_BACKEND in
    ucp)
      export UCX_TLS
      export UCX_NET_DEVICES="$ucx_devices"
      unset UCX_IB_NUM_PATHS UCX_MAX_RNDV_LANES
      export UCX_RNDV_THRESH=512
      export UCX_PROTO_ENABLE=n
      export UCX_RNDV_SCHEME=put_zcopy
      ;;
    uct)
      export UCX_TLS=rc_verbs
      export UCX_NET_DEVICES="${ucx_devices%,*}"
      unset UCX_RNDV_THRESH UCX_PROTO_ENABLE UCX_RNDV_SCHEME
      # UCT uses one queue pair per connection unless these are set on both
      # peers; exporting them keeps an ambient value.
      export UCX_IB_NUM_PATHS UCX_MAX_RNDV_LANES
      ;;
    *)
      printf '[lwd][error] lwd_host_env: LWD_HOST_BACKEND must be ucp or uct, got %s\n' "$LWD_HOST_BACKEND" >&2
      return 2
      ;;
  esac
  export LD_LIBRARY_PATH="$LWD_UCX_LIB_DIR:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

# Fail fast when the transport library is absent: the host data plane loads
# it by name, and without it the engine only dies at the LWD handshake timeout.
lwd_require_ucx_runtime() {
  if [[ $LWD_DRY_RUN == 1 ]]; then
    return 0
  fi
  local libs lib
  case $LWD_HOST_BACKEND in
    ucp) libs=(libucp.so) ;;
    uct) libs=(libuct.so libucs.so) ;;
    *)
      printf '[lwd][preflight] ERROR: LWD_HOST_BACKEND must be ucp or uct, got %s\n' "$LWD_HOST_BACKEND" >&2
      exit 5
      ;;
  esac
  for lib in "${libs[@]}"; do
    if ! ls "$LWD_UCX_LIB_DIR"/"$lib"* >/dev/null 2>&1; then
      printf '[lwd][preflight] ERROR: %s not found under %s\n' "$lib" "$LWD_UCX_LIB_DIR" >&2
      printf '[lwd][preflight]        LWD_UCX_LIB_DIR points at the UCX tree on this host.\n' >&2
      printf '[lwd][preflight]        without it the host data plane fails only at the handshake timeout.\n' >&2
      exit 5
    fi
  done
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

# Comma-separated ASCEND_RT_VISIBLE_DEVICES of one cloud stage: cards
# offset .. offset + tp - 1.
lwd_stage_devices() {
  local offset=$1 tp=$2 card list=""
  local last=$((offset + tp - 1))
  for ((card = offset; card <= last; card++)); do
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
    "ASCEND_RT_VISIBLE_DEVICES", "UCX_TLS", "UCX_NET_DEVICES",
    "UCX_IB_PATH_MTU", "UCX_RNDV_THRESH", "UCX_PROTO_ENABLE",
    "UCX_RNDV_SCHEME", "UCX_IB_NUM_PATHS", "UCX_MAX_RNDV_LANES",
    "LD_LIBRARY_PATH", "VLLM_USE_V2_MODEL_RUNNER",
    "VLLM_WORKER_MULTIPROC_METHOD", "VLLM_ENGINE_READY_TIMEOUT_S",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "VLLM_LOGGING_LEVEL",
    "VLLM_LWD_LOG_LEVEL", "VLLM_ASCEND_LWD_DISABLE_DOWN",
    "VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE", "HCCL_EXEC_TIMEOUT",
    "HCCL_CONNECT_TIMEOUT", "HCCL_BUFFSIZE", "HCCL_OP_EXPANSION_MODE",
    "HCCL_INTRA_ROCE_ENABLE", "OMP_PROC_BIND", "OMP_NUM_THREADS",
    "TASK_QUEUE_ENABLE", "PYTORCH_NPU_ALLOC_CONF",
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
