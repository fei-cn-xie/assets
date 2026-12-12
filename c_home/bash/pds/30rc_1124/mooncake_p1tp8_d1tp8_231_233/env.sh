#!/usr/bin/env bash
# Shared environment for the centralized (no edge, no LWD) Mooncake PD
# deployment of DeepSeek-V4.1-Flash-1017-w4a8 on feat/pd-sep-lwd-v0.30.0:
#
#   prefill  76.76.26.231  NPU 8-15  DP=1 TP=8   MooncakeHybridConnector kv_producer
#   decode   76.76.26.233  NPU 8-15  DP=1 TP=8   MooncakeHybridConnector kv_consumer
#   proxy    76.76.26.231:9060                   vllm-ascend load-balance proxy (CPU only)
#
# This package is the centralized counterpart of ../dsv41_p1tp8_d1tp8_17_231_233
# (edge/cloud LWD PD) for a performance comparison. Hosts, NICs, NPU cards,
# ports, engine flags and the runtime environment are the same there, minus
# what only LWD needs: the edge, the LWD topology and proxy, lwd_config, the
# UCX host data plane and the LWD log level. check_configs.py proves that the
# two really differ only by those, token by token.
#
# The client talks to the proxy, which posts every request to the prefill
# engine and then to the decode engine; the KV cache moves P -> D through the
# Mooncake connector.
#
# Sourced, never executed. Every constant below may be overridden by exporting
# it beforehand. None of them is exported here: the engine processes must see
# exactly the environment of the edge/cloud package, and nothing in vLLM reads
# a PD_* variable. The runtime environment of the engines (HCCL_*, OMP_*,
# VLLM_*) is assigned unconditionally: an ambient value of the same name does
# not survive.
CODEBASE_DIR="${CODEBASE_DIR:-/vllm-workspace}"
PD_PYTHON="${PD_PYTHON:-python3}"
# v30_rc invokes the module entry point rather than the `vllm` script, so the
# interpreter is explicit and independent of PATH.

PD_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# One log per service, each starting with the command that was run:
# logs/{proxy,prefill-rank0,decode-rank0}.log
PD_LOG_DIR="${PD_LOG_DIR:-$PD_SCRIPT_DIR/logs}"
# The load-balance proxy of vllm-ascend, called by path and never vendored.
PD_PROXY_SCRIPT="${PD_PROXY_SCRIPT:-$CODEBASE_DIR/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py}"
# Mooncake's python bindings live in the ascend-toolkit site-packages; without
# this directory on the loader path the engines start but the first KV transfer
# fails.
PD_MOONCAKE_LIB="${PD_MOONCAKE_LIB:-/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake}"

# --- hosts, NICs and checkpoints ---------------------------------------------
# The two hosts do not share a filesystem, so the checkpoint path is per role.
PD_PREFILL_HOST="${PD_PREFILL_HOST:-76.76.26.231}"
PD_PREFILL_NIC="${PD_PREFILL_NIC:-enp196s0f0}"
PD_PREFILL_MODEL="${PD_PREFILL_MODEL:-/weight/DeepSeek-V4.1-Flash-1017-w4a8}"
PD_DECODE_HOST="${PD_DECODE_HOST:-76.76.26.233}"
PD_DECODE_NIC="${PD_DECODE_NIC:-enp196s0f0}"
PD_DECODE_MODEL="${PD_DECODE_MODEL:-/weight/DeepSeek-V4.1-Flash-1017-w4a8}"
# The proxy runs on the prefill host, as the LWD proxy does in the edge/cloud
# package.
PD_PROXY_HOST="${PD_PROXY_HOST:-76.76.26.231}"

# --- parallelism and devices -------------------------------------------------
PD_PREFILL_DP_SIZE="${PD_PREFILL_DP_SIZE:-1}"
PD_PREFILL_TP_SIZE="${PD_PREFILL_TP_SIZE:-8}"
PD_DECODE_DP_SIZE="${PD_DECODE_DP_SIZE:-1}"
PD_DECODE_TP_SIZE="${PD_DECODE_TP_SIZE:-8}"
# Card index offset of both stages: both engines own cards offset ..
# offset + TP - 1, i.e. 8-15.
PD_DEVICE_OFFSET="${PD_DEVICE_OFFSET:-8}"

# --- knobs of the two engines ------------------------------------------------
PD_SERVED_MODEL_NAME="${PD_SERVED_MODEL_NAME:-dsv41}"
PD_MAX_MODEL_LEN="${PD_MAX_MODEL_LEN:-1048576}"
PD_BLOCK_SIZE="${PD_BLOCK_SIZE:-128}"
# DeepSeek-V4.1-Flash A3 1P1D recipe: prefill favors prompt throughput, decode
# favors concurrency.
PD_PREFILL_GPU_MEM_UTIL="${PD_PREFILL_GPU_MEM_UTIL:-0.9}"
PD_DECODE_GPU_MEM_UTIL="${PD_DECODE_GPU_MEM_UTIL:-0.95}"
PD_PREFILL_MAX_NUM_SEQS="${PD_PREFILL_MAX_NUM_SEQS:-16}"
PD_PREFILL_MAX_NUM_BATCHED_TOKENS="${PD_PREFILL_MAX_NUM_BATCHED_TOKENS:-8192}"
PD_DECODE_MAX_NUM_SEQS="${PD_DECODE_MAX_NUM_SEQS:-72}"
PD_DECODE_MAX_NUM_BATCHED_TOKENS="${PD_DECODE_MAX_NUM_BATCHED_TOKENS:-512}"
# DSpark speculative decoding on both stages. DeepSeek V4.1 has no classic MTP
# head; dspark is its only draft.
PD_NUM_SPECULATIVE_TOKENS="${PD_NUM_SPECULATIVE_TOKENS:-5}"

# --- ports -------------------------------------------------------------------
# A per-rank port is its base plus the DP rank (both stages run one rank). The
# API servers bind 0.0.0.0 because the proxy reaches the decode engine across
# hosts. 9060 is the port the edge serves in the edge/cloud package; the client
# keeps the port but points at 231 instead of 17.
PD_PROXY_PORT="${PD_PROXY_PORT:-9060}"

PD_PREFILL_PORT_BASE="${PD_PREFILL_PORT_BASE:-8360}"
PD_PREFILL_MASTER_PORT_BASE="${PD_PREFILL_MASTER_PORT_BASE:-29701}"
PD_PREFILL_DP_RPC_PORT="${PD_PREFILL_DP_RPC_PORT:-13445}"
# The producer binds one Mooncake handshake port per TP rank: 31000-31007.
PD_PREFILL_KV_PORT_BASE="${PD_PREFILL_KV_PORT_BASE:-31000}"

PD_DECODE_PORT_BASE="${PD_DECODE_PORT_BASE:-8370}"
PD_DECODE_MASTER_PORT_BASE="${PD_DECODE_MASTER_PORT_BASE:-29711}"
PD_DECODE_DP_RPC_PORT="${PD_DECODE_DP_RPC_PORT:-13446}"
PD_DECODE_KV_PORT_BASE="${PD_DECODE_KV_PORT_BASE:-31100}"

PD_DRY_RUN=0
if [[ $# == 1 && $1 == --dry-run ]]; then
  PD_DRY_RUN=1
elif [[ $# != 0 ]]; then
  printf 'Usage: bash %s [--dry-run]\n' "$0" >&2
  exit 2
fi

# Log level of every service. ERROR, as in the edge/cloud package; the proxy
# takes its own --log-level ERROR in start_proxy.sh. Assigned unconditionally:
# this deployment runs at ERROR.
pd_log_env() {
  export VLLM_LOGGING_LEVEL=ERROR
}

# Runtime environment common to the two engine processes. The per-stage scripts
# add their own HCCL settings afterwards.
pd_runtime_env() {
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

# Per-host addressing: role is "prefill" (231) or "decode" (233). The NIC serves
# Gloo, TP and HCCL.
pd_host_env() {
  local role=$1 host nic
  case $role in
    prefill)
      host=$PD_PREFILL_HOST nic=$PD_PREFILL_NIC
      ;;
    decode)
      host=$PD_DECODE_HOST nic=$PD_DECODE_NIC
      ;;
    *)
      printf '[pd][error] pd_host_env: role must be prefill or decode, got %s\n' "$role" >&2
      return 2
      ;;
  esac
  export VLLM_HOST_IP="$host"
  export HCCL_IF_IP="$host"
  export MASTER_ADDR="$host"
  export GLOO_SOCKET_IFNAME="$nic"
  export TP_SOCKET_IFNAME="$nic"
  export HCCL_SOCKET_IFNAME="$nic"
  export LD_LIBRARY_PATH="/usr/local/lib:$PD_MOONCAKE_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

# Refuse to start when a port this role needs is taken, naming the owner.
pd_preflight() {
  local port
  for port in "$@"; do
    if command -v ss >/dev/null 2>&1 && [[ -n $(ss -ltnH "sport = :${port}" 2>/dev/null) ]]; then
      printf '[pd][preflight] ERROR: port %s is already in use:\n' "$port" >&2
      ss -ltnp "sport = :${port}" >&2 || true
      if [[ $PD_DRY_RUN != 1 ]]; then
        exit 1
      fi
    fi
  done
}

# Comma-separated ASCEND_RT_VISIBLE_DEVICES of one DP rank: cards
# offset + rank*tp .. offset + (rank+1)*tp - 1.
pd_rank_devices() {
  local rank=$1 tp=$2 card list=""
  local first=$((PD_DEVICE_OFFSET + rank * tp))
  local last=$((first + tp - 1))
  for ((card = first; card <= last; card++)); do
    list+="${list:+,}$card"
  done
  printf '%s' "$list"
}

# Run one service, or print its resolved argv and environment in --dry-run mode.
# label is the log file name: logs/<label>.log starts with the command line.
pd_run() {
  local label=$1 logdir="$PD_LOG_DIR" command
  shift
  unset ftp_proxy https_proxy http_proxy all_proxy FTP_PROXY HTTPS_PROXY HTTP_PROXY ALL_PROXY
  export PYTHONPATH="$CODEBASE_DIR/vllm-ascend:$CODEBASE_DIR/vllm${PYTHONPATH:+:$PYTHONPATH}"
  if [[ $PD_DRY_RUN == 1 ]]; then
    "$PD_PYTHON" - "$label" "$@" <<'PY'
import json
import os
import sys

label, argv = sys.argv[1], sys.argv[2:]
names = (
    "PYTHONPATH", "VLLM_HOST_IP", "MASTER_ADDR", "HCCL_IF_IP",
    "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME",
    "ASCEND_RT_VISIBLE_DEVICES", "LD_LIBRARY_PATH",
    "VLLM_USE_V2_MODEL_RUNNER", "VLLM_WORKER_MULTIPROC_METHOD",
    "VLLM_ENGINE_READY_TIMEOUT_S", "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS",
    "VLLM_LOGGING_LEVEL", "HCCL_EXEC_TIMEOUT", "HCCL_CONNECT_TIMEOUT",
    "HCCL_BUFFSIZE", "HCCL_OP_EXPANSION_MODE", "HCCL_INTRA_ROCE_ENABLE",
    "OMP_PROC_BIND", "OMP_NUM_THREADS", "TASK_QUEUE_ENABLE",
    "PYTORCH_NPU_ALLOC_CONF",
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
