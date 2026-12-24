#!/usr/bin/env bash
# Shared environment for the centralized (no edge, no LWD) PD deployment of
# DeepSeek-V4-Flash-0731 on 950DT products:
#
#   prefill  76.76.26.248  NPU 0-7  DP=1 TP=8   MooncakeConnectorV2 kv_producer
#   decode   76.76.26.250  NPU 0-7  DP=8 TP=1   MooncakeConnectorV2 kv_consumer
#   proxy    76.76.26.248:9060                  vllm-ascend load-balance proxy (CPU only)
#
# The client talks to the proxy, which posts every request to the prefill
# engine and then to one decode engine; the KV cache moves P -> D through
# Mooncake. The prefill stage is one TP8 engine. The decode stage is one
# `vllm serve` process per DP rank, which is what the official recipe's
# launch_online_dp.py does; the launchers loop over the ranks in shell.
#
# Shape: the vllm-ascend DeepSeek-V4-Flash tutorial, section 5.2 "PD Separation
# Deployment" (proxy first P then D, no edge, no LWD control plane), with the
# two roles on separate hosts. The tutorial's own 950DT recipe is single-node
# (prefill DP1/TP1 + PCP4 on NPUs 0-3, decode DP4/TP1 on NPUs 4-7).
#
# Engine flags and runtime environment: the P/D engines of the validated LWD
# edge-cloud script for the same checkpoint (243 prefill TP8, 244 decode DP8),
# with every LWD, UCX and edge item removed. The differences from the
# tutorial's 950DT recipe are listed in README.md.
#
# Sourced, never executed. Every constant below may be overridden by exporting
# it beforehand. None of them is exported here: nothing in vLLM reads a PD_*
# variable. The runtime environment of the engines (HCCL_*, OMP_*, VLLM_*) is
# the reference script's own set and is assigned unconditionally: an ambient
# value of the same name does not survive.
CODEBASE_DIR="${CODEBASE_DIR:-/vllm-workspace}"
PD_PYTHON="${PD_PYTHON:-python3}"
# The engines invoke the module entry point rather than the `vllm` script, so
# the interpreter is explicit and independent of PATH.

PD_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# One log per service, each starting with the command that was run:
# logs/{proxy,prefill-rank0,decode-rank0..7}.log
PD_LOG_DIR="${PD_LOG_DIR:-$PD_SCRIPT_DIR/logs}"
# The load-balance proxy of vllm-ascend, called by path and never vendored.
PD_PROXY_SCRIPT="${PD_PROXY_SCRIPT:-$CODEBASE_DIR/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py}"

# --- hosts, NICs and checkpoints ---------------------------------------------
# The two hosts do not share a filesystem, so the checkpoint path is per role.
# 950DT products run the original checkpoint; both roles must load the same one.
PD_PREFILL_HOST="${PD_PREFILL_HOST:-76.76.26.248}"
PD_PREFILL_NIC="${PD_PREFILL_NIC:-enp145s0f0}"
PD_PREFILL_MODEL="${PD_PREFILL_MODEL:-/weight/DeepSeek-V4-Flash-0731}"
PD_DECODE_HOST="${PD_DECODE_HOST:-76.76.26.250}"
PD_DECODE_NIC="${PD_DECODE_NIC:-enp145s0f0}"
PD_DECODE_MODEL="${PD_DECODE_MODEL:-/weight/DeepSeek-V4-Flash-0731}"
# The proxy runs on the prefill host.
PD_PROXY_HOST="${PD_PROXY_HOST:-76.76.26.248}"

# --- parallelism and devices -------------------------------------------------
PD_PREFILL_DP_SIZE="${PD_PREFILL_DP_SIZE:-1}"
PD_PREFILL_TP_SIZE="${PD_PREFILL_TP_SIZE:-8}"
PD_DECODE_DP_SIZE="${PD_DECODE_DP_SIZE:-8}"
PD_DECODE_TP_SIZE="${PD_DECODE_TP_SIZE:-1}"
# Card index offset of both stages. Rank r of a stage with T cards per rank
# owns cards offset + r*T .. offset + (r+1)*T - 1: the prefill rank owns cards
# 0-7, decode rank r owns card r.
PD_DEVICE_OFFSET="${PD_DEVICE_OFFSET:-0}"
# Neither stage uses prefill context parallelism (the tutorial's 950DT recipe
# spreads prefill over PCP4 instead of TP8).
PD_PCP_SIZE=1

# --- knobs of the two engines ------------------------------------------------
PD_SERVED_MODEL_NAME="${PD_SERVED_MODEL_NAME:-dsv4}"
PD_MAX_MODEL_LEN="${PD_MAX_MODEL_LEN:-1048576}"
PD_BLOCK_SIZE="${PD_BLOCK_SIZE:-32}"
PD_GPU_MEM_UTIL="${PD_GPU_MEM_UTIL:-0.9}"
PD_PREFILL_MAX_NUM_SEQS="${PD_PREFILL_MAX_NUM_SEQS:-32}"
PD_PREFILL_MAX_NUM_BATCHED_TOKENS="${PD_PREFILL_MAX_NUM_BATCHED_TOKENS:-16384}"
PD_DECODE_MAX_NUM_SEQS="${PD_DECODE_MAX_NUM_SEQS:-56}"
PD_DECODE_MAX_NUM_BATCHED_TOKENS="${PD_DECODE_MAX_NUM_BATCHED_TOKENS:-1024}"
# DSpark speculative decoding on both stages with the same token count.
PD_NUM_SPECULATIVE_TOKENS="${PD_NUM_SPECULATIVE_TOKENS:-5}"
# FP8 KV cache and FP8 indexer cache; both stages must agree so the transferred
# KV cache is directly reusable.
PD_KV_CACHE_DTYPE="${PD_KV_CACHE_DTYPE:-fp8}"
PD_INDEXER_KV_DTYPE="${PD_INDEXER_KV_DTYPE:-fp8}"

# --- ports -------------------------------------------------------------------
# A per-rank port is its base plus the DP rank. The reference script's own
# ports: prefill API 9000, DP rpc 12321, torch master 29525, KV handshake base
# 36010; decode API 9100-9107, DP rpc 12325, torch master 29526, KV handshake
# base 37010. 9060 is the port the operator serves on 248. MooncakeConnectorV2
# reserves kv_port .. kv_port + DP*TP + DP - 1 per instance (worker handshake
# ports, then scheduler control ports), so every base stays clear of the
# 20000-27999 range AscendDirectTransport allocates randomly on an 8-NPU node.
PD_PROXY_PORT="${PD_PROXY_PORT:-9060}"

PD_PREFILL_PORT_BASE="${PD_PREFILL_PORT_BASE:-9000}"
PD_PREFILL_DP_RPC_PORT="${PD_PREFILL_DP_RPC_PORT:-12321}"
PD_PREFILL_MASTER_PORT="${PD_PREFILL_MASTER_PORT:-29525}"
PD_PREFILL_KV_PORT_BASE="${PD_PREFILL_KV_PORT_BASE:-36010}"

PD_DECODE_PORT_BASE="${PD_DECODE_PORT_BASE:-9100}"
PD_DECODE_DP_RPC_PORT="${PD_DECODE_DP_RPC_PORT:-12325}"
PD_DECODE_MASTER_PORT="${PD_DECODE_MASTER_PORT:-29526}"
PD_DECODE_KV_PORT_BASE="${PD_DECODE_KV_PORT_BASE:-37010}"

# The proxy waits for every engine of both stages before it starts serving.
PD_PROXY_WAIT_S="${PD_PROXY_WAIT_S:-36000}"
PD_SKIP_BACKEND_WAIT="${PD_SKIP_BACKEND_WAIT:-0}"

PD_DRY_RUN=0
if [[ $# == 1 && $1 == --dry-run ]]; then
  PD_DRY_RUN=1
elif [[ $# != 0 ]]; then
  printf 'Usage: bash %s [--dry-run]\n' "$0" >&2
  exit 2
fi

# Runtime environment common to the two engine processes, exactly the
# variables the reference script's engine_env exports for the cloud engines,
# minus the UCX and LWD ones.
pd_runtime_env() {
  export PYTHONPATH="$CODEBASE_DIR/vllm-ascend:$CODEBASE_DIR/vllm${PYTHONPATH:+:$PYTHONPATH}"
  # Model Runner V1 on both stages, as in the reference script.
  export VLLM_USE_V2_MODEL_RUNNER=0
  export VLLM_WORKER_MULTIPROC_METHOD=spawn
  export VLLM_ENGINE_READY_TIMEOUT_S=3600
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
  export VLLM_LOGGING_LEVEL=INFO
  export HCCL_BUFFSIZE=1024
  export OMP_PROC_BIND=false
  export OMP_NUM_THREADS=10
  export TASK_QUEUE_ENABLE=1
  export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
  # Automatic UB communication resources; no /etc/hixlep endpoint files.
  export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
  # The reference script unsets both for its cloud engines: Ascend 950PR/950DT
  # do not support HCCL_INTRA_ROCE_ENABLE, and it does not select a HCCL
  # operation expansion mode. Unset them so an ambient value cannot leak in.
  unset HCCL_INTRA_ROCE_ENABLE HCCL_OP_EXPANSION_MODE
}

# Per-host addressing: role is "prefill" (248) or "decode" (250). The NIC serves
# Gloo, TP and HCCL. VLLM_HOST_IP pins the address vLLM derives its peer
# addresses from, so it must be the host's own service IP.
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

# Number of ports MooncakeConnectorV2 reserves per instance from its kv_port
# base: DP*PP*PCP*TP worker handshake ports, then DP scheduler control ports.
pd_kv_port_span() { # dp-size tp-size
  printf '%s' "$(( $1 * $2 * PD_PCP_SIZE + $1 ))"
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

# Start one process per DP rank in the background and wait for all of them, or
# run them one after another in --dry-run. A rank that exits non-zero makes the
# script exit 1 after every rank has finished; it does not stop the others.
# Ctrl+C reaches the whole foreground process group.
# usage: pd_run_ranks <function> <dp-size>
pd_run_ranks() {
  local launcher=$1 dp_size=$2 rank pid status=0
  local -a pids=()

  for ((rank = 0; rank < dp_size; rank++)); do
    # A subshell per rank, also in --dry-run: every rank must resolve its
    # command from the same starting environment.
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

  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      status=1
    fi
  done
  return "$status"
}

# Run one service, or print its resolved argv and environment in --dry-run mode,
# one JSON record per line. label is the log file name: logs/<label>.log starts
# with the command line.
pd_run() {
  local label=$1 logdir="$PD_LOG_DIR" command
  shift
  unset ftp_proxy https_proxy http_proxy all_proxy FTP_PROXY HTTPS_PROXY HTTP_PROXY ALL_PROXY
  if [[ $PD_DRY_RUN == 1 ]]; then
    "$PD_PYTHON" - "$label" "$@" <<'PY'
import json
import os
import sys

label, argv = sys.argv[1], sys.argv[2:]
names = (
    "PYTHONPATH", "VLLM_HOST_IP", "MASTER_ADDR", "HCCL_IF_IP",
    "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME",
    "ASCEND_RT_VISIBLE_DEVICES", "ASCEND_LOCAL_COMM_RES",
    "VLLM_USE_V2_MODEL_RUNNER", "VLLM_WORKER_MULTIPROC_METHOD",
    "VLLM_ENGINE_READY_TIMEOUT_S", "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS",
    "VLLM_LOGGING_LEVEL", "HCCL_BUFFSIZE", "HCCL_OP_EXPANSION_MODE",
    "HCCL_INTRA_ROCE_ENABLE", "OMP_PROC_BIND", "OMP_NUM_THREADS",
    "TASK_QUEUE_ENABLE", "PYTORCH_NPU_ALLOC_CONF",
    # Reported only: the reference script sets none of these.
    "LD_LIBRARY_PATH", "HCCL_EXEC_TIMEOUT", "HCCL_CONNECT_TIMEOUT",
    "VLLM_RPC_TIMEOUT",
)
print(json.dumps({
    "label": label,
    "command": argv,
    "environment": {name: os.environ.get(name) for name in names},
}, ensure_ascii=False))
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
