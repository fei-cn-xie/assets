#!/usr/bin/env bash
# Shared environment for the NON-PD LWD edge/cloud deployment of
# DeepSeek-V4-Flash-0731 (the weights in that directory are FP8; vLLM detects
# the quantization itself, this package passes no --quantization):
#
#   edge   76.76.26.150  NPU 1     TP=1 DP=1  -> client-facing API 9060
#   cloud  76.76.26.243  NPU 0-7   TP=8 DP=1  -> API on 127.0.0.1:9070 (nobody
#                                               calls it), ctrl 6100 / data 7200
#   model  150: /home/weight/DeepSeek-V4-Flash-0731   (see LWD_EDGE_MODEL)
#          243: /weight/DeepSeek-V4-Flash-0731        (see LWD_CLOUD_MODEL)
#
# One engine spans both hosts: the edge tokenizes, embeds and samples, the
# cloud runs every transformer layer. No PD proxy, no Mooncake KV hand-off.
#
# Derived from c_home/bash/pds/30rc_1124/lwd_dp2_tp4_17_231/env.sh (the newest
# curl-verified host-comm package). Kept: the runtime knobs, the UCX tuning,
# the libucp preflight, the port preflight and the --dry-run helper. Dropped:
# everything PD (kv-transfer, proxy, per-stage ports, MTP-by-default).
#
# Sourced, never executed. Overrides may be exported beforehand:
#   CODEBASE_DIR, LWD_PYTHON, LWD_TOPOLOGY, LWD_EDGE_MODEL,
#   LWD_CLOUD_MODEL, LWD_UCX_LIB_DIR, LWD_UCX_TCP_ONLY,
#   LWD_UCX_NET_DEVICES_EDGE, LWD_UCX_NET_DEVICES_CLOUD,
#   LWD_EDGE_UCX_IB_GID_INDEX, LWD_CLOUD_UCX_IB_GID_INDEX, LWD_UCX_IB_GID_INDEX,
#   VLLM_LOGGING_LEVEL, VLLM_LWD_LOG_LEVEL, VLLM_ENGINE_READY_TIMEOUT_S,
#   LWD_MAX_MODEL_LEN, LWD_MAX_NUM_SEQS, LWD_MAX_NUM_BATCHED_TOKENS,
#   LWD_GPU_MEM_UTIL, LWD_ENABLE_PREFIX_CACHING, LWD_ENABLE_EXPERT_PARALLEL,
#   LWD_CLOUD_KV_CACHE_DTYPE, LWD_ENABLE_MTP, LWD_CLOUD_CUDAGRAPH_MODE,
#   LWD_CLOUD_LOAD_STRATEGY, LWD_CLOUD_HEADLESS, LWD_CLOUD_HOST_BIND,
#   LWD_CLOUD_PORT, LWD_SKIP_CLOUD_WAIT, LWD_CLOUD_WAIT_S
export CODEBASE_DIR="${CODEBASE_DIR:-/vllm-workspace}"
export LWD_PYTHON="${LWD_PYTHON:-python3}"
# v30_rc invokes the module entry point rather than the `vllm` script, so the
# interpreter is explicit and independent of PATH.
export PYTHONPATH="$CODEBASE_DIR/vllm-ascend:$CODEBASE_DIR/vllm${PYTHONPATH:+:$PYTHONPATH}"

LWD_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LWD_SCRIPT_DIR
# One topology file for both roles; it must be identical on both hosts.
export LWD_TOPOLOGY="${LWD_TOPOLOGY:-$LWD_SCRIPT_DIR/lwd_host_topology.yaml}"
# JSON-escaped form of the topology path, needed only by the engine launchers.
# Lazy on purpose: sourcing env.sh must not spawn an interpreter.
lwd_topology_json() {
  "$LWD_PYTHON" -c 'import json, os; print(json.dumps(os.environ["LWD_TOPOLOGY"]))'
}

lwd_info() { printf '[lwd] %s\n' "$*" >&2; }
lwd_warn() { printf '[lwd][warn] %s\n' "$*" >&2; }
lwd_error() { printf '[lwd][error] %s\n' "$*" >&2; }

# --- hosts, NICs and checkpoint ----------------------------------------------
# 150 is a 910B4 (A2) host, 243 is an Ascend 950DT host; the data plane is
# host-to-host UCX, so the two generations only differ in their NPU knobs.
export LWD_EDGE_HOST="${LWD_EDGE_HOST:-76.76.26.150}"
export LWD_EDGE_NIC="${LWD_EDGE_NIC:-enp131s0f0}"
export LWD_CLOUD_HOST="${LWD_CLOUD_HOST:-76.76.26.243}"
export LWD_CLOUD_NIC="${LWD_CLOUD_NIC:-enp145s0f0}"
# The two hosts do not share a filesystem, so the checkpoint path is per host
# (the same layout the validated packages have): 150 keeps it under
# /home/weight, 243 under /weight. The edge reads only the tensors it owns
# (embedding, lm_head, hc_head*, tid2eid): the role filter drops the rest
# before the tensor is read from the shard, so the full set of layer weights is
# never materialized there.
export LWD_EDGE_MODEL="${LWD_EDGE_MODEL:-/home/weight/DeepSeek-V4-Flash-0731}"
export LWD_CLOUD_MODEL="${LWD_CLOUD_MODEL:-/weight/DeepSeek-V4-Flash-0731}"
export LWD_SERVED_MODEL_NAME="${LWD_SERVED_MODEL_NAME:-dsv4}"

# --- parallelism and devices --------------------------------------------------
# The edge may only run data-parallel-size 1 and a non-PD topology needs the
# same DP count on both sides, so the cloud is 1 DP x 8 TP.
export LWD_EDGE_DEVICES="${LWD_EDGE_DEVICES:-1}"
export LWD_CLOUD_DEVICES="${LWD_CLOUD_DEVICES:-0,1,2,3,4,5,6,7}"
export LWD_EDGE_TP="${LWD_EDGE_TP:-1}"
export LWD_EDGE_DP="${LWD_EDGE_DP:-1}"
export LWD_CLOUD_TP="${LWD_CLOUD_TP:-8}"
export LWD_CLOUD_DP="${LWD_CLOUD_DP:-1}"

# --- ports --------------------------------------------------------------------
# 9060 is the only port reachable from outside the deployment. The cloud still
# starts an OpenAI API server, but bound to LWD_CLOUD_HOST_BIND (loopback by
# default): nothing ever calls it (the edge talks over ctrl_port/data_port
# only), so it must not listen on the network.
#
# LWD_CLOUD_HEADLESS=1 drops the API server entirely. It is NOT the default
# because `vllm serve --headless` does not start on this branch: run_headless
# never binds the handshake socket nor calls wait_for_engine_startup, so
# nothing answers the engine core's HELLO and it dies after 5 minutes with
# "Did not receive response from front-end process within 5 minutes"
# (vllm/entrypoints/cli/serve.py:250-269 vs vllm/v1/engine/utils.py:1275-1306).
export LWD_EDGE_PORT="${LWD_EDGE_PORT:-9060}"
export LWD_CLOUD_HEADLESS="${LWD_CLOUD_HEADLESS:-0}"
export LWD_CLOUD_HOST_BIND="${LWD_CLOUD_HOST_BIND:-127.0.0.1}"
export LWD_CLOUD_PORT="${LWD_CLOUD_PORT:-9070}"
export LWD_CLOUD_CTRL_PORT="${LWD_CLOUD_CTRL_PORT:-6100}"
export LWD_CLOUD_DATA_PORT="${LWD_CLOUD_DATA_PORT:-7200}"
export LWD_EDGE_MASTER_PORT="${LWD_EDGE_MASTER_PORT:-29527}"
export LWD_CLOUD_MASTER_PORT="${LWD_CLOUD_MASTER_PORT:-29525}"

# --- knobs that MUST be identical on both sides -------------------------------
# (max_num_batched_tokens, max_num_seqs) are compared at startup: a mismatch
# makes the cloud hold prefills behind decodes forever without any error
# (vllm/v1/lwd_control/control_edge_scheduler/lwd_edge_engine.py:319-337).
# Prefix caching must match too (same file, :212-220).
export LWD_MAX_MODEL_LEN="${LWD_MAX_MODEL_LEN:-65536}"
export LWD_MAX_NUM_SEQS="${LWD_MAX_NUM_SEQS:-128}"
export LWD_MAX_NUM_BATCHED_TOKENS="${LWD_MAX_NUM_BATCHED_TOKENS:-8192}"
export LWD_GPU_MEM_UTIL="${LWD_GPU_MEM_UTIL:-0.90}"
export LWD_ENABLE_PREFIX_CACHING="${LWD_ENABLE_PREFIX_CACHING:-1}"

# --- cloud-only knobs ----------------------------------------------------------
# Expert parallelism is what the official DeepSeek-V4 recipes use with TP=8.
export LWD_ENABLE_EXPERT_PARALLEL="${LWD_ENABLE_EXPERT_PARALLEL:-1}"
# KV cache dtype of the cloud. On 950DT (A5) DeepSeek-V4 has two self-consistent
# modes: `fp8` -> the FP8 attention plan with a 608 B/token SWA cache row
# (head_dim + 96), `bfloat16` -> the BF16 plan with a 512 B row
# (attention/dsa_attn_kv_plan.py:246-273 and models/deepseek_v4/model.py:131-144).
# vLLM's `auto` resolves the cache to the model dtype (bf16) while the plan
# stays FP8, and the op then fails during graph capture with
# "ori_kv head dimension ... 512. It should be 608." The official 950DT recipe
# passes `fp8`; the edge must NOT get it (no KV cache there, and 910B4 has no
# FP8 attention).
export LWD_CLOUD_KV_CACHE_DTYPE="${LWD_CLOUD_KV_CACHE_DTYPE:-fp8}"
# ACL graph for decode steps only, as in the validated decode launcher. Set it
# empty to start with --enforce-eager instead (faster startup, lower decode
# throughput).
export LWD_CLOUD_CUDAGRAPH_MODE="${LWD_CLOUD_CUDAGRAPH_MODE-FULL_DECODE_ONLY}"
# Weight-load strategy of the cloud. Empty = vLLM default (auto: prefetch only
# on NFS/Lustre when the checkpoint fits in RAM). The official recipes pass
# `prefetch`; do that only when this host has RAM to spare for the whole
# checkpoint.
export LWD_CLOUD_LOAD_STRATEGY="${LWD_CLOUD_LOAD_STRATEGY:-}"
# Speculative decoding is OFF for the first bring-up. The LWD cloud only has a
# drafter path for method=mtp, and that needs classic `mtp.*` weights plus
# num_nextn_predict_layers in the checkpoint (the 0731 recipes use dspark,
# which has no LWD adaptation). Keep 0 unless the checkpoint really is MTP.
export LWD_ENABLE_MTP="${LWD_ENABLE_MTP:-0}"

# --- host data plane ------------------------------------------------------------
# libucp is loaded by name through LD_LIBRARY_PATH, so this directory has to
# hold libucp.so.0 on both hosts.
export LWD_UCX_LIB_DIR="${LWD_UCX_LIB_DIR:-$CODEBASE_DIR/ucx/lib}"
# 1 = pin the data plane to TCP over the NIC above. Default 0 = use RoCE when
# an ACTIVE IB device belongs to this host's data NIC, otherwise fall back to
# TCP with a warning. The peers may end up on different transports: UCX
# negotiates per link.
export LWD_UCX_TCP_ONLY="${LWD_UCX_TCP_ONLY:-0}"
# Explicit UCX_NET_DEVICES per host (e.g. "rocep131s0f0:1,enp131s0f0"); empty
# means auto-detect.
export LWD_UCX_NET_DEVICES_EDGE="${LWD_UCX_NET_DEVICES_EDGE:-}"
export LWD_UCX_NET_DEVICES_CLOUD="${LWD_UCX_NET_DEVICES_CLOUD:-}"
# RoCE GID index per host, read off the hosts' GID tables: the RoCE v2 IPv4 GID
# that carries the host IP is index 10 on 150 and index 1 on 243. A non-empty
# value is used as is (and sanity-checked against the GID table at startup);
# set it empty to go back to auto-detection.
export LWD_EDGE_UCX_IB_GID_INDEX="${LWD_EDGE_UCX_IB_GID_INDEX:-10}"
export LWD_CLOUD_UCX_IB_GID_INDEX="${LWD_CLOUD_UCX_IB_GID_INDEX:-1}"
# Last-resort RoCE GID index when neither the per-host value nor the
# auto-detection yields one. 5 is the value validated on 194/195/17/231.
export LWD_UCX_IB_GID_INDEX="${LWD_UCX_IB_GID_INDEX:-5}"
export LWD_UCX_IB_PORT="${LWD_UCX_IB_PORT:-1}"
# Only for self-tests: root of the sysfs tree used by the RoCE detection.
export LWD_SYSFS_ROOT="${LWD_SYSFS_ROOT:-/sys}"

LWD_DRY_RUN=0
if [[ $# == 1 && $1 == --dry-run ]]; then
  LWD_DRY_RUN=1
elif [[ $# != 0 ]]; then
  printf 'Usage: bash %s [--dry-run]\n' "$0" >&2
  exit 2
fi

# Runtime environment common to both engine processes.
lwd_runtime_env() {
  export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
  export HCCL_BUFFSIZE=1024
  export TORCH_DISTRIBUTED_DETAIL="${TORCH_DISTRIBUTED_DETAIL:-DEBUG}"
  export VLLM_WORKER_MULTIPROC_METHOD=spawn
  export OMP_PROC_BIND=false
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
  export TASK_QUEUE_ENABLE=1
  # Only preload jemalloc where it actually exists: an unconditional LD_PRELOAD
  # floods every child with "cannot be preloaded: ignored" ERROR lines.
  if [[ -f /usr/lib/aarch64-linux-gnu/libjemalloc.so.2 ]]; then
    export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libjemalloc.so.2${LD_PRELOAD:+:$LD_PRELOAD}"
  fi
  # INFO for the bring-up: the LWD link/handshake progress and the KV cache
  # lines live at INFO/WARNING. Drop both to ERROR for benchmark runs.
  export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
  export VLLM_LWD_LOG_LEVEL="${VLLM_LWD_LOG_LEVEL:-INFO}"
  # The edge blocks up to 605s inside worker init until the cloud's UCX
  # listener answers, and READY only reaches the frontend afterwards: the 600s
  # default would kill the edge before its own link timeout
  # (vllm/v1/engine/core_client.py:712-724).
  export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
  # The platform asks for this whenever the HCCL operator timeout is long (on
  # 243 it is 1836s, platform.py:945): the execute_model RPC timeout of the
  # multiproc executor must exceed it, or a long TP=8 collective trips it.
  export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-3000}"
  # The LWD cloud refuses the V2 model runner
  # (vllm-ascend worker/lwd_cloud_model/lwd_cloud_worker.py:80-81). The official
  # 950DT DeepSeek-V4 recipe sets it, so drop it explicitly.
  unset VLLM_USE_V2_MODEL_RUNNER
}

# Print "<ibdev>" for an ACTIVE RoCE device that belongs to the given NIC.
lwd_find_roce_device() {
  local nic=$1 sysfs=$2 dev state suffix
  # 1) sysfs link: /sys/class/infiniband/<dev>/device/net/<nic>
  for dev in "$sysfs"/class/infiniband/*; do
    [[ -d $dev ]] || continue
    [[ -e $dev/device/net/$nic ]] || continue
    state=$(cat "$dev/ports/1/state" 2>/dev/null || true)
    [[ $state == *ACTIVE* ]] || continue
    printf '%s\n' "${dev##*/}"
    return 0
  done
  # 2) Same-numbered pair rule, as validated on 194/195 (enp67s0f0np0 <->
  # rocep67s0f0) and 231 (enp196s0f0 <-> rocep196s0f0). A device that exposes
  # its netdevs but not this one is rejected.
  suffix=${nic#enp}
  suffix=${suffix%%np[0-9]*}
  for dev in "rocep${suffix}" "roce${nic}" "$nic"; do
    [[ -d $sysfs/class/infiniband/$dev ]] || continue
    if [[ -d $sysfs/class/infiniband/$dev/device/net ]]; then
      [[ -e $sysfs/class/infiniband/$dev/device/net/$nic ]] || continue
    fi
    state=$(cat "$sysfs/class/infiniband/$dev/ports/1/state" 2>/dev/null || true)
    [[ $state == *ACTIVE* ]] || continue
    printf '%s\n' "$dev"
    return 0
  done
  return 1
}

# Print the GID index of the RoCE v2 IPv4 GID that carries this host's IP.
lwd_find_gid_index() {
  local dev=$1 port=$2 host=$3 sysfs=$4
  local base="$sysfs/class/infiniband/$dev/ports/$port"
  local hexip idx type gid
  hexip=$(printf '%s' "$host" | awk -F. '{printf "%02x%02x:%02x%02x", $1, $2, $3, $4}')
  for idx in $(seq 0 31); do
    type=$(cat "$base/gid_attrs/types/$idx" 2>/dev/null || true)
    [[ $type == "RoCE v2 IPv4"* ]] || continue
    gid=$(cat "$base/gids/$idx" 2>/dev/null || true)
    [[ ${gid,,} == *"$hexip" ]] || continue
    printf '%s\n' "$idx"
    return 0
  done
  return 1
}

# Warn when a pinned GID index is not this host's RoCE v2 IPv4 GID. The pinned
# value is still used: it comes from the host's own GID table.
lwd_warn_unexpected_gid() {
  local role=$1 dev=$2 port=$3 host=$4 sysfs=$5 idx=$6
  local base="$sysfs/class/infiniband/$dev/ports/$port"
  local type gid hexip
  type=$(cat "$base/gid_attrs/types/$idx" 2>/dev/null || true)
  gid=$(cat "$base/gids/$idx" 2>/dev/null || true)
  hexip=$(printf '%s' "$host" | awk -F. '{printf "%02x%02x:%02x%02x", $1, $2, $3, $4}')
  if [[ $type != "RoCE v2 IPv4"* || ${gid,,} != *"$hexip" ]]; then
    lwd_warn "$role: pinned gid index $idx on $dev is type='${type:-<none>}' gid='${gid:-<none>}', not the RoCE v2 IPv4 GID of $host"
    lwd_warn "$role: check $base/gid_attrs/types/ and $base/gids/, then fix LWD_${role^^}_UCX_IB_GID_INDEX (still using $idx)"
  fi
}

# UCX configuration of one host: RoCE when available, TCP otherwise.
lwd_ucx_env() {
  local role=$1 host=$2 nic=$3
  local sysfs=$LWD_SYSFS_ROOT
  local port=$LWD_UCX_IB_PORT
  local explicit pinned dev gid
  case $role in
    edge)
      explicit=$LWD_UCX_NET_DEVICES_EDGE
      pinned=$LWD_EDGE_UCX_IB_GID_INDEX
      ;;
    cloud)
      explicit=$LWD_UCX_NET_DEVICES_CLOUD
      pinned=$LWD_CLOUD_UCX_IB_GID_INDEX
      ;;
    *) lwd_error "lwd_ucx_env: role must be edge or cloud, got $role"; return 2 ;;
  esac
  explicit="${explicit:-${UCX_NET_DEVICES:-}}"

  if [[ ! -d $sysfs/class/net/$nic ]]; then
    lwd_error "$role: NIC $nic does not exist on this host (looked under $sysfs/class/net)"
    lwd_error "set LWD_EDGE_NIC / LWD_CLOUD_NIC to the data NIC of this host"
    if [[ $LWD_DRY_RUN != 1 ]]; then exit 6; fi
  fi

  # Tuning validated by v30_rc on 194/195 and reused by 17/231.
  unset UCX_IB_NUM_PATHS UCX_MAX_RNDV_LANES
  export UCX_RNDV_THRESH="${UCX_RNDV_THRESH:-512}"
  export UCX_PROTO_ENABLE="${UCX_PROTO_ENABLE:-n}"
  export UCX_RNDV_SCHEME="${UCX_RNDV_SCHEME:-put_zcopy}"

  if [[ $LWD_UCX_TCP_ONLY == 1 ]]; then
    export UCX_TLS="${UCX_TLS:-tcp,self}"
    export UCX_NET_DEVICES="${explicit:-$nic}"
    lwd_warn "$role: LWD_UCX_TCP_ONLY=1, the data plane runs over TCP on $nic"
    return 0
  fi

  if [[ -n $explicit ]]; then
    export UCX_TLS="${UCX_TLS:-rc_verbs,tcp,self}"
    export UCX_NET_DEVICES="$explicit"
    export UCX_IB_GID_INDEX="${UCX_IB_GID_INDEX:-${pinned:-$LWD_UCX_IB_GID_INDEX}}"
    export UCX_IB_MTU="${UCX_IB_MTU:-1024}"
    lwd_info "$role: UCX_NET_DEVICES=$explicit gid_index=$UCX_IB_GID_INDEX (explicit override)"
    return 0
  fi

  if dev=$(lwd_find_roce_device "$nic" "$sysfs"); then
    if [[ -n $pinned ]]; then
      export UCX_IB_GID_INDEX="$pinned"
      lwd_warn_unexpected_gid "$role" "$dev" "$port" "$host" "$sysfs" "$pinned"
    elif gid=$(lwd_find_gid_index "$dev" "$port" "$host" "$sysfs"); then
      export UCX_IB_GID_INDEX="$gid"
    else
      export UCX_IB_GID_INDEX="$LWD_UCX_IB_GID_INDEX"
      lwd_warn "$role: no RoCE v2 IPv4 GID on $dev matches $host; using gid index $UCX_IB_GID_INDEX"
    fi
    export UCX_TLS="${UCX_TLS:-rc_verbs,tcp,self}"
    export UCX_NET_DEVICES="${dev}:${port},${nic}"
    export UCX_IB_MTU="${UCX_IB_MTU:-1024}"
    lwd_info "$role: RoCE data plane: device=$dev port=$port gid_index=$UCX_IB_GID_INDEX netdev=$nic"
    return 0
  fi

  export UCX_TLS="${UCX_TLS:-tcp,self}"
  export UCX_NET_DEVICES="$nic"
  lwd_warn "$role: no ACTIVE RoCE device for $nic; falling back to TCP on it"
  lwd_warn "$role: (LWD_UCX_TCP_ONLY=1 pins this; LWD_UCX_NET_DEVICES_${role^^} overrides the device)"
}

# Per-host addressing: role is "edge" (150) or "cloud" (243).
lwd_host_env() {
  local role=$1 host nic devices hccl_mode
  case $role in
    edge)
      host=$LWD_EDGE_HOST nic=$LWD_EDGE_NIC devices=$LWD_EDGE_DEVICES
      hccl_mode="${LWD_EDGE_HCCL_EXPANSION_MODE:-AIV}"
      ;;
    cloud)
      host=$LWD_CLOUD_HOST nic=$LWD_CLOUD_NIC devices=$LWD_CLOUD_DEVICES
      # AIV is what every validated LWD package used; the official 950DT
      # DeepSeek-V4 recipe prefers CCU_SCHED. Keep the proven default for the
      # bring-up and switch later if the cloud is the bottleneck.
      hccl_mode="${LWD_CLOUD_HCCL_EXPANSION_MODE:-AIV}"
      ;;
    *) lwd_error "lwd_host_env: role must be edge or cloud, got $role"; return 2 ;;
  esac
  export VLLM_HOST_IP="$host"
  export MASTER_ADDR="$host"
  export HCCL_IF_IP="$host"
  export GLOO_SOCKET_IFNAME="$nic"
  export TP_SOCKET_IFNAME="$nic"
  export HCCL_SOCKET_IFNAME="$nic"
  export ASCEND_RT_VISIBLE_DEVICES="$devices"
  export HCCL_OP_EXPANSION_MODE="$hccl_mode"
  lwd_ucx_env "$role" "$host" "$nic"
}

# Fail fast when libucp is absent. ucx_ucp.py loads libucp.so.0 (then
# libucp.so) by name, so it has to be on the loader path; without it the link
# builder raises inside a background thread and the engine only dies at the
# 605s handshake timeout with a misleading "host link not ready".
lwd_require_ucx_runtime() {
  if [[ -d $LWD_UCX_LIB_DIR ]]; then
    export LD_LIBRARY_PATH="$LWD_UCX_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  if [[ $LWD_DRY_RUN == 1 ]]; then
    return 0
  fi
  if "$LWD_PYTHON" -c 'import ctypes, sys
for name in ("libucp.so.0", "libucp.so"):
    try:
        ctypes.CDLL(name)
    except OSError:
        continue
    sys.exit(0)
sys.exit(1)' >/dev/null 2>&1; then
    return 0
  fi
  lwd_error "libucp.so.0 is not loadable on this host"
  lwd_error "the host data plane loads it by name through LD_LIBRARY_PATH"
  lwd_error "(vllm/v1/lwd_comm/data_comm/ucx_ucp.py:34-41); without it the engine"
  lwd_error "only fails after the 605s handshake timeout."
  lwd_error "hint: LWD_UCX_LIB_DIR=<dir with libucp.so.0> bash $0   (now: $LWD_UCX_LIB_DIR)"
  exit 5
}

# Print the checkpoint facts the LWD DeepSeek-V4 path is gated on. Diagnostic
# only: the authoritative check is the engine starting up.
lwd_model_preflight() {
  local role=$1 model
  case $role in
    edge) model=$LWD_EDGE_MODEL ;;
    cloud) model=$LWD_CLOUD_MODEL ;;
    *) lwd_error "lwd_model_preflight: role must be edge or cloud, got $role"; return 2 ;;
  esac
  if [[ ! -f $model/config.json ]]; then
    if [[ $LWD_DRY_RUN == 1 ]]; then
      lwd_info "$role: (dry-run) checkpoint not inspected: $model"
      return 0
    fi
    lwd_error "$role: no config.json under $model"
    lwd_error "set LWD_EDGE_MODEL / LWD_CLOUD_MODEL to the checkpoint directory of this host"
    exit 8
  fi
  if [[ $LWD_DRY_RUN == 1 ]]; then
    return 0
  fi
  "$LWD_PYTHON" - "$role" "$model" <<'PY'
import json
import os
import sys

role, model = sys.argv[1], sys.argv[2]
with open(os.path.join(model, "config.json"), encoding="utf-8") as handle:
    config = json.load(handle)
text = config.get("text_config", config)
fields = (
    "model_type",
    "architectures",
    "num_hash_layers",
    "n_routed_experts",
    "num_experts_per_tok",
    "num_nextn_predict_layers",
)
print("[lwd][model] %s %s: %s" % (
    role,
    model,
    ", ".join("%s=%s" % (name, config.get(name, text.get(name))) for name in fields),
))
if config.get("model_type") != "deepseek_v4":
    print("[lwd][model][warn] model_type is %r, not 'deepseek_v4': the LWD "
          "DeepSeek-V4 path (tid2eid hash routing on the UP payload, the edge "
          "norm guard) is gated on it." % config.get("model_type"))
if any(name.startswith("quant_model_description") for name in os.listdir(model)):
    print("[lwd][model] a ModelSlim quantization description is present; "
          "--quantization is left to auto-detection.")
PY
}

# Refuse to start when a port this role needs is taken, naming the owner.
lwd_preflight() {
  local port
  for port in "$@"; do
    if command -v ss >/dev/null 2>&1 && [[ -n $(ss -ltnH "sport = :${port}" 2>/dev/null) ]]; then
      lwd_error "port $port is already in use:"
      ss -ltnp "sport = :${port}" >&2 || true
      if [[ $LWD_DRY_RUN != 1 ]]; then exit 1; fi
    fi
  done
}

lwd_tcp_probe() {
  local host=$1 port=$2
  # Bound the connect: a filtered port would otherwise stall the wait loop for
  # the kernel's full SYN timeout.
  if command -v timeout >/dev/null 2>&1; then
    if timeout 3 bash -c ': >"/dev/tcp/$1/$2"' _ "$host" "$port" >/dev/null 2>&1; then
      return 0
    fi
  elif (: >"/dev/tcp/$host/$port") >/dev/null 2>&1; then
    return 0
  fi
  if command -v nc >/dev/null 2>&1 && nc -z -w 2 "$host" "$port" >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

# The edge blocks up to 605s per link inside worker init, and the cloud binds
# its listeners before loading the full checkpoint. Polling first keeps a slow
# weight load from eating that budget.
lwd_wait_cloud_listeners() {
  if [[ $LWD_DRY_RUN == 1 || ${LWD_SKIP_CLOUD_WAIT:-0} == 1 ]]; then
    return 0
  fi
  local deadline=$((SECONDS + ${LWD_CLOUD_WAIT_S:-1800}))
  local port missing announced=0
  while :; do
    missing=0
    for port in "$LWD_CLOUD_CTRL_PORT" "$LWD_CLOUD_DATA_PORT"; do
      if ! lwd_tcp_probe "$LWD_CLOUD_HOST" "$port"; then
        missing=1
      fi
    done
    if ((missing == 0)); then
      lwd_info "cloud $LWD_CLOUD_HOST answers on $LWD_CLOUD_CTRL_PORT/$LWD_CLOUD_DATA_PORT"
      return 0
    fi
    if ((announced == 0)); then
      lwd_info "waiting for the cloud listeners on $LWD_CLOUD_HOST:$LWD_CLOUD_CTRL_PORT and :$LWD_CLOUD_DATA_PORT (start cloud.sh first)"
      announced=1
    fi
    if ((SECONDS >= deadline)); then
      lwd_error "cloud listeners still unreachable after ${LWD_CLOUD_WAIT_S:-1800}s"
      lwd_error "start cloud.sh on $LWD_CLOUD_HOST first, raise LWD_CLOUD_WAIT_S, or set LWD_SKIP_CLOUD_WAIT=1"
      exit 7
    fi
    sleep 5
  done
}

# Flags both sides must pass identically.
lwd_shared_args() {
  LWD_SHARED_ARGS=(
    --max-model-len "$LWD_MAX_MODEL_LEN"
    --max-num-seqs "$LWD_MAX_NUM_SEQS"
    --max-num-batched-tokens "$LWD_MAX_NUM_BATCHED_TOKENS"
    --gpu-memory-utilization "$LWD_GPU_MEM_UTIL"
    --async-scheduling
    --tokenizer-mode deepseek_v4
  )
  if [[ $LWD_ENABLE_PREFIX_CACHING == 1 ]]; then
    LWD_SHARED_ARGS+=(--enable-prefix-caching)
  else
    LWD_SHARED_ARGS+=(--no-enable-prefix-caching)
  fi
}

# The cloud's HTTP endpoint. Default: a normal API server bound to loopback,
# the launch path every validated package used. LWD_CLOUD_HEADLESS=1 switches
# to `vllm serve --headless` (no API server at all) -- see the note at
# LWD_CLOUD_HEADLESS above before using it.
lwd_cloud_http_args() {
  if [[ $LWD_CLOUD_HEADLESS == 1 ]]; then
    LWD_CLOUD_HTTP_ARGS=(--headless)
  else
    LWD_CLOUD_HTTP_ARGS=(--host "$LWD_CLOUD_HOST_BIND" --port "$LWD_CLOUD_PORT")
  fi
}

# Cloud-only flags.
lwd_cloud_args() {
  # deepseek_v4 forces block size 32 on its own; spelled out because the
  # indexer indexes DSV4_BLOCK_SIZES[block_size]. indexer_kv_dtype "auto"
  # resolves to fp8 on 950DT and int8 on 910B4/A3.
  LWD_CLOUD_ARGS=(--block-size 32 --attention-config '{"indexer_kv_dtype":"auto"}')
  if [[ -n $LWD_CLOUD_KV_CACHE_DTYPE ]]; then
    LWD_CLOUD_ARGS+=(--kv-cache-dtype "$LWD_CLOUD_KV_CACHE_DTYPE")
  fi
  if [[ $LWD_ENABLE_EXPERT_PARALLEL == 1 ]]; then
    LWD_CLOUD_ARGS+=(--enable-expert-parallel)
  fi
  if [[ -n $LWD_CLOUD_LOAD_STRATEGY ]]; then
    LWD_CLOUD_ARGS+=(--safetensors-load-strategy "$LWD_CLOUD_LOAD_STRATEGY")
  fi
  if [[ -n $LWD_CLOUD_CUDAGRAPH_MODE ]]; then
    LWD_CLOUD_ARGS+=(--compilation-config "{\"cudagraph_mode\":\"$LWD_CLOUD_CUDAGRAPH_MODE\"}")
  else
    LWD_CLOUD_ARGS+=(--enforce-eager)
  fi
  if [[ $LWD_ENABLE_MTP == 1 ]]; then
    LWD_CLOUD_ARGS+=(--speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}')
  fi
}

# Edge-only flags.
lwd_edge_args() {
  LWD_EDGE_ARGS=(
    --tool-call-parser deepseek_v4
    --enable-auto-tool-choice
    --reasoning-parser deepseek_v4
    # The edge never warms up or captures (its forward is hijacked by LWD), so
    # this only mirrors the validated edge launcher.
    --enforce-eager
    # Never prefetch on the edge: `prefetch`/`eager` read whole shards before
    # the role filter can drop them, which would pull every layer shard for the
    # handful of tensors the edge owns.
    --safetensors-load-strategy lazy
  )
}

# Run the server, or print the resolved argv and environment in --dry-run mode.
lwd_run() {
  if [[ $LWD_DRY_RUN == 1 ]]; then
    # Clear LD_PRELOAD for the dry-run helper: on a host without the Linux
    # jemalloc the preload above would break the spawn.
    LD_PRELOAD= "$LWD_PYTHON" - "$@" <<'PY'
import json
import os
import sys

names = (
    "CODEBASE_DIR", "PYTHONPATH", "LWD_TOPOLOGY", "LWD_EDGE_MODEL",
    "LWD_CLOUD_MODEL", "VLLM_HOST_IP", "MASTER_ADDR", "HCCL_IF_IP",
    "ASCEND_RT_VISIBLE_DEVICES", "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME",
    "HCCL_SOCKET_IFNAME", "PYTORCH_NPU_ALLOC_CONF", "HCCL_OP_EXPANSION_MODE",
    "HCCL_BUFFSIZE", "VLLM_WORKER_MULTIPROC_METHOD", "TORCH_DISTRIBUTED_DETAIL",
    "OMP_PROC_BIND", "OMP_NUM_THREADS", "TASK_QUEUE_ENABLE",
    "VLLM_LOGGING_LEVEL", "VLLM_LWD_LOG_LEVEL", "VLLM_ENGINE_READY_TIMEOUT_S",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "VLLM_USE_V2_MODEL_RUNNER", "UCX_TLS",
    "UCX_NET_DEVICES", "UCX_IB_GID_INDEX", "UCX_IB_MTU", "UCX_RNDV_THRESH",
    "UCX_RNDV_SCHEME", "UCX_PROTO_ENABLE", "UCX_IB_NUM_PATHS",
    "UCX_MAX_RNDV_LANES", "LWD_UCX_LIB_DIR", "LD_LIBRARY_PATH", "LD_PRELOAD",
    "LWD_EDGE_UCX_IB_GID_INDEX", "LWD_CLOUD_UCX_IB_GID_INDEX",
)
print(json.dumps({
    "command": sys.argv[1:],
    "environment": {name: os.environ.get(name) for name in names},
}, ensure_ascii=False, indent=2))
PY
  else
    exec "$@"
  fi
}
