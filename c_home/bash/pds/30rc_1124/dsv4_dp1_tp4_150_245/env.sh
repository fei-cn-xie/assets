#!/usr/bin/env bash
# Shared environment for the edge/cloud (LWD) PD deployment of
# DeepSeek-V4-Flash-0731 on feat/pd-sep-lwd-v0.30.0 (the weights in that
# directory are FP8; vLLM detects the quantization itself, this package passes
# no --quantization):
#
#   edge    76.76.26.150  NPU 1    TP=1 DP=1  -> client-facing API 9060
#   cloud 0 76.76.26.245  NPU 0-3  TP=4 DP=1  prefill, Mooncake kv_producer
#                                               14570-14573, ctrl 6100 / data 7200
#   cloud 1 76.76.26.245  NPU 4-7  TP=4 DP=1  decode,  Mooncake kv_consumer,
#                                               ctrl 6101 / data 7201
#   proxy   76.76.26.245:8102                 LWD PD proxy (CPU only)
#   model   150: /home/weight/DeepSeek-V4-Flash-0731  (see LWD_EDGE_MODEL)
#           245: /weight/DeepSeek-V4-Flash-0731       (see LWD_CLOUD_MODEL)
#
# The edge tokenizes, embeds and samples; P and D each run every transformer
# layer on their own four cards. The edge hands each request to the proxy, the
# proxy registers it with one P DP and one D DP (their coord_port), and the KV
# cache moves P -> D through the native Mooncake connector.
#
# Derived from c_home/bash/base/lwd_dp1_tp8_150_243/env.sh (same hosts on the
# edge side, same DeepSeek-V4 knobs, RoCE/GID probing, preflights, --dry-run)
# plus the PD parts of c_home/bash/pds/30rc_1124/sidecar (topology schema,
# per-stage ports, Mooncake producer/consumer, LWD proxy).
#
# Sourced, never executed. Overrides may be exported beforehand:
#   CODEBASE_DIR, LWD_PYTHON, LWD_TOPOLOGY, LWD_EDGE_MODEL, LWD_CLOUD_MODEL,
#   LWD_TENANT_KEY_FILE, LWD_UCX_LIB_DIR, LWD_UCX_TCP_ONLY,
#   LWD_UCX_NET_DEVICES_EDGE, LWD_UCX_NET_DEVICES_CLOUD,
#   LWD_EDGE_UCX_IB_GID_INDEX, LWD_CLOUD_UCX_IB_GID_INDEX, LWD_UCX_IB_GID_INDEX,
#   VLLM_LOGGING_LEVEL, VLLM_LWD_LOG_LEVEL, VLLM_ENGINE_READY_TIMEOUT_S,
#   LWD_MAX_MODEL_LEN, LWD_MAX_NUM_SEQS, LWD_MAX_NUM_BATCHED_TOKENS,
#   LWD_GPU_MEM_UTIL, LWD_ENABLE_PREFIX_CACHING, LWD_ENABLE_EXPERT_PARALLEL,
#   LWD_CLOUD_KV_CACHE_DTYPE, LWD_ENABLE_MTP, LWD_KV_CONNECTOR,
#   LWD_PREFILL_CUDAGRAPH_MODE, LWD_DECODE_CUDAGRAPH_MODE,
#   LWD_CLOUD_LOAD_STRATEGY, LWD_CLOUD_HOST_BIND, LWD_SKIP_CLOUD_WAIT,
#   LWD_CLOUD_WAIT_S, and every LWD_*_PORT / LWD_*_DEVICES below.
export CODEBASE_DIR="${CODEBASE_DIR:-/vllm-workspace}"
export LWD_PYTHON="${LWD_PYTHON:-python3}"
# The validated packages invoke the module entry point rather than the `vllm`
# script, so the interpreter is explicit and independent of PATH.
export PYTHONPATH="$CODEBASE_DIR/vllm-ascend:$CODEBASE_DIR/vllm${PYTHONPATH:+:$PYTHONPATH}"

LWD_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LWD_SCRIPT_DIR
# One topology file for all roles; it must be identical on both hosts.
export LWD_TOPOLOGY="${LWD_TOPOLOGY:-$LWD_SCRIPT_DIR/pd_host_topology.yaml}"
# JSON-escaped form of the topology path, needed only by the engine launchers.
# Lazy on purpose: sourcing env.sh must not spawn an interpreter.
lwd_topology_json() {
  "$LWD_PYTHON" -c 'import json, os; print(json.dumps(os.environ["LWD_TOPOLOGY"]))'
}

lwd_info() { printf '[lwd] %s\n' "$*" >&2; }
lwd_warn() { printf '[lwd][warn] %s\n' "$*" >&2; }
lwd_error() { printf '[lwd][error] %s\n' "$*" >&2; }

# --- hosts, NICs and checkpoint ----------------------------------------------
# 150 is a 910B4 (A2) host, 245 is an Ascend 950DT (A5) host; the data plane is
# host-to-host UCX, so the two generations only differ in their NPU knobs.
export LWD_EDGE_HOST="${LWD_EDGE_HOST:-76.76.26.150}"
export LWD_EDGE_NIC="${LWD_EDGE_NIC:-enp131s0f0}"
export LWD_CLOUD_HOST="${LWD_CLOUD_HOST:-76.76.26.245}"
export LWD_CLOUD_NIC="${LWD_CLOUD_NIC:-enp145s0f0}"
# The two hosts do not share a filesystem, so the checkpoint path is per host
# (the same layout the validated packages have): 150 keeps it under
# /home/weight, 245 under /weight. The edge reads only the tensors it owns
# (embedding, lm_head, hc_head*, tid2eid): the role filter drops the rest
# before the tensor is read from the shard, so the full set of layer weights is
# never materialized there. Both clouds read every layer.
export LWD_EDGE_MODEL="${LWD_EDGE_MODEL:-/home/weight/DeepSeek-V4-Flash-0731}"
export LWD_CLOUD_MODEL="${LWD_CLOUD_MODEL:-/weight/DeepSeek-V4-Flash-0731}"
export LWD_SERVED_MODEL_NAME="${LWD_SERVED_MODEL_NAME:-dsv4}"
# Path of the PD tenant key on the edge. Must equal edges[0].coordination
# .tenant_key_file in the topology (check_topology.sh asserts it).
export LWD_TENANT_KEY_FILE="${LWD_TENANT_KEY_FILE:-/vllm-workspace/lwd_tenant.key}"

# --- parallelism and devices --------------------------------------------------
# One DP per cloud instance, four cards per replica: the split the official
# 950DT single-node PD recipe uses for this checkpoint (prefill NPU 0-3, decode
# NPU 4-7). The edge may only run data-parallel-size 1 with TP=1. To change the
# split, override the device lists AND LWD_CLOUD_TP together (and rename the
# directory, which encodes the shape).
export LWD_EDGE_DEVICES="${LWD_EDGE_DEVICES:-1}"
export LWD_PREFILL_DEVICES="${LWD_PREFILL_DEVICES:-0,1,2,3}"
export LWD_DECODE_DEVICES="${LWD_DECODE_DEVICES:-4,5,6,7}"
export LWD_EDGE_TP="${LWD_EDGE_TP:-1}"
export LWD_EDGE_DP="${LWD_EDGE_DP:-1}"
export LWD_CLOUD_TP="${LWD_CLOUD_TP:-4}"
export LWD_CLOUD_DP="${LWD_CLOUD_DP:-1}"

# --- ports --------------------------------------------------------------------
# 9060 (edge) is the only port a client needs. The proxy is internal: the edge
# posts to it, it posts to the coord_ports. The cloud engines still start an
# OpenAI API server each, but bound to LWD_CLOUD_HOST_BIND (loopback by
# default): the coordination listeners are separate uvicorn servers on
# coord_port (lwd_cloud_control.py:639-659), so nothing in the PD path calls
# 8600/8601. Set LWD_CLOUD_HOST_BIND=0.0.0.0 to query them from outside.
export LWD_EDGE_PORT="${LWD_EDGE_PORT:-9060}"
export LWD_PROXY_PORT="${LWD_PROXY_PORT:-8102}"
export LWD_CLOUD_HOST_BIND="${LWD_CLOUD_HOST_BIND:-127.0.0.1}"
export LWD_PREFILL_PORT="${LWD_PREFILL_PORT:-8600}"
export LWD_DECODE_PORT="${LWD_DECODE_PORT:-8601}"
# Must equal the ports of the matching cloud DP in pd_host_topology.yaml
# (check_topology.sh asserts it).
export LWD_PREFILL_CTRL_PORT="${LWD_PREFILL_CTRL_PORT:-6100}"
export LWD_PREFILL_DATA_PORT="${LWD_PREFILL_DATA_PORT:-7200}"
export LWD_PREFILL_COORD_PORT="${LWD_PREFILL_COORD_PORT:-8100}"
export LWD_DECODE_CTRL_PORT="${LWD_DECODE_CTRL_PORT:-6101}"
export LWD_DECODE_DATA_PORT="${LWD_DECODE_DATA_PORT:-7201}"
export LWD_DECODE_COORD_PORT="${LWD_DECODE_COORD_PORT:-8101}"
export LWD_EDGE_MASTER_PORT="${LWD_EDGE_MASTER_PORT:-29527}"
export LWD_PREFILL_MASTER_PORT="${LWD_PREFILL_MASTER_PORT:-29525}"
export LWD_DECODE_MASTER_PORT="${LWD_DECODE_MASTER_PORT:-29526}"
# Mooncake handshake base ports. The producer binds one port per (dp, tp) pair,
# i.e. LWD_PREFILL_KV_PORT .. +LWD_CLOUD_TP-1; the consumer only connects out,
# so its base only has to stay clear of that range.
export LWD_PREFILL_KV_PORT="${LWD_PREFILL_KV_PORT:-14570}"
export LWD_DECODE_KV_PORT="${LWD_DECODE_KV_PORT:-14580}"

# --- knobs shared by the edge and both clouds ---------------------------------
# --max-model-len is hashed into the PD input-processor ABI fingerprint
# (lwd_mm_identity.compute_processor_fingerprint), so a drift here rejects
# every request with "PD input processor ABI does not match this cloud".
# max_num_batched_tokens / max_num_seqs are not compared in PD mode
# (lwd_edge_engine.py:379-386), but keeping one value for the whole pipeline
# keeps the UP frame budget and the admission behaviour uniform.
export LWD_MAX_MODEL_LEN="${LWD_MAX_MODEL_LEN:-65536}"
export LWD_MAX_NUM_SEQS="${LWD_MAX_NUM_SEQS:-128}"
export LWD_MAX_NUM_BATCHED_TOKENS="${LWD_MAX_NUM_BATCHED_TOKENS:-8192}"
export LWD_GPU_MEM_UTIL="${LWD_GPU_MEM_UTIL:-0.90}"
# Prefix caching on all three roles, as in every validated PD package (the
# cloud's "prefix caching with KV connector" guard is lifted when pd.enabled,
# lwd_cloud_engine.py:119-131). P reserves the prefix snapshot the D imports.
export LWD_ENABLE_PREFIX_CACHING="${LWD_ENABLE_PREFIX_CACHING:-1}"

# --- cloud-only knobs ----------------------------------------------------------
# Expert parallelism is what the official DeepSeek-V4 recipes use with TP>1.
export LWD_ENABLE_EXPERT_PARALLEL="${LWD_ENABLE_EXPERT_PARALLEL:-1}"
# KV cache dtype of both clouds. On 950DT (A5) DeepSeek-V4 has two
# self-consistent modes: `fp8` -> the FP8 attention plan with a 608 B/token SWA
# cache row (head_dim + 96), `bfloat16` -> the BF16 plan with a 512 B row
# (attention/dsa_attn_kv_plan.py:246-273 and models/deepseek_v4/model.py:131-144).
# vLLM's `auto` resolves the cache to the model dtype (bf16) while the plan
# stays FP8, and the op then fails during graph capture with
# "ori_kv head dimension ... 512. It should be 608." P and D must use the SAME
# dtype so the transferred KV cache is directly reusable. The edge must NOT get
# it (no KV cache there, and 910B4 has no FP8 attention).
export LWD_CLOUD_KV_CACHE_DTYPE="${LWD_CLOUD_KV_CACHE_DTYPE:-fp8}"
# ACL graph mode per stage: prefill runs eager (it only ever prefills), decode
# captures the decode steps. Empty = --enforce-eager (faster startup, lower
# decode throughput).
export LWD_PREFILL_CUDAGRAPH_MODE="${LWD_PREFILL_CUDAGRAPH_MODE:-}"
export LWD_DECODE_CUDAGRAPH_MODE="${LWD_DECODE_CUDAGRAPH_MODE-FULL_DECODE_ONLY}"
# Weight-load strategy of the clouds. Empty = vLLM default (auto: prefetch only
# on NFS/Lustre when the checkpoint fits in RAM). The official recipes pass
# `prefetch`; do that only when this host has RAM to spare for the whole
# checkpoint, twice (one copy per cloud engine).
export LWD_CLOUD_LOAD_STRATEGY="${LWD_CLOUD_LOAD_STRATEGY:-}"
# Speculative decoding is OFF for the first bring-up. The LWD cloud only has a
# drafter path for method=mtp, and that needs classic `mtp.*` weights plus
# num_nextn_predict_layers in the checkpoint (the 0731 recipes use dspark,
# which has no LWD adaptation). MTP is cloud-only in LWD anyway: never pass
# --speculative-config to the edge.
export LWD_ENABLE_MTP="${LWD_ENABLE_MTP:-0}"
# KV connector of the P -> D hand-off: MooncakeHybridConnector, the one built
# for DeepSeek-V4's cache layout. Every DSV4 PD e2e config and the A2/A3 recipes
# use it, its register_kv_caches has a dedicated compress branch (shared
# physical pages; indexer K/scale are inner views), and it reads the LWD
# handoff plan on the decode side like MooncakeConnectorV1 does (fix
# 97503f549e, with unit tests). V1 is the fallback: it is what the LWD examples
# and the curl-verified Qwen packages use, but no DSV4 recipe runs it.
# MooncakeConnectorV2 (the 950DT centralized recipe) must NOT be used here: it
# sizes the import from request.prompt_token_ids, which LWD leaves empty, so the
# decoder imports no KV and dies in the hash-MoE bookkeeping.
export LWD_KV_CONNECTOR="${LWD_KV_CONNECTOR:-MooncakeHybridConnector}"

# --- host data plane ------------------------------------------------------------
# libucp is loaded by name through LD_LIBRARY_PATH, so this directory has to
# hold libucp.so.0 on both hosts.
export LWD_UCX_LIB_DIR="${LWD_UCX_LIB_DIR:-$CODEBASE_DIR/ucx/lib}"
# 1 = pin the data plane to TCP over the NIC below. Default 0 = use RoCE when
# an ACTIVE IB device belongs to this host's data NIC, otherwise fall back to
# TCP with a warning. The peers may end up on different transports: UCX
# negotiates per link.
export LWD_UCX_TCP_ONLY="${LWD_UCX_TCP_ONLY:-0}"
# Explicit UCX_NET_DEVICES per host (e.g. "rocep131s0f0:1,enp131s0f0"); empty
# means auto-detect.
export LWD_UCX_NET_DEVICES_EDGE="${LWD_UCX_NET_DEVICES_EDGE:-}"
export LWD_UCX_NET_DEVICES_CLOUD="${LWD_UCX_NET_DEVICES_CLOUD:-}"
# RoCE GID index per host, given by the operator: 150 is 11, 245 is 1. A
# non-empty value is used as is (and sanity-checked against the host's GID
# table at startup); set it empty to go back to auto-detection.
export LWD_EDGE_UCX_IB_GID_INDEX="${LWD_EDGE_UCX_IB_GID_INDEX:-11}"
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

# Runtime environment common to the three engine processes.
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
  # INFO for the bring-up: the LWD link/handshake progress, the PD registration
  # lines and the KV cache lines live at INFO/WARNING. Drop both to ERROR for
  # benchmark runs.
  export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
  export VLLM_LWD_LOG_LEVEL="${VLLM_LWD_LOG_LEVEL:-INFO}"
  # The edge blocks up to 605s per link inside worker init until a cloud's UCX
  # listener answers, and READY only reaches the frontend afterwards: the 600s
  # default would kill the edge before its own link timeout
  # (vllm/v1/engine/core_client.py:712-724). Both clouds also need minutes for
  # a 280 GiB checkpoint on four cards each, so the budget is generous.
  export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
  # The platform asks for this whenever the HCCL operator timeout is long (on
  # the 950DT hosts it is 1836s, platform.py:945): the execute_model RPC timeout
  # of the multiproc executor must exceed it, or a long TP collective trips it.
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
    state=$(cat "$dev/ports/1/state" 2>/dev/null || true)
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
# role is "edge" or "cloud" (both cloud stages share the host settings).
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

  # Tuning validated by v30_rc on 194/195 and reused by every later package.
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

# Per-host addressing: role is "edge" (150), "prefill" or "decode" (both 245).
lwd_host_env() {
  local role=$1 host nic devices hccl_mode ucx_role
  case $role in
    edge)
      host=$LWD_EDGE_HOST nic=$LWD_EDGE_NIC devices=$LWD_EDGE_DEVICES
      hccl_mode="${LWD_EDGE_HCCL_EXPANSION_MODE:-AIV}"
      ucx_role=edge
      ;;
    prefill)
      host=$LWD_CLOUD_HOST nic=$LWD_CLOUD_NIC devices=$LWD_PREFILL_DEVICES
      hccl_mode="${LWD_CLOUD_HCCL_EXPANSION_MODE:-AIV}"
      ucx_role=cloud
      ;;
    decode)
      host=$LWD_CLOUD_HOST nic=$LWD_CLOUD_NIC devices=$LWD_DECODE_DEVICES
      hccl_mode="${LWD_CLOUD_HCCL_EXPANSION_MODE:-AIV}"
      ucx_role=cloud
      ;;
    *) lwd_error "lwd_host_env: role must be edge, prefill or decode, got $role"; return 2 ;;
  esac
  export VLLM_HOST_IP="$host"
  export MASTER_ADDR="$host"
  export HCCL_IF_IP="$host"
  export GLOO_SOCKET_IFNAME="$nic"
  export TP_SOCKET_IFNAME="$nic"
  export HCCL_SOCKET_IFNAME="$nic"
  export ASCEND_RT_VISIBLE_DEVICES="$devices"
  export HCCL_OP_EXPANSION_MODE="$hccl_mode"
  # AIV is what every validated LWD package used; the official 950DT
  # DeepSeek-V4 recipe prefers CCU_SCHED. Keep the proven default for the
  # bring-up and switch later if a cloud is the bottleneck.
  lwd_ucx_env "$ucx_role" "$host" "$nic"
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
    prefill | decode) model=$LWD_CLOUD_MODEL ;;
    *) lwd_error "lwd_model_preflight: role must be edge, prefill or decode, got $role"; return 2 ;;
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
    "hidden_size",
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

# PD reads the tenant key on the edge while the engine assembles
# (pd/edge_runtime.py validate_clouds -> lwd_edge_probe.py:128-136), so a
# missing file kills the edge at startup instead of at the first request.
lwd_require_tenant_key() {
  if [[ -r $LWD_TENANT_KEY_FILE ]]; then
    return 0
  fi
  if [[ $LWD_DRY_RUN == 1 ]]; then
    lwd_info "edge: (dry-run) tenant key not inspected: $LWD_TENANT_KEY_FILE"
    return 0
  fi
  lwd_error "edge: tenant key file is not readable: $LWD_TENANT_KEY_FILE"
  lwd_error "it must be the path in edges[0].coordination.tenant_key_file of the topology"
  lwd_error "create it once on $LWD_EDGE_HOST, e.g.: head -c 32 /dev/urandom > $LWD_TENANT_KEY_FILE"
  exit 9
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

# Print the handshake ports a Mooncake producer binds: base .. base + tp - 1.
lwd_kv_port_range() {
  local base=$1 count=$2 i
  for ((i = 0; i < count; i++)); do
    printf '%s\n' "$((base + i))"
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

# The edge blocks up to 605s per link inside worker init, and the clouds bind
# their listeners only once their engines reach worker init, after the weight
# load. Polling first keeps a slow load from eating that budget. The proxy and
# the coord listeners are included so the first request cannot lose the race
# against them either.
lwd_wait_cloud_listeners() {
  if [[ $LWD_DRY_RUN == 1 || ${LWD_SKIP_CLOUD_WAIT:-0} == 1 ]]; then
    return 0
  fi
  local deadline=$((SECONDS + ${LWD_CLOUD_WAIT_S:-3600}))
  local pair missing announced=0
  local -a pairs=(
    "$LWD_CLOUD_HOST:$LWD_PREFILL_CTRL_PORT"
    "$LWD_CLOUD_HOST:$LWD_PREFILL_DATA_PORT"
    "$LWD_CLOUD_HOST:$LWD_PREFILL_COORD_PORT"
    "$LWD_CLOUD_HOST:$LWD_DECODE_CTRL_PORT"
    "$LWD_CLOUD_HOST:$LWD_DECODE_DATA_PORT"
    "$LWD_CLOUD_HOST:$LWD_DECODE_COORD_PORT"
    "$LWD_CLOUD_HOST:$LWD_PROXY_PORT"
  )
  while :; do
    missing=0
    for pair in "${pairs[@]}"; do
      if ! lwd_tcp_probe "${pair%:*}" "${pair##*:}"; then
        missing=1
      fi
    done
    if ((missing == 0)); then
      lwd_info "cloud $LWD_CLOUD_HOST answers on the P/D control, data and coordination ports, and the proxy on $LWD_PROXY_PORT"
      return 0
    fi
    if ((announced == 0)); then
      lwd_info "waiting for the cloud listeners on $LWD_CLOUD_HOST: P $LWD_PREFILL_CTRL_PORT/$LWD_PREFILL_DATA_PORT/$LWD_PREFILL_COORD_PORT, D $LWD_DECODE_CTRL_PORT/$LWD_DECODE_DATA_PORT/$LWD_DECODE_COORD_PORT, proxy $LWD_PROXY_PORT (start cloud_p.sh, cloud_d.sh and start_proxy.sh first)"
      announced=1
    fi
    if ((SECONDS >= deadline)); then
      lwd_error "cloud listeners still unreachable after ${LWD_CLOUD_WAIT_S:-3600}s"
      lwd_error "start cloud_p.sh, cloud_d.sh and start_proxy.sh on $LWD_CLOUD_HOST first, raise LWD_CLOUD_WAIT_S, or set LWD_SKIP_CLOUD_WAIT=1"
      exit 7
    fi
    sleep 5
  done
}

# Flags every role passes identically.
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

# The OpenAI API server of a cloud engine. Nobody in the PD path calls it (see
# the port block above), so it stays on loopback by default.
lwd_cloud_http_args() {
  local role=$1 port
  case $role in
    prefill) port=$LWD_PREFILL_PORT ;;
    decode) port=$LWD_DECODE_PORT ;;
    *) lwd_error "lwd_cloud_http_args: role must be prefill or decode, got $role"; return 2 ;;
  esac
  LWD_CLOUD_HTTP_ARGS=(--host "$LWD_CLOUD_HOST_BIND" --port "$port")
}

# Cloud-only flags; role is "prefill" or "decode".
lwd_cloud_args() {
  local role=$1 graph_mode
  case $role in
    prefill) graph_mode=$LWD_PREFILL_CUDAGRAPH_MODE ;;
    decode) graph_mode=$LWD_DECODE_CUDAGRAPH_MODE ;;
    *) lwd_error "lwd_cloud_args: role must be prefill or decode, got $role"; return 2 ;;
  esac
  # deepseek_v4 forces block size 32 on its own; spelled out because the
  # indexer indexes DSV4_BLOCK_SIZES[block_size]. indexer_kv_dtype "auto"
  # resolves to fp8 on 950DT and int8 on 910B4/A3. Both clouds must agree on
  # the KV layout: the edge checks that P and D report the same prefix hash
  # block size (pd/edge_runtime.py validate_clouds).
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
  if [[ -n $graph_mode ]]; then
    LWD_CLOUD_ARGS+=(--compilation-config "{\"cudagraph_mode\":\"$graph_mode\"}")
  else
    LWD_CLOUD_ARGS+=(--enforce-eager)
  fi
  if [[ $LWD_ENABLE_MTP == 1 ]]; then
    LWD_CLOUD_ARGS+=(--speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}')
  fi
}

# Mooncake P -> D hand-off; role is "prefill" (kv_producer) or "decode"
# (kv_consumer). The declared dp_size/tp_size must match what both engines
# really launch with. kv_rank is omitted: no connector under kv_p2p reads it.
lwd_kv_args() {
  local role=$1 kv_role kv_port
  case $role in
    prefill)
      kv_role=kv_producer kv_port=$LWD_PREFILL_KV_PORT
      ;;
    decode)
      kv_role=kv_consumer kv_port=$LWD_DECODE_KV_PORT
      ;;
    *) lwd_error "lwd_kv_args: role must be prefill or decode, got $role"; return 2 ;;
    esac
  LWD_KV_ARGS=(--kv-transfer-config '{"kv_connector":"'"$LWD_KV_CONNECTOR"'","kv_role":"'"$kv_role"'","kv_port":'"$kv_port"',"kv_connector_extra_config":{"prefill":{"dp_size":'"$LWD_CLOUD_DP"',"tp_size":'"$LWD_CLOUD_TP"'},"decode":{"dp_size":'"$LWD_CLOUD_DP"',"tp_size":'"$LWD_CLOUD_TP"'}}}')
}

# Edge-only flags.
lwd_edge_args() {
  LWD_EDGE_ARGS=(
    --tool-call-parser deepseek_v4
    --enable-auto-tool-choice
    --reasoning-parser deepseek_v4
    # The edge never warms up or captures (its forward is hijacked by LWD), so
    # this only mirrors the validated edge launchers.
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

# The JSON-valued flags are assembled from shell pieces, so a stray brace only
# shows up when vLLM parses them. Parse them here: a dry run that prints them
# without validating them is exactly how such a typo gets through.
argv = sys.argv[1:]
for index, flag in enumerate(argv[:-1]):
    if flag not in (
        "--additional-config",
        "--attention-config",
        "--compilation-config",
        "--kv-transfer-config",
        "--speculative-config",
    ):
        continue
    try:
        json.loads(argv[index + 1])
    except ValueError as exc:
        print("invalid JSON after %s: %s" % (flag, exc), file=sys.stderr)
        sys.exit(2)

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
    "command": argv,
    "environment": {name: os.environ.get(name) for name in names},
}, ensure_ascii=False, indent=2))
PY
  else
    exec "$@"
  fi
}
