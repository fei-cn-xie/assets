#!/usr/bin/env bash
# Edge A (76.76.26.120, NPU 0) — edge instance 0 of 1.
# Copied from ../sidecar/edge.sh (the curl-verified 194/195 deployment). Only
# the edge host changed: its address (76.76.26.194 -> 76.76.26.120), its NPU
# (4 -> 0) and its RoCE pair (exported below). Flags, ports, master-port and
# the model path layout are unchanged; 120 keeps the weights at
# /weight/Qwen3.6-27B/, the same location 194 used.
#
# Start this LAST: the edge is the only side that blocks waiting for its links
# (605s per IO, up to 4 IOs on a 1-edge/2-cloud topology).
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# 120's RoCE pair is not the 194/195 one (rocep67s0f0:1,enp67s0f0np0, gid 5):
# here it is rocep131s0f0,enp131s0f0 with gid index 0. Export before sourcing so
# env.sh keeps these values, and keep :- so an explicit UCX_NET_DEVICES=... /
# UCX_IB_GID_INDEX=... on the command line still wins. The cloud launchers do
# not export them and keep the env.sh default, which is what 195 uses.
export UCX_NET_DEVICES="${UCX_NET_DEVICES:-rocep131s0f0,enp131s0f0}"
export UCX_IB_GID_INDEX="${UCX_IB_GID_INDEX:-0}"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_runtime_env

export VLLM_HOST_IP=76.76.26.120
export MASTER_ADDR=76.76.26.120
export ASCEND_RT_VISIBLE_DEVICES=0

lwd_require_ucx_runtime

# Host data plane constraints (v0.30.0): the edge must run TP=1 and DP=1; it
# never listens, so the topology gives it no ctrl_port/data_port/coord_port.
lwd_run "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve /weight/Qwen3.6-27B/ \
  --host 0.0.0.0 \
  --port 8510 \
  --master-addr 76.76.26.120 --master-port 29527 \
  --pipeline-parallel-size 1 \
  --tensor-parallel-size 1 \
  --additional-config '{"enable_cpu_binding":true,"lwd_config":{"path":'"${LWD_TOPOLOGY_JSON}"',"role":"edge","instance_id":0}}' \
  --enforce-eager \
  --trust-remote-code --served-model-name qwen3.6 \
  --max-model-len 65536 --max-num-seqs 128 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling
