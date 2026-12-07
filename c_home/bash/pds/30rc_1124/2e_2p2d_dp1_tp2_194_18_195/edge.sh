#!/usr/bin/env bash
# Edge A (76.76.26.194, NPU 5) — edge instance 0 of 2.
# Flags, ports, master-port and model path are copied from ../sidecar/edge.sh
# (the curl-verified v30_rc reference); only --additional-config's topology path
# is resolved from this directory.
#
# Start this LAST: the edge is the only side that blocks waiting for its links
# (605s per IO, 8 IOs per edge on this topology: UP + DOWN for each of the four
# cloud DPs - prefill and decode on 18, prefill and decode on 195). Start
# edge1.sh after this one: on this host the first engine process spawns the
# sidecar daemon and the second attaches.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_runtime_env

export VLLM_HOST_IP=76.76.26.194
export MASTER_ADDR=76.76.26.194
export ASCEND_RT_VISIBLE_DEVICES=5

lwd_require_ucx_runtime

# Host data plane constraints (v0.30.0): the edge must run TP=1 and DP=1; it
# never listens, so the topology gives it no ctrl_port/data_port/coord_port.
lwd_run "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve /weight/Qwen3.6-27B/ \
  --host 0.0.0.0 \
  --port 8510 \
  --master-addr 76.76.26.194 --master-port 29527 \
  --pipeline-parallel-size 1 \
  --tensor-parallel-size 1 \
  --additional-config '{"enable_cpu_binding":true,"lwd_config":{"path":'"${LWD_TOPOLOGY_JSON}"',"role":"edge","instance_id":0}}' \
  --enforce-eager \
  --trust-remote-code --served-model-name qwen3.6 \
  --max-model-len 65536 --max-num-seqs 128 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling
