#!/usr/bin/env bash
# Edge C (76.76.26.194, NPU 6) — edge instance 1 of 2, on the SAME host as edge 0.
# Same flags as edge.sh (the pipeline-wide knobs --max-model-len /
# --max-num-seqs / --max-num-batched-tokens / --gpu-memory-utilization must stay
# identical across all four launchers). What differs from edge.sh is what two
# processes on one host cannot share: the API port (8511 vs 8510), the master
# port (29528 vs 29527), the NPU (6 vs 5) and instance_id (1 vs 0).
#
# libucp stays at env.sh's default ($CODEBASE_DIR/ucx/lib) because this is 194.
#
# Start this LAST, like edge.sh: it blocks waiting for its links (605s per IO,
# 8 IOs: one UP and one DOWN per cloud DP). Start edge.sh first: it spawns the sidecar daemon for this host, and
# this process then attaches to it (the spawn/attach race is serialised by a
# flock in ucx_port.py:201-207, so starting both at once is also safe).
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_runtime_env

export VLLM_HOST_IP=76.76.26.194
export MASTER_ADDR=76.76.26.194
export ASCEND_RT_VISIBLE_DEVICES=6

lwd_require_ucx_runtime

# Host data plane constraints (v0.30.0): the edge must run TP=1 and DP=1; it
# never listens, so the topology gives it no ctrl_port/data_port/coord_port.
lwd_run "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve /weight/Qwen3.6-27B/ \
  --host 0.0.0.0 \
  --port 8511 \
  --master-addr 76.76.26.194 --master-port 29528 \
  --pipeline-parallel-size 1 \
  --tensor-parallel-size 1 \
  --additional-config '{"enable_cpu_binding":true,"lwd_config":{"path":'"${LWD_TOPOLOGY_JSON}"',"role":"edge","instance_id":1}}' \
  --enforce-eager \
  --trust-remote-code --served-model-name qwen3.6 \
  --max-model-len 65536 --max-num-seqs 128 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling
