#!/usr/bin/env bash
# Edge C (76.76.26.17, NPU 0) — edge instance 1 of 2.
# Same flags as edge.sh (the pipeline-wide knobs --max-model-len /
# --max-num-seqs / --max-num-batched-tokens / --gpu-memory-utilization must stay
# identical across all four launchers). Only the host, instance_id and the model
# path differ. The API port (8510) and the master port (29527) are the same as
# edge.sh on purpose: 17 is a different host, so the two edges cannot collide.
#
# Model path and NPU follow ../lwd_dp2_tp4_17_231 (17 is an a2 host whose RoCE
# pair has the same device names as 194/195, so env.sh's UCX defaults apply).
#
# Start this LAST, like edge.sh: it blocks waiting for its links (605s per IO,
# 4 IOs).
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# 17 keeps libucp under /home/extra/ucx/lib; env.sh's default is the 194/195
# location ($CODEBASE_DIR/ucx/lib). Export before sourcing so env.sh keeps it,
# and keep :- so an explicit LWD_UCX_LIB_DIR=... on the command line still wins.
export LWD_UCX_LIB_DIR="${LWD_UCX_LIB_DIR:-/home/extra/ucx/lib}"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_runtime_env

export VLLM_HOST_IP=76.76.26.17
export MASTER_ADDR=76.76.26.17
export ASCEND_RT_VISIBLE_DEVICES=0

lwd_require_ucx_runtime

# Host data plane constraints (v0.30.0): the edge must run TP=1 and DP=1; it
# never listens, so the topology gives it no ctrl_port/data_port/coord_port.
lwd_run "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve /home/weight/Qwen3.6-27B/ \
  --host 0.0.0.0 \
  --port 8510 \
  --master-addr 76.76.26.17 --master-port 29527 \
  --pipeline-parallel-size 1 \
  --tensor-parallel-size 1 \
  --additional-config '{"enable_cpu_binding":true,"lwd_config":{"path":'"${LWD_TOPOLOGY_JSON}"',"role":"edge","instance_id":1}}' \
  --enforce-eager \
  --trust-remote-code --served-model-name qwen3.6 \
  --max-model-len 65536 --max-num-seqs 128 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling
