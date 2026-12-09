#!/usr/bin/env bash
# Edge A (76.76.26.120, NPU 4) — edge instance 0 of 1.
# Copied from ../sidecar/edge.sh (the curl-verified 194/195 deployment). Only
# the edge host changed: its address (76.76.26.194 -> 76.76.26.120) and its
# data-plane pair (exported below). The NPU stays 4, which is also the card the
# 16-120 deployment used on this host (device_id 4 in its rank table). Flags,
# ports, master-port and the model path layout are unchanged; 120 keeps the
# weights at /weight/Qwen3.6-27B/, the same location 194 used.
#
# Start this LAST: the edge is the only side that blocks waiting for its links
# (605s per IO, up to 4 IOs on a 1-edge/2-cloud topology).
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# 120's data-plane reality (verified 2026-12-08, see README §8): this host's
# RoCE NIC is Huawei hisdk3 (19e5:0222) and the container's rdma-core 39 has
# no verbs provider that claims it, so ibv_get_device_list() returns empty and
# rc_verbs cannot come up inside this container at all. The port-0 RoCE
# fabric (136.120.3.0/24) does not reach 195 either (195.32.1.2 unroutable;
# only the x.32.2.0/24 subnets behind port 1 forward, and pairing with 195's
# port 1 would need host routes on both sides). The only working path to the
# cloud is the management NIC enp125s0f1 (76.76.26.120 -> 76.76.26.195,
# direct L2), so run the wire as TCP over it. The cloud launchers advertise
# their mgmt NIC (enp189s0f0) as well, so each side can route to the other's
# wire address. Export before sourcing so env.sh keeps these values, and keep
# :- so an explicit UCX_TLS=... / UCX_NET_DEVICES=... on the command line
# still wins (e.g. for a future rc_verbs retry: UCX_TLS=rc_verbs,tcp,self,
# UCX_NET_DEVICES=rocep131s0f0:1,enp131s0f1, UCX_IB_GID_INDEX=3 — and note
# that gid 3, not 0, is the RoCE v2 GID on rocep131s0f0).
export UCX_TLS="${UCX_TLS:-tcp,self}"
export UCX_NET_DEVICES="${UCX_NET_DEVICES:-enp125s0f1}"
# No rank table in this deployment (see README §7): on the host data plane the
# edge is its own 1-rank torch world, there is no cross-host HCCL domain. The
# 16-120 deployment did share one (world_size=3) and exported RANK_TABLE_FILE
# for it; if that value is still in the environment, HCCL would build process
# groups from the old 120+16 table. Drop it, and say so when it was set.
if [[ -n ${RANK_TABLE_FILE:-} ]]; then
  printf '[LWD][preflight] note: unsetting RANK_TABLE_FILE=%s (no cross-host HCCL world here)\n' "$RANK_TABLE_FILE" >&2
  unset RANK_TABLE_FILE
fi
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_runtime_env

export VLLM_HOST_IP=76.76.26.120
export MASTER_ADDR=76.76.26.120
# This host numbers its NPUs 1..4 (there is no davinci0); the four devices
# visible to the container map to logical ids 0..3 in ascending physical order
# (davinci1->0 ... davinci4->3, verified 2026-12-08: id 0 = 910B4-1 61GB,
# id 3 = 910B4 29.5GB), so NPU 4 — the 910B4 the 16-120 deployment used here —
# is logical id 3. A value of 4 fails CANN init with EE2002 (expected [0, 4)),
# and 0 lands on NPU 1 (910B4-1 64GB) instead.
export ASCEND_RT_VISIBLE_DEVICES=3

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
