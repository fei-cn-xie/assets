#!/usr/bin/env bash
# Cloud host 1 / prefill (76.76.26.18, NPU 0,1) — cloud instance 0 of 4.
# Copied from ../2e_dp1_tp2_194_194_195/cloud_p.sh (the curl-verified v30_rc
# reference on 195); only VLLM_HOST_IP / MASTER_ADDR / instance_id differ, plus
# the UCX device override below. This cloud DP serves two connections (edge 0
# and edge 1, both on 194).
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# 18 的 RoCE 设备名尚未确认：默认沿用 194/195 的取值（即 env.sh 的 UCX_NET_DEVICES）。
# 不对就改这一行，或用 UCX_NET_DEVICES=... bash cloud_p.sh 覆盖。
export UCX_NET_DEVICES="${UCX_NET_DEVICES:-rocep67s0f0:1,enp67s0f0np0}"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_runtime_env

export VLLM_HOST_IP=76.76.26.18
export MASTER_ADDR=76.76.26.18
export ASCEND_RT_VISIBLE_DEVICES=0,1

lwd_require_ucx_runtime

# coord_port 8100 is the PD registration endpoint the proxy posts to; it lives in
# the topology, not on this command line. ctrl_port 6100 / data_port 7200 too.
# Model path follows 195 (/home/weight/...); 18 的权重路径未确认，不对就改这一行。
lwd_run "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve /home/weight/Qwen3.6-27B/ \
  --host 0.0.0.0 \
  --port 8600 \
  --master-addr 76.76.26.18 --master-port 29525 \
  --pipeline-parallel-size 1 \
  --tensor-parallel-size 2 \
  --additional-config '{"enable_cpu_binding":true,"lwd_config":{"path":'"${LWD_TOPOLOGY_JSON}"',"role":"cloud","instance_id":0}}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV1","kv_role":"kv_producer","kv_rank":0,"kv_port":14579,"kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":2},"decode":{"dp_size":1,"tp_size":2}}}' \
  --enforce-eager \
  --trust-remote-code --served-model-name qwen3.6 \
  --max-model-len 65536 --max-num-seqs 128 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}'
