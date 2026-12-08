#!/usr/bin/env bash
# Cloud B / prefill (76.76.26.187, NPU 0,1) — cloud instance 0.
# Copied from ../dp1_tp2_120_189/cloud_p.sh, which is
# ../dp1_tp2_120_195/cloud_p.sh (the curl-verified v30_rc cloud_p.sh on 195).
# Differences from 195: the host address, the weights path (187 has them at
# /weight/Qwen3.6-27B/, 195 at /home/weight/Qwen3.6-27B/) and the RoCE gid index.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# 187's gid index is 1; env.sh defaults to 5 (195's value). Export before
# sourcing so env.sh keeps it, and keep :- so an explicit UCX_IB_GID_INDEX=...
# on the command line still wins. UCX_NET_DEVICES is left at the env.sh
# default: 187 uses the same pair as 195.
export UCX_IB_GID_INDEX="${UCX_IB_GID_INDEX:-1}"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
lwd_runtime_env

export VLLM_HOST_IP=76.76.26.187
export MASTER_ADDR=76.76.26.187
export ASCEND_RT_VISIBLE_DEVICES=0,1

lwd_require_ucx_runtime

# coord_port 8100 is the PD registration endpoint the proxy posts to; it lives in
# the topology, not on this command line. ctrl_port 6100 / data_port 7200 too.
lwd_run "$LWD_PYTHON" -m vllm.entrypoints.cli.main serve /weight/Qwen3.6-27B/ \
  --host 0.0.0.0 \
  --port 8600 \
  --master-addr 76.76.26.187 --master-port 29525 \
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
