#!/usr/bin/env bash
# Validate lwd_host_topology.yaml against the upstream schema and print the
# digest both hosts must agree on.
#
#   bash check_topology.sh [path/to/topology.yaml]
#
# It runs vllm/vllm/config/lwd/topology.py directly (the same trick
# tools/gen_lwd_topology.py uses), so it needs pydantic and pyyaml but neither
# torch nor an NPU. gen_lwd_topology.py itself is NOT used: it only emits
# device-comm topologies (ranks + hccl_world_size), which this host-comm file
# must not have.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -gt 1 ]]; then
  printf 'Usage: bash %s [topology.yaml]\n' "$0" >&2
  exit 2
fi
TOPOLOGY_ARG="${1:-}"
# env.sh parses the positional arguments for --dry-run; hand it none.
set --
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"
LWD_TOPOLOGY="${TOPOLOGY_ARG:-$LWD_TOPOLOGY}"

SCHEMA="$CODEBASE_DIR/vllm/vllm/config/lwd/topology.py"
if [[ ! -f $SCHEMA ]]; then
  printf '[lwd][error] schema not found: %s\n' "$SCHEMA" >&2
  printf '[lwd][error] set CODEBASE_DIR to the checkout that holds vllm/ on this host\n' >&2
  exit 3
fi

"$LWD_PYTHON" - "$LWD_TOPOLOGY" "$SCHEMA" <<'PY'
import runpy
import sys

topology_path, schema_path = sys.argv[1], sys.argv[2]
LwdTopology = runpy.run_path(schema_path)["LwdTopology"]
topology = LwdTopology.from_file(topology_path)
print("[lwd][topology] OK %s" % topology_path)
print("  digest=%s" % topology.digest)
print("  scene=%s comm=%s pd=%s transport=%s" % (
    topology.deployment.scene,
    topology.deployment.data_plane_comm,
    topology.deployment.pd.enabled,
    topology.deployment.data_plane_host.deployment
    if topology.deployment.data_plane_host
    else "default",
))
for role, instances in (("edge", topology.edges), ("cloud", topology.clouds)):
    for instance in instances:
        for dp in instance.dp:
            print("  %s[%d].dp[%d] addr=%s ctrl=%s data=%s coord=%s" % (
                role,
                instance.id,
                dp.dp_idx,
                dp.addr,
                dp.ctrl_port,
                dp.data_port,
                dp.coord_port,
            ))
PY
