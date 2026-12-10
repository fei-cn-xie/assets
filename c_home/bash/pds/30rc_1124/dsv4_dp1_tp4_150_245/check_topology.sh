#!/usr/bin/env bash
# Validate pd_host_topology.yaml and pd_proxy.json and cross-check them with
# the values env.sh and the launchers use. Prints the topology digest every
# process logs as "[LWD][config] ... digest=<16 hex>": the edge, both clouds
# and the proxy must run the same file, and nothing checks that at runtime.
#
#   bash check_topology.sh [path/to/topology.yaml]
#
# It runs the upstream vllm/vllm/config/lwd/topology.py directly (the same
# trick tools/gen_lwd_topology.py uses), so it needs pydantic and pyyaml but
# neither torch nor an NPU, and it loads the upstream UP-block policy
# (ucx_block_policy.py) the same way. pd_proxy.json goes through the upstream
# LwdPdProxyConfig when vllm is importable, otherwise it is read as plain JSON.
# Run it on both hosts after changing an address, a port, the card split or the
# buffer sizes.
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
PROXY="$SCRIPT_DIR/pd_proxy.json"

SCHEMA="$CODEBASE_DIR/vllm/vllm/config/lwd/topology.py"
POLICY="$CODEBASE_DIR/vllm-ascend/vllm_ascend/distributed/lwd_data_plane/host/ucx_block_policy.py"
for file in "$SCHEMA" "$POLICY"; do
  if [[ ! -f $file ]]; then
    lwd_error "not found: $file"
    lwd_error "set CODEBASE_DIR to the checkout that holds vllm/ and vllm-ascend/ on this host"
    exit 3
  fi
done

"$LWD_PYTHON" - "$LWD_TOPOLOGY" "$PROXY" "$SCHEMA" "$POLICY" "$SCRIPT_DIR" <<'PY'
import json
import os
import runpy
import sys
from pathlib import Path

topology_path, proxy_path, schema_path, policy_path, script_dir = sys.argv[1:6]
script_dir = Path(script_dir)
errors = []


def check(ok, message):
    if not ok:
        errors.append(message)
        print("  ERROR: " + message)
    return bool(ok)


def env_int(name):
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        check(False, "env %s is not an integer: %r" % (name, os.environ.get(name)))
        return None


def env_list(name):
    return [item for item in os.environ.get(name, "").split(",") if item]


# ---- topology: upstream schema ------------------------------------------------
LwdTopology = runpy.run_path(schema_path)["LwdTopology"]
topology = LwdTopology.from_file(topology_path)
dep = topology.deployment
host_plane = dep.data_plane_host
print("[lwd][topology] OK %s" % topology_path)
print("  digest=%s" % topology.digest)
print("  scene=%s comm=%s pd=%s transport=%s up=%sMiB down=%sMiB" % (
    dep.scene,
    dep.data_plane_comm,
    dep.pd.enabled,
    host_plane.deployment if host_plane else "default",
    host_plane.up_buffer_size if host_plane else None,
    host_plane.down_buffer_size if host_plane else None,
))
for role, instances in (("edge", topology.edges), ("cloud", topology.clouds)):
    for instance in instances:
        for dp in instance.dp:
            print("  %s[%d].dp[%d] role=%s addr=%s ctrl=%s data=%s coord=%s" % (
                role,
                instance.id,
                dp.dp_idx,
                instance.stage_role or "-",
                dp.addr,
                dp.ctrl_port,
                dp.data_port,
                dp.coord_port,
            ))

check(dep.scene == "lwd_cluster", "scene must be lwd_cluster")
check(dep.pd.enabled is True, "deployment.pd.enabled must be true")
check(dep.data_plane_comm == "host", "data_plane_comm must be host")
check(len(topology.edges) == 1 and len(topology.clouds) == 2,
      "this package is one edge and two clouds")
check([cloud.stage_role for cloud in topology.clouds] == ["prefill", "decode"],
      "cloud 0 must be prefill and cloud 1 decode")

# ---- topology vs env.sh -------------------------------------------------------
edge = topology.edges[0]
edge_host = os.environ.get("LWD_EDGE_HOST")
cloud_host = os.environ.get("LWD_CLOUD_HOST")
check(edge.dp[0].addr == edge_host,
      "edge addr %s != LWD_EDGE_HOST %s" % (edge.dp[0].addr, edge_host))

port_env = {
    "prefill": ("LWD_PREFILL_CTRL_PORT", "LWD_PREFILL_DATA_PORT", "LWD_PREFILL_COORD_PORT"),
    "decode": ("LWD_DECODE_CTRL_PORT", "LWD_DECODE_DATA_PORT", "LWD_DECODE_COORD_PORT"),
}
for cloud in topology.clouds:
    for dp in cloud.dp:
        check(dp.addr == cloud_host,
              "cloud %d addr %s != LWD_CLOUD_HOST %s" % (cloud.id, dp.addr, cloud_host))
        for attr, name in zip(("ctrl_port", "data_port", "coord_port"), port_env[cloud.stage_role]):
            check(getattr(dp, attr) == env_int(name),
                  "clouds[%d].dp[%d].%s=%s != %s=%s" % (
                      cloud.id, dp.dp_idx, attr, getattr(dp, attr),
                      name, os.environ.get(name)))

coordination = edge.coordination
proxy_port = env_int("LWD_PROXY_PORT")
check(coordination is not None and coordination.pd_proxy_url ==
      "http://%s:%s/v1/chat/completions" % (cloud_host, proxy_port),
      "edge pd_proxy_url %r != http://%s:%s/v1/chat/completions" % (
          coordination.pd_proxy_url if coordination else None, cloud_host, proxy_port))
check(coordination is not None and coordination.tenant_key_file ==
      os.environ.get("LWD_TENANT_KEY_FILE"),
      "edge tenant_key_file %r != LWD_TENANT_KEY_FILE %r" % (
          coordination.tenant_key_file if coordination else None,
          os.environ.get("LWD_TENANT_KEY_FILE")))

# ---- proxy vs topology --------------------------------------------------------
targets = {}
try:
    from vllm.v1.lwd_control.pd.proxy import LwdPdProxyConfig

    config = LwdPdProxyConfig.from_file(proxy_path)
    for stage, entries in (("prefill", config.prefill), ("decode", config.decode)):
        for target in entries:
            targets[(stage, target.cloud_id, target.target_dp)] = target.url
    print("[lwd][proxy] OK %s (upstream LwdPdProxyConfig)" % proxy_path)
except Exception as exc:  # upstream import needs httpx/fastapi; fall back to JSON
    raw = json.loads(Path(proxy_path).read_text(encoding="utf-8"))
    for stage in ("prefill", "decode"):
        for target in raw.get(stage, []):
            targets[(stage, target["cloud_id"], target["target_dp"])] = target["url"]
    print("[lwd][proxy] read as plain JSON (%s: %r); upstream validation skipped"
          % (type(exc).__name__, exc))

expected = {}
for cloud in topology.clouds:
    for dp in cloud.dp:
        expected[(cloud.stage_role, cloud.id, dp.dp_idx)] = (
            dp.coord_url.rstrip("/") + "/v1/chat/completions")
check(targets == expected,
      "pd_proxy.json targets do not match the topology coord endpoints\n"
      "        got      %s\n        expected %s" % (
          sorted(targets.items()), sorted(expected.items())))

# ---- cards, parallelism and ports on the cloud host ---------------------------
cloud_tp, cloud_dp = env_int("LWD_CLOUD_TP"), env_int("LWD_CLOUD_DP")
edge_tp, edge_dp = env_int("LWD_EDGE_TP"), env_int("LWD_EDGE_DP")
prefill_devices, decode_devices = env_list("LWD_PREFILL_DEVICES"), env_list("LWD_DECODE_DEVICES")
edge_devices = env_list("LWD_EDGE_DEVICES")
if None not in (cloud_tp, cloud_dp, edge_tp, edge_dp):
    check(len(prefill_devices) == cloud_tp * cloud_dp,
          "prefill needs TP*DP=%d cards, LWD_PREFILL_DEVICES has %d"
          % (cloud_tp * cloud_dp, len(prefill_devices)))
    check(len(decode_devices) == cloud_tp * cloud_dp,
          "decode needs TP*DP=%d cards, LWD_DECODE_DEVICES has %d"
          % (cloud_tp * cloud_dp, len(decode_devices)))
    check(len(edge_devices) == edge_tp * edge_dp,
          "edge needs TP*DP=%d cards, LWD_EDGE_DEVICES has %d"
          % (edge_tp * edge_dp, len(edge_devices)))
check(not set(prefill_devices) & set(decode_devices),
      "prefill and decode cards overlap: %s" % sorted(set(prefill_devices) & set(decode_devices)))
check(len(set(prefill_devices + decode_devices)) == len(prefill_devices + decode_devices),
      "a card is listed twice in LWD_PREFILL_DEVICES / LWD_DECODE_DEVICES")

claimed = {}


def claim(port, what):
    if port is None:
        return
    if port in claimed:
        check(False, "cloud host port %d is claimed by both %s and %s" % (port, claimed[port], what))
    claimed[port] = what


for stage, api, master, kv_base in (
    ("prefill", "LWD_PREFILL_PORT", "LWD_PREFILL_MASTER_PORT", "LWD_PREFILL_KV_PORT"),
    ("decode", "LWD_DECODE_PORT", "LWD_DECODE_MASTER_PORT", "LWD_DECODE_KV_PORT"),
):
    claim(env_int(api), "%s api" % stage)
    claim(env_int(master), "%s master" % stage)
    for name in port_env[stage]:
        claim(env_int(name), "%s %s" % (stage, name))
    base = env_int(kv_base)
    if base is not None and cloud_tp is not None and cloud_dp is not None:
        for index in range(cloud_tp * cloud_dp):
            claim(base + index, "%s mooncake handshake" % stage)

# ---- UP block vs the checkpoint-derived requirement ---------------------------
resolve = runpy.run_path(policy_path)["resolve"]
model_dir = next(
    (Path(os.environ[name]) for name in ("LWD_CLOUD_MODEL", "LWD_EDGE_MODEL")
     if (Path(os.environ[name]) / "config.json").is_file()),
    None,
)
tokens = env_int("LWD_MAX_NUM_BATCHED_TOKENS")
if model_dir is None or tokens is None or host_plane is None:
    print("  note: no checkpoint config.json on this host; up_buffer_size not "
          "compared with the auto-derived requirement")
else:
    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text = raw.get("text_config", raw)

    def attr(name):
        return raw.get(name, text.get(name))

    try:
        plan = resolve(
            model_type=attr("model_type") or "",
            hidden_size=attr("hidden_size"),
            num_hash_layers=attr("num_hash_layers") or 0,
            num_experts_per_tok=attr("num_experts_per_tok") or 0,
            max_num_batched_tokens=tokens,
            explicit_up_block_mb=host_plane.up_buffer_size,
        )
    except Exception as exc:
        print("  note: UP block policy could not size %s: %r" % (model_dir, exc))
    else:
        print("  up_buffer_size=%dMiB auto-required=%dMiB (model_type=%s hidden=%s "
              "hash_layers=%s top_k=%s max_num_batched_tokens=%d)" % (
                  plan.up_block_mb, plan.auto_up_block_mb, plan.model_type,
                  attr("hidden_size"), attr("num_hash_layers") or 0,
                  attr("num_experts_per_tok") or 0, tokens))
        for warning in plan.warnings:
            print("  note: " + warning)
        check(plan.auto_up_block_mb <= plan.up_block_mb,
              "up_buffer_size %dMiB is below the %dMiB a full %d-token UP frame "
              "needs; raise it in the topology (both hosts)" % (
                  plan.up_block_mb, plan.auto_up_block_mb, tokens))

# ---- launchers ----------------------------------------------------------------
launchers = {
    "edge.sh": ('"role":"edge","instance_id":0',),
    "cloud_p.sh": ('"role":"cloud","instance_id":0', "lwd_kv_args prefill"),
    "cloud_d.sh": ('"role":"cloud","instance_id":1', "lwd_kv_args decode"),
}
for name, needles in launchers.items():
    body = (script_dir / name).read_text(encoding="utf-8")
    for needle in needles:
        check(needle in body, "%s must contain %r" % (name, needle))
    check("lwd_shared_args" in body, "%s must take the shared flags from lwd_shared_args" % name)
edge_body = (script_dir / "edge.sh").read_text(encoding="utf-8")
check("--kv-transfer-config" not in edge_body and "--speculative-config" not in edge_body,
      "edge.sh must not carry a KV connector or a speculative config")

print()
if errors:
    print("RESULT: %d CHECK(S) FAILED" % len(errors))
    sys.exit(1)
print("RESULT: ALL CHECKS PASSED")
PY
