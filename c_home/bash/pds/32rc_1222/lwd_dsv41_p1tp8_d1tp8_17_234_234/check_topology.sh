#!/usr/bin/env bash
# Static check of this package before any NPU is occupied: shell syntax, line
# endings, the four --dry-run command lines and the two configuration files.
# It starts nothing and loads no model.
#
#   bash check_topology.sh
#
# The assertions are written for the default constants of env.sh; after
# overriding one of them, read the --dry-run output instead of this check.
# The topology is validated with the upstream schema
# (vllm/vllm/config/lwd/topology.py, which needs PyYAML and pydantic) when the
# checkout named by CODEBASE_DIR is present; otherwise the structural
# assertions are all this check does, and it says so.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
set --
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

scripts=(env.sh edge.sh cloud_p.sh cloud_d.sh start_proxy.sh verify_dp.sh check_topology.sh)
for script in "${scripts[@]}"; do
  bash -n "$SCRIPT_DIR/$script"
  # Count the carriage returns instead of matching them: tr reads the two
  # characters \r itself, so no shell has to put a CR into an argument.
  cr=$(tr -cd '\r' <"$SCRIPT_DIR/$script" | wc -c)
  if ((cr > 0)); then
    printf '[lwd][check] FAIL: %s carriage return(s) found in %s\n' "$cr" "$script" >&2
    exit 1
  fi
done
printf '[lwd][check] bash syntax and LF line endings: PASS\n'

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
bash "$SCRIPT_DIR/edge.sh" --dry-run >"$tmp/edge.json"
bash "$SCRIPT_DIR/cloud_p.sh" --dry-run >"$tmp/prefill.json"
bash "$SCRIPT_DIR/cloud_d.sh" --dry-run >"$tmp/decode.json"
bash "$SCRIPT_DIR/start_proxy.sh" --dry-run >"$tmp/proxy.json"

tmp_python=$tmp
if command -v cygpath >/dev/null 2>&1; then
  tmp_python=$(cygpath -w "$tmp")
fi
"$LWD_PYTHON" - "$tmp_python" "$LWD_TOPOLOGY" "$LWD_PROXY_CONFIG" "$LWD_HOST_BACKEND" <<'PY'
import json
import os
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
topology_path = pathlib.Path(sys.argv[2])
proxy_path = pathlib.Path(sys.argv[3])
backend = sys.argv[4]
errors = []


def check(ok, message):
    if not ok:
        errors.append(message)
        print("  ERROR: " + message)


def load(name):
    return json.loads((root / (name + ".json")).read_text(encoding="utf-8"))


def flag(argv, name):
    if name not in argv:
        check(False, f"missing {name}")
        return ""
    return argv[argv.index(name) + 1]


def has(argv, name):
    return name in argv


def json_flag(argv, name):
    value = flag(argv, name)
    try:
        return json.loads(value)
    except ValueError:
        check(False, f"{name}: not valid JSON")
        return None


def kv_shape(argv):
    prefix = "--kv-transfer-config.kv_connector_extra_config."
    return {
        stage: {key: flag(argv, prefix + stage + "." + key) for key in ("dp_size", "tp_size")}
        for stage in ("prefill", "decode")
    }


edge = load("edge")
prefill = load("prefill")
decode = load("decode")
proxy = load("proxy")
spec = {"method": "dspark", "num_speculative_tokens": 5}
engram = {"cpu_offload": True}
shape = {"prefill": {"dp_size": "1", "tp_size": "8"}, "decode": {"dp_size": "1", "tp_size": "8"}}

# --- the two cloud engines ---------------------------------------------------
for role, record, devices, api_port, kv_role, kv_port, instance_id in (
    ("prefill", prefill, "0,1,2,3,4,5,6,7", "7100", "kv_producer", "30000", "0"),
    ("decode", decode, "8,9,10,11,12,13,14,15", "7101", "kv_consumer", "30100", "1"),
):
    argv, env = record["command"], record["environment"]
    check(env["ASCEND_RT_VISIBLE_DEVICES"] == devices, f"{role}: NPU mapping must be {devices}")
    check(env["VLLM_USE_V2_MODEL_RUNNER"] == "1", f"{role}: model runner must be V2")
    check(
        env["VLLM_ASCEND_LWD_DISABLE_DOWN"] == "0"
        and env["VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE"] == "0",
        f"{role}: PD needs the real DOWN frames and the edge reconstruction",
    )
    check(
        env["HCCL_BUFFSIZE"] == "1024" and env["HCCL_OP_EXPANSION_MODE"] == "AIV",
        f"{role}: recipe HCCL settings",
    )
    check(
        flag(argv, "--host") == "127.0.0.1" and flag(argv, "--port") == api_port,
        f"{role}: API endpoint",
    )
    check(flag(argv, "--master-addr") == "76.76.26.234", f"{role}: master address")
    check(
        flag(argv, "--data-parallel-size") == "1" and flag(argv, "--tensor-parallel-size") == "8",
        f"{role}: parallelism must be 1 DP x 8 TP",
    )
    check(has(argv, "--enable-expert-parallel"), f"{role}: expert parallelism")
    check(flag(argv, "--quantization") == "ascend", f"{role}: W4A8 quantization")
    check(flag(argv, "--max-model-len") == "150000", f"{role}: max model length")
    check(
        flag(argv, "--max-num-batched-tokens") == "8192" and flag(argv, "--max-num-seqs") == "32",
        f"{role}: scheduler limits",
    )
    check(flag(argv, "--gpu-memory-utilization") == "0.9", f"{role}: memory utilization")
    check(json_flag(argv, "--speculative-config") == spec, f"{role}: DSpark with five draft tokens")
    check(json_flag(argv, "--engram-config") == engram, f"{role}: Engram config")
    check(has(argv, "--no-swa-bounded-replay"), f"{role}: SWA bounded replay must be off")
    check(flag(argv, "--additional-config.enable_fused_mc2") == "0", f"{role}: fused MC2 must be off")
    check(
        flag(argv, "--additional-config.enable_shared_expert_dp") == "false",
        f"{role}: shared-expert DP must be off",
    )
    check(
        flag(argv, "--additional-config.lwd_config.role") == "cloud"
        and flag(argv, "--additional-config.lwd_config.instance_id") == instance_id
        and pathlib.Path(flag(argv, "--additional-config.lwd_config.path")).resolve()
        == topology_path.resolve(),
        f"{role}: LWD identity and topology path",
    )
    check(flag(argv, "--kv-transfer-config.kv_connector") == "MooncakeConnectorV2", f"{role}: KV connector")
    check(flag(argv, "--kv-transfer-config.kv_role") == kv_role, f"{role}: KV role")
    check(flag(argv, "--kv-transfer-config.kv_port") == kv_port, f"{role}: KV port base")
    check(kv_shape(argv) == shape, f"{role}: P/D KV shape must be {shape}")
    if role == "prefill":
        check(
            has(argv, "--enforce-eager") and has(argv, "--enable-prefix-caching"),
            "prefill: eager with prefix caching",
        )
        check(not has(argv, "--compilation-config"), "prefill: no ACL graph")
    else:
        check(
            json_flag(argv, "--compilation-config") == {"cudagraph_mode": "FULL_DECODE_ONLY"}
            and has(argv, "--async-scheduling")
            and has(argv, "--no-enable-prefix-caching"),
            "decode: FULL_DECODE_ONLY, asynchronous scheduling, no prefix caching",
        )
        check(
            json_flag(argv, "--additional-config.ascend_compilation_config")
            == {"enable_npugraph_ex": True, "enable_static_kernel": False},
            "decode: enhanced ACL Graph",
        )

# --- the edge ----------------------------------------------------------------
argv, env = edge["command"], edge["environment"]
check(env["ASCEND_RT_VISIBLE_DEVICES"] == "7", "edge: NPU mapping must be 7")
check(env["VLLM_USE_V2_MODEL_RUNNER"] == "1", "edge: model runner must be V2")
check(
    env["VLLM_ASCEND_LWD_DISABLE_DOWN"] == "0" and env["VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE"] == "0",
    "edge: PD needs the real DOWN frames and the edge reconstruction",
)
check(flag(argv, "--host") == "76.76.26.17" and flag(argv, "--port") == "9060", "edge: public API endpoint")
check(
    flag(argv, "--data-parallel-size") == "1" and flag(argv, "--tensor-parallel-size") == "1",
    "edge: parallelism must be TP=1 DP=1",
)
check(flag(argv, "--quantization") == "ascend", "edge: W4A8 quantization")
check(flag(argv, "--max-model-len") == "150000", "edge: max model length")
check(
    flag(argv, "--max-num-batched-tokens") == "8192" and flag(argv, "--max-num-seqs") == "32",
    "edge: scheduler limits",
)
check(not has(argv, "--kv-transfer-config.kv_connector"), "edge: no KV connector")
check(not has(argv, "--speculative-config"), "edge: no speculative config")
check(not has(argv, "--engram-config"), "edge: no Engram config")
check(
    flag(argv, "--additional-config.lwd_config.role") == "edge"
    and flag(argv, "--additional-config.lwd_config.instance_id") == "0"
    and pathlib.Path(flag(argv, "--additional-config.lwd_config.path")).resolve()
    == topology_path.resolve(),
    "edge: LWD identity and topology path",
)

# --- the proxy ---------------------------------------------------------------
argv = proxy["command"]
check(
    argv[1:3] == ["-m", "vllm.v1.lwd_control.pd.proxy"],
    "proxy: must be the LWD control-plane proxy",
)
check(
    pathlib.Path(flag(argv, "--config")).resolve() == proxy_path.resolve()
    and pathlib.Path(flag(argv, "--topology")).resolve() == topology_path.resolve(),
    "proxy: must receive the package's routes and topology",
)
check(flag(argv, "--host") == "76.76.26.234" and flag(argv, "--port") == "8650", "proxy: endpoint")

# --- the topology and the routes ---------------------------------------------
schema = pathlib.Path(os.environ.get("CODEBASE_DIR", "/vllm-workspace")) / "vllm/vllm/config/lwd/topology.py"
if not schema.is_file():
    print("[lwd][check] WARNING: upstream topology schema not found under CODEBASE_DIR; structural checks only")
else:
    try:
        import runpy

        schema_module = runpy.run_path(str(schema))
    except Exception as exc:
        print(f"[lwd][check] WARNING: upstream topology schema unavailable: {exc}")
    else:
        try:
            topology = schema_module["LwdTopology"].from_file(str(topology_path))
        except Exception as exc:
            print(f"[lwd][check] FAIL: upstream topology schema rejected {topology_path.name}: {exc}")
            sys.exit(1)
        host_plane = topology.deployment.data_plane_host
        limits = topology.deployment.pd
        print(f"[lwd][check] upstream topology schema: PASS digest={topology.digest}")
        check(limits.enabled, "topology: PD must be enabled")
        check(host_plane.backend == backend, f"topology: backend must equal LWD_HOST_BACKEND ({backend})")
        check(host_plane.deployment == "in_process", "topology: host transport must be in_process")
        check(host_plane.up_buffer_size is not None, "topology: PD needs an explicit up_buffer_size")
        check(limits.decode_tail_token_id, "topology: a V2 Engram decode cloud needs decode_tail_token_id")
        edge_coordination = topology.instance("edge", 0).coordination
        check(
            edge_coordination.pd_proxy_url == "http://76.76.26.234:8650/v1/chat/completions",
            "topology: pd_proxy_url must be the proxy endpoint",
        )
        check(
            edge_coordination.tenant_key_file == "/vllm-workspace/lwd_tenant.key",
            "topology: tenant_key_file must be the key edge.sh checks",
        )
        expected = {
            (cloud.stage_role, cloud.id, dp.dp_idx): dp.coord_url.rstrip("/") + "/v1/chat/completions"
            for cloud in topology.clouds
            for dp in cloud.dp
        }
        routes = json.loads(proxy_path.read_text(encoding="utf-8"))
        actual = {
            (stage, item["cloud_id"], item["target_dp"]): item["url"].rstrip("/")
            for stage in ("prefill", "decode")
            for item in routes[stage]
        }
        check(actual == expected, "pd_proxy.json: targets differ from the topology coord ports")
        check(
            routes.get("max_attempts") == limits.cloud_attempt_capacity,
            "pd_proxy.json: max_attempts differs from cloud_attempt_capacity",
        )

print()
if errors:
    print(f"RESULT: {len(errors)} CHECK(S) FAILED")
    sys.exit(1)
print("[lwd][check] 1 edge + 1 Prefill + 1 Decode + 1 Proxy dry-run records: PASS")
print("[lwd][check] V2 on every role, MooncakeConnectorV2, tail ids, KV shape: PASS")
print("RESULT: ALL CHECKS PASSED")
PY
