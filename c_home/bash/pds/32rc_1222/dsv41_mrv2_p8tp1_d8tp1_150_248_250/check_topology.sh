#!/usr/bin/env bash
# Static validation: shell syntax, dry-run records, and the PD contract of
# every role. No model load, no NPU, no service start.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LWD_PYTHON="${LWD_PYTHON:-python3}"
set --
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

scripts=(env.sh edge.sh cloud_p.sh cloud_d.sh start_proxy.sh verify_dp.sh check_topology.sh)
for script in "${scripts[@]}"; do
  bash -n "$SCRIPT_DIR/$script"
  if grep -q $'\r' "$SCRIPT_DIR/$script"; then
    printf '[lwd][check] FAIL: CRLF found in %s\n' "$script" >&2
    exit 1
  fi
done
printf '[lwd][check] bash syntax and LF line endings: PASS\n'

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
bash "$SCRIPT_DIR/edge.sh" --dry-run >"$tmp/edge.jsonl"
bash "$SCRIPT_DIR/cloud_p.sh" --dry-run >"$tmp/prefill.jsonl"
bash "$SCRIPT_DIR/cloud_d.sh" --dry-run >"$tmp/decode.jsonl"
bash "$SCRIPT_DIR/start_proxy.sh" --dry-run >"$tmp/proxy.jsonl"

tmp_python=$tmp
if command -v cygpath >/dev/null 2>&1; then
  tmp_python=$(cygpath -w "$tmp")
fi
"$LWD_PYTHON" - "$tmp_python" "$LWD_TOPOLOGY" "$SCRIPT_DIR/pd_proxy.json" <<'PY'
import json
import os
import pathlib
import sys

import yaml

root = pathlib.Path(sys.argv[1])
topology_path = pathlib.Path(sys.argv[2])
proxy_path = pathlib.Path(sys.argv[3])
errors = []


def check(ok, message):
    if not ok:
        errors.append(message)
        print("  ERROR: " + message)


def load(name, count):
    lines = (root / (name + ".jsonl")).read_text(encoding="utf-8").splitlines()
    check(len(lines) == count, f"{name}: expected {count} dry-run records, got {len(lines)}")
    return [json.loads(line) for line in lines]


def flag(argv, name):
    return argv[argv.index(name) + 1]


def has(argv, name):
    return name in argv


def json_flag(argv, name):
    return json.loads(flag(argv, name))


edge = load("edge", 1)[0]
prefill = load("prefill", 8)
decode = load("decode", 8)
proxy = load("proxy", 1)[0]

raw = yaml.safe_load(topology_path.read_text(encoding="utf-8"))
dep = raw["deployment"]
host = dep["data_plane_host"]
check(dep["scene"] == "lwd_cluster", "topology scene must be lwd_cluster")
check(dep["data_plane_comm"] == "host", "LWD PD requires the host data plane")
check(host["deployment"] == "in_process", "expected in_process host transport")
check(host["up_buffer_size"] == 192, "up_buffer_size must be 192 MiB")
check(host["down_buffer_size"] == 32, "down_buffer_size must be 32 MiB")
check(dep["pd"]["enabled"] is True, "PD must be enabled")
check(dep["pd"]["decode_tail_token_id"] is True, "V2 Engram requires decode_tail_token_id=true")
check(len(raw["edges"]) == 1 and len(raw["clouds"]) == 2, "expected one edge and two clouds")

schema = pathlib.Path(os.environ.get("CODEBASE_DIR", "/vllm-workspace")) / "vllm/vllm/config/lwd/topology.py"
if schema.is_file():
    try:
        import runpy

        topology = runpy.run_path(str(schema))["LwdTopology"].from_file(str(topology_path))
        print(f"[lwd][topology] upstream schema PASS digest={topology.digest}")
    except Exception as exc:
        print(f"[lwd][topology] WARNING: upstream schema validation unavailable: {exc}")

expected_targets = {}
for cloud in raw["clouds"]:
    for dp in cloud["dp"]:
        expected_targets[(cloud["stage_role"], cloud["id"], dp["dp_idx"])] = (
            f"http://{dp['addr']}:{dp['coord_port']}/v1/chat/completions"
        )
actual_targets = {}
for role in ("prefill", "decode"):
    for target in json.loads(proxy_path.read_text(encoding="utf-8"))[role]:
        actual_targets[(role, target["cloud_id"], target["target_dp"])] = target["url"]
check(actual_targets == expected_targets, "pd_proxy.json targets differ from topology coord ports")

kv_shape = {"prefill": {"dp_size": 8, "tp_size": 1}, "decode": {"dp_size": 8, "tp_size": 1}}
for role, records, host_ip, instance_id, kv_role, kv_base, master in (
    ("prefill", prefill, "76.76.26.248", 0, "kv_producer", 28010, "29525"),
    ("decode", decode, "76.76.26.250", 1, "kv_consumer", 29010, "29526"),
):
    for rank, record in enumerate(records):
        argv = record["command"]
        env = record["environment"]
        check(flag(argv, "--host") == "127.0.0.1", f"{role} rank{rank}: API must be loopback-only")
        check(flag(argv, "--port") == str(7100 + rank), f"{role} rank{rank}: API port mismatch")
        check(flag(argv, "--master-addr") == host_ip, f"{role} rank{rank}: master address mismatch")
        check(flag(argv, "--master-port") == master, f"{role} rank{rank}: master port mismatch")
        check(flag(argv, "--data-parallel-size") == "8", f"{role} rank{rank}: DP must be 8")
        check(flag(argv, "--data-parallel-size-local") == "1", f"{role} rank{rank}: local DP must be 1")
        check(flag(argv, "--data-parallel-rank") == str(rank), f"{role} rank{rank}: rank mismatch")
        check(flag(argv, "--data-parallel-address") == host_ip, f"{role} rank{rank}: DP address mismatch")
        check(flag(argv, "--tensor-parallel-size") == "1", f"{role} rank{rank}: TP must be 1")
        check(has(argv, "--enable-expert-parallel"), f"{role} rank{rank}: EP must be enabled")
        check(flag(argv, "--quantization") == "deepseek_v4_fp8", f"{role} rank{rank}: quantization mismatch")
        check(has(argv, "--enable-prefix-caching"), f"{role} rank{rank}: prefix caching must be enabled")
        check(not has(argv, "--speculative-config"), f"{role} rank{rank}: speculation must be absent")
        check(env["ASCEND_RT_VISIBLE_DEVICES"] == str(rank), f"{role} rank{rank}: NPU mapping mismatch")
        check(env["VLLM_USE_V2_MODEL_RUNNER"] == "1", f"{role} rank{rank}: the cloud must use V2")
        check(env["HCCL_IF_IP"] is None, f"{role} rank{rank}: HCCL_IF_IP must stay unset on enp145s0f0")
        check(env["HCCL_SOCKET_IFNAME"] == "enp145s0f0", f"{role} rank{rank}: RoCE NIC mismatch")
        check(env["UCX_IB_GID_INDEX"] == "0", f"{role} rank{rank}: UCX GID must be 0")
        check(env["HCCL_INTRA_ROCE_ENABLE"] is None, f"{role} rank{rank}: unsupported 950DT HCCL override")
        check(json.loads(env["ASCEND_LOCAL_COMM_RES"]) == {"version": "1.3"}, f"{role} rank{rank}: UB config mismatch")
        lwd = json_flag(argv, "--additional-config")["lwd_config"]
        check(lwd["role"] == "cloud" and lwd["instance_id"] == instance_id, f"{role} rank{rank}: LWD role mismatch")
        kv = json_flag(argv, "--kv-transfer-config")
        check(kv["kv_connector"] == "MooncakeConnectorV2", f"{role} rank{rank}: connector must be V2")
        check(kv["kv_role"] == kv_role, f"{role} rank{rank}: KV role mismatch")
        check(kv["kv_port"] == kv_base, f"{role} rank{rank}: KV base mismatch")
        check(kv["kv_connector_extra_config"] == kv_shape, f"{role} rank{rank}: P/D KV shape mismatch")
        if role == "prefill":
            check(flag(argv, "--max-num-batched-tokens") == "4096", "Prefill token budget mismatch")
            check(flag(argv, "--max-num-seqs") == "16", "Prefill seq budget mismatch")
            check(flag(argv, "--gpu-memory-utilization") == "0.90", "Prefill memory mismatch")
            check(has(argv, "--enforce-eager"), "Prefill must be eager")
            check(env["HCCL_BUFFSIZE"] == "1024", "Prefill HCCL buffer mismatch")
        else:
            check(flag(argv, "--max-num-batched-tokens") == "1024", "Decode token budget mismatch")
            check(flag(argv, "--max-num-seqs") == "64", "Decode seq budget mismatch")
            check(flag(argv, "--gpu-memory-utilization") == "0.92", "Decode memory mismatch")
            check(json_flag(argv, "--compilation-config") == {"cudagraph_mode": "FULL_DECODE_ONLY"}, "Decode graph mode mismatch")
            check(env["HCCL_BUFFSIZE"] == "1600", "Decode HCCL buffer mismatch")

argv = edge["command"]
env = edge["environment"]
check(flag(argv, "--host") == "0.0.0.0", "edge must bind the public API")
check(flag(argv, "--port") == "9060", "edge public port must be 9060")
check(flag(argv, "--data-parallel-size") == "1", "edge DP must be 1")
check(flag(argv, "--tensor-parallel-size") == "1", "edge TP must be 1")
check(flag(argv, "--quantization") == "deepseek_v4_fp8", "edge quantization mismatch")
check(not has(argv, "--kv-transfer-config"), "edge must not carry a KV connector")
check(not has(argv, "--speculative-config"), "edge must not carry speculation")
check(env["VLLM_USE_V2_MODEL_RUNNER"] == "1", "the PD handshake requires a V2 edge")
check(env["ASCEND_RT_VISIBLE_DEVICES"] == "1", "edge must use NPU 1")
check(env["HCCL_IF_IP"] == "76.76.26.150", "edge HCCL_IF_IP must match its service NIC")
check(env["HCCL_SOCKET_IFNAME"] == "enp125s0f0", "edge RoCE NIC must be enp125s0f0")
check(env["UCX_NET_DEVICES"] == "rocep125s0f0:1,enp125s0f0", "edge UCX devices must match its only rc_verbs HCA")
expected_edge_gid = os.environ.get("LWD_EDGE_UCX_GID_INDEX", "")
check(
    env["UCX_IB_GID_INDEX"] == (expected_edge_gid or None),
    "edge UCX GID must match LWD_EDGE_UCX_GID_INDEX (empty keeps it automatic)",
)

argv = proxy["command"]
check(argv[1] == "-m" and argv[2] == "vllm.v1.lwd_control.pd.proxy", "must use the LWD control-plane proxy")
check(pathlib.Path(flag(argv, "--topology")).resolve() == topology_path.resolve(), "proxy must receive the same topology as the engines")
check(pathlib.Path(flag(argv, "--config")).resolve() == proxy_path.resolve(), "proxy must receive the package proxy config")
check(flag(argv, "--host") == "76.76.26.248", "proxy host mismatch")
check(flag(argv, "--port") == "8650", "proxy port mismatch")

print()
if errors:
    print(f"RESULT: {len(errors)} CHECK(S) FAILED")
    sys.exit(1)
print("[lwd][check] 1 edge + 8 Prefill + 8 Decode + 1 Proxy dry-run records: PASS")
print("[lwd][check] V2 on every role, connector V2, tail IDs, UB, KV shape and proxy targets: PASS")
print("RESULT: ALL CHECKS PASSED")
PY
