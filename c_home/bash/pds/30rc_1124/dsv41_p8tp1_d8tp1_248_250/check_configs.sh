#!/usr/bin/env bash
# Host-neutral static validation: shell syntax, dry-run argv/environment and
# proxy endpoint mapping. It neither loads a model nor touches an NPU.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PD_PYTHON="${PD_PYTHON:-python3}"

scripts=(env.sh prefill.sh decode.sh start_proxy.sh verify_dp.sh check_configs.sh)
for script in "${scripts[@]}"; do
  bash -n "$SCRIPT_DIR/$script"
  if grep -q $'\r' "$SCRIPT_DIR/$script"; then
    printf '[check] FAIL: CRLF found in %s\n' "$script" >&2
    exit 1
  fi
done
printf '[check] bash syntax and LF line endings: PASS\n'

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
bash "$SCRIPT_DIR/prefill.sh" --dry-run >"$tmp/prefill.jsonl"
bash "$SCRIPT_DIR/decode.sh" --dry-run >"$tmp/decode.jsonl"
bash "$SCRIPT_DIR/start_proxy.sh" --dry-run >"$tmp/proxy.jsonl"

# Git Bash paths such as /tmp/... need translation when PD_PYTHON is a native
# Windows interpreter. On Linux cygpath is absent and tmp_python stays unchanged.
tmp_python=$tmp
if command -v cygpath >/dev/null 2>&1; then
  tmp_python=$(cygpath -w "$tmp")
fi
"$PD_PYTHON" - "$tmp_python" <<'PY'
import json
import os
import pathlib
import sys

root = pathlib.Path(sys.argv[1])


def expected(name, default):
    return os.environ.get(name, default)


def load(name, count):
    lines = (root / (name + ".jsonl")).read_text(encoding="utf-8").splitlines()
    assert len(lines) == count, (name, "record count", len(lines), count)
    records = [json.loads(line) for line in lines]
    for index, record in enumerate(records):
        expected_label = "proxy" if name == "proxy" else name + "-rank" + str(index)
        assert record["label"] == expected_label
    return records


def flag(argv, name):
    return argv[argv.index(name) + 1]


def has(argv, name):
    return name in argv


def many(argv, name):
    start = argv.index(name) + 1
    end = start
    while end < len(argv) and not argv[end].startswith("--"):
        end += 1
    return argv[start:end]


p_host = expected("PD_PREFILL_HOST", "76.76.26.248")
d_host = expected("PD_DECODE_HOST", "76.76.26.250")
p_port = int(expected("PD_PREFILL_PORT_BASE", "7100"))
d_port = int(expected("PD_DECODE_PORT_BASE", "7100"))
p_rpc = expected("PD_PREFILL_DP_RPC_PORT", "12321")
d_rpc = expected("PD_DECODE_DP_RPC_PORT", "12321")
p_kv = int(expected("PD_PREFILL_KV_PORT_BASE", "28010"))
d_kv = int(expected("PD_DECODE_KV_PORT_BASE", "29010"))
proxy_port = expected("PD_PROXY_PORT", "9060")
offset = int(expected("PD_DEVICE_OFFSET", "0"))
dspark_enabled = expected("PD_ENABLE_DSPARK", "1") == "1"
p_nic = expected("PD_PREFILL_NIC", expected("PD_NIC_NAME", "enp145s0f0"))
d_nic = expected("PD_DECODE_NIC", expected("PD_NIC_NAME", "enp145s0f0"))
assert p_kv >= 28000 and d_kv >= 28000, "eight-NPU KV bases must be >= 28000"

prefill = load("prefill", 8)
decode = load("decode", 8)
proxy = load("proxy", 1)[0]
kv_shapes = []

for role, records, host, port, rpc, kv_base, kv_role, nic in (
    ("prefill", prefill, p_host, p_port, p_rpc, p_kv, "kv_producer", p_nic),
    ("decode", decode, d_host, d_port, d_rpc, d_kv, "kv_consumer", d_nic),
):
    for rank, record in enumerate(records):
        argv = record["command"]
        env = record["environment"]
        assert flag(argv, "--host") == host
        assert flag(argv, "--port") == str(port + rank)
        assert flag(argv, "--data-parallel-size") == "8"
        assert flag(argv, "--data-parallel-size-local") == "1"
        assert flag(argv, "--data-parallel-rank") == str(rank)
        assert flag(argv, "--data-parallel-address") == host
        assert flag(argv, "--data-parallel-rpc-port") == rpc
        assert flag(argv, "--tensor-parallel-size") == "1"
        assert has(argv, "--enable-expert-parallel")
        assert flag(argv, "--served-model-name") == expected("PD_SERVED_MODEL_NAME", "dsv41")
        assert flag(argv, "--max-model-len") == expected("PD_MAX_MODEL_LEN", "1048576")
        assert flag(argv, "--block-size") == expected("PD_BLOCK_SIZE", "128")
        assert flag(argv, "--quantization") == "deepseek_v4_fp8"
        assert flag(argv, "--tokenizer-mode") == "deepseek_v41"
        assert flag(argv, "--tool-call-parser") == "deepseek_v41"
        assert flag(argv, "--reasoning-parser") == "deepseek_v41"
        assert has(argv, "--enable-auto-tool-choice")
        assert has(argv, "--trust-remote-code")
        assert has(argv, "--enable-prefix-caching")
        assert not has(argv, "--no-enable-prefix-caching")
        assert not has(argv, "--swa-bounded-replay")
        assert not has(argv, "--no-swa-bounded-replay")
        assert not any("lwd_config" in arg for arg in argv)
        assert env["ASCEND_RT_VISIBLE_DEVICES"] == str(offset + rank)
        assert env["VLLM_HOST_IP"] == host
        assert env["HCCL_IF_IP"] == host
        assert env["GLOO_SOCKET_IFNAME"] == (nic or "<auto-detect-on-host>")
        assert env["TP_SOCKET_IFNAME"] == (nic or "<auto-detect-on-host>")
        assert env["HCCL_SOCKET_IFNAME"] == (nic or "<auto-detect-on-host>")
        assert env["VLLM_USE_V2_MODEL_RUNNER"] == "1"
        assert env["HCCL_OP_EXPANSION_MODE"] == "CCU_SCHED"
        assert env["HCCL_CONNECT_TIMEOUT"] == "1200"
        assert env["HCCL_EXEC_TIMEOUT"] == "2040"
        assert env["HCCL_INTRA_ROCE_ENABLE"] is None
        assert env["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] == "3000"
        assert env["OMP_PROC_BIND"] == "false"
        assert env["OMP_NUM_THREADS"] == "10"
        assert json.loads(env["ASCEND_LOCAL_COMM_RES"]) == {"version": "1.3"}
        expected_global = expected("PD_ASCEND_GLOBAL_RESOURCE_CONFIG", "")
        if expected_global:
            assert env["ASCEND_GLOBAL_RESOURCE_CONFIG"] == expected_global
            json.loads(expected_global)
        else:
            assert env["ASCEND_GLOBAL_RESOURCE_CONFIG"] is None

        kv = json.loads(flag(argv, "--kv-transfer-config"))
        assert set(kv) == {"kv_connector", "kv_role", "kv_port", "kv_connector_extra_config"}
        assert kv["kv_connector"] == "MooncakeHybridConnector"
        assert kv["kv_role"] == kv_role
        assert kv["kv_port"] == kv_base
        extra = kv["kv_connector_extra_config"]
        assert extra == {
            "prefill": {"dp_size": 8, "tp_size": 1},
            "decode": {"dp_size": 8, "tp_size": 1},
        }
        kv_shapes.append(extra)
        engram = json.loads(flag(argv, "--engram-config"))
        assert engram == {"cpu_offload": True, "dp_shared_memory": True}
        if dspark_enabled:
            spec = json.loads(flag(argv, "--speculative-config"))
            assert spec == {
                "method": "dspark",
                "num_speculative_tokens": int(expected("PD_NUM_SPECULATIVE_TOKENS", "5")),
                "enforce_eager": role == "prefill",
            }
        else:
            assert not has(argv, "--speculative-config")

        additional = json.loads(flag(argv, "--additional-config"))
        assert additional["enable_cpu_binding"] is True
        assert additional["multistream_overlap_shared_expert"] is True
        assert additional["multistream_dsv4_dsa_overlap"] is True
        if role == "prefill":
            assert flag(argv, "--max-num-batched-tokens") == expected("PD_PREFILL_MAX_NUM_BATCHED_TOKENS", "4096")
            assert flag(argv, "--max-num-seqs") == expected("PD_PREFILL_MAX_NUM_SEQS", "16")
            assert flag(argv, "--gpu-memory-utilization") == expected("PD_PREFILL_GPU_MEM_UTIL", "0.90")
            assert has(argv, "--enforce-eager")
            assert not has(argv, "--compilation-config")
            assert additional == {
                "enable_cpu_binding": True,
                "multistream_engram_overlap": False,
                "multistream_overlap_shared_expert": True,
                "multistream_dsv4_dsa_overlap": True,
            }
            assert env["HCCL_BUFFSIZE"] == "1024"
        else:
            assert flag(argv, "--max-num-batched-tokens") == expected("PD_DECODE_MAX_NUM_BATCHED_TOKENS", "1024")
            assert flag(argv, "--max-num-seqs") == expected("PD_DECODE_MAX_NUM_SEQS", "64")
            assert flag(argv, "--gpu-memory-utilization") == expected("PD_DECODE_GPU_MEM_UTIL", "0.92")
            assert not has(argv, "--enforce-eager")
            assert json.loads(flag(argv, "--compilation-config")) == {"cudagraph_mode": "FULL_DECODE_ONLY"}
            assert additional == {
                "enable_cpu_binding": True,
                "multistream_engram_overlap": True,
                "multistream_overlap_shared_expert": True,
                "multistream_dsv4_dsa_overlap": True,
                "combine_quant_mode": 4,
                "scheduler_config": {"recompute_scheduler_enable": True},
            }
            assert env["HCCL_BUFFSIZE"] == "1600"

assert all(shape == kv_shapes[0] for shape in kv_shapes), "P/D KV topology drift"
argv = proxy["command"]
assert argv[1].endswith("examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py")
assert flag(argv, "--host") == "0.0.0.0"
assert flag(argv, "--port") == proxy_port
assert many(argv, "--prefiller-hosts") == [p_host] * 8
assert many(argv, "--prefiller-ports") == [str(p_port + rank) for rank in range(8)]
assert many(argv, "--decoder-hosts") == [d_host] * 8
assert many(argv, "--decoder-ports") == [str(d_port + rank) for rank in range(8)]
print("[check] 8 Prefill + 8 Decode dry-run commands: PASS")
print("[check] native 950DT environment, JSON and KV topology: PASS")
print("[check] proxy endpoint mapping (8P + 8D): PASS")
print("[check] ALL CHECKS PASSED")
PY
