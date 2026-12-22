#!/usr/bin/env bash
# Host-neutral static validation: shell syntax, dry-run argv/environment and
# proxy endpoint mapping. It neither loads a model nor touches an NPU.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Exported so the dry runs below resolve the same interpreter as this script.
export PD_PYTHON="${PD_PYTHON:-python3}"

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
# Git Bash rewrites POSIX-looking arguments and variables of a native Windows
# child into Windows paths; keep them verbatim so a dry run resolves exactly
# what it would on the Linux hosts. Both variables are ignored on Linux.
export MSYS_NO_PATHCONV=1 MSYS2_ENV_CONV_EXCL='*'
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


def compact(value):
    return json.dumps(value, separators=(",", ":"))


def first_difference(got, want):
    for index in range(max(len(got), len(want))):
        left = got[index] if index < len(got) else "<end>"
        right = want[index] if index < len(want) else "<end>"
        if left != right:
            return "argv[%d] is %r, expected %r" % (index, left, right)
    return "argv differs"


def load(name, count):
    lines = (root / (name + ".jsonl")).read_text(encoding="utf-8").splitlines()
    assert len(lines) == count, (name, "record count", len(lines), count)
    records = [json.loads(line) for line in lines]
    for index, record in enumerate(records):
        expected_label = "proxy" if name == "proxy" else name + "-rank" + str(index)
        assert record["label"] == expected_label, (name, "label", record["label"])
    return records


python = expected("PD_PYTHON", "python3")
codebase = expected("CODEBASE_DIR", "/vllm-workspace")
proxy_script = expected(
    "PD_PROXY_SCRIPT",
    codebase + "/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py",
)
p_host = expected("PD_PREFILL_HOST", "76.76.26.248")
d_host = expected("PD_DECODE_HOST", "76.76.26.250")
proxy_host = expected("PD_PROXY_HOST", "76.76.26.248")
p_nic = expected("PD_PREFILL_NIC", "enp145s0f0")
d_nic = expected("PD_DECODE_NIC", "enp145s0f0")
p_model = expected("PD_PREFILL_MODEL", "/weight/DeepSeek-V4.1-Flash-1214")
d_model = expected("PD_DECODE_MODEL", "/weight/DeepSeek-V4.1-Flash-1214")
served = expected("PD_SERVED_MODEL_NAME", "dsv41")
max_model_len = expected("PD_MAX_MODEL_LEN", "1048576")
block_size = expected("PD_BLOCK_SIZE", "128")
spec_tokens = int(expected("PD_NUM_SPECULATIVE_TOKENS", "5"))
p_dp = int(expected("PD_PREFILL_DP_SIZE", "8"))
p_tp = int(expected("PD_PREFILL_TP_SIZE", "1"))
d_dp = int(expected("PD_DECODE_DP_SIZE", "8"))
d_tp = int(expected("PD_DECODE_TP_SIZE", "1"))
offset = int(expected("PD_DEVICE_OFFSET", "0"))
p_port = int(expected("PD_PREFILL_PORT_BASE", "7100"))
d_port = int(expected("PD_DECODE_PORT_BASE", "7100"))
p_rpc = expected("PD_PREFILL_DP_RPC_PORT", "12321")
d_rpc = expected("PD_DECODE_DP_RPC_PORT", "12321")
p_kv = int(expected("PD_PREFILL_KV_PORT_BASE", "28010"))
d_kv = int(expected("PD_DECODE_KV_PORT_BASE", "29010"))
proxy_port = expected("PD_PROXY_PORT", "9060")

# On an eight-NPU node AscendDirectTransport randomly uses 20000-27999.
assert p_kv >= 28000 and d_kv >= 28000, "eight-NPU KV bases must be >= 28000"

# The recipe's JSON flags, rebuilt from the same constants the scripts read.
ENGRAM = '{"cpu_offload":true,"dp_shared_memory":true}'
COMPILATION = '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
P_ADDITIONAL = compact({
    "enable_cpu_binding": True,
    "multistream_engram_overlap": False,
    "multistream_overlap_shared_expert": True,
    "multistream_dsv4_dsa_overlap": True,
})
D_ADDITIONAL = compact({
    "enable_cpu_binding": True,
    "multistream_engram_overlap": True,
    "multistream_overlap_shared_expert": True,
    "multistream_dsv4_dsa_overlap": True,
    "combine_quant_mode": 4,
    "scheduler_config": {"recompute_scheduler_enable": True},
})


def kv_config(role, port_base):
    return compact({
        "kv_connector": "MooncakeHybridConnector",
        "kv_role": role,
        "kv_port": port_base,
        "kv_connector_extra_config": {
            "prefill": {"dp_size": p_dp, "tp_size": p_tp},
            "decode": {"dp_size": d_dp, "tp_size": d_tp},
        },
    })


def engine_argv(role, rank):
    if role == "prefill":
        return [
            python, "-m", "vllm.entrypoints.cli.main", "serve", p_model,
            "--host", p_host,
            "--port", str(p_port + rank),
            "--served-model-name", served,
            "--data-parallel-size", str(p_dp),
            "--data-parallel-size-local", "1",
            "--data-parallel-rank", str(rank),
            "--data-parallel-address", p_host,
            "--data-parallel-rpc-port", p_rpc,
            "--tensor-parallel-size", str(p_tp),
            "--enable-expert-parallel",
            "--max-model-len", max_model_len,
            "--max-num-batched-tokens", expected("PD_PREFILL_MAX_NUM_BATCHED_TOKENS", "4096"),
            "--max-num-seqs", expected("PD_PREFILL_MAX_NUM_SEQS", "16"),
            "--gpu-memory-utilization", expected("PD_PREFILL_GPU_MEM_UTIL", "0.90"),
            "--block-size", block_size,
            "--quantization", "deepseek_v4_fp8",
            "--engram-config", ENGRAM,
            "--tokenizer-mode", "deepseek_v41",
            "--tool-call-parser", "deepseek_v41",
            "--reasoning-parser", "deepseek_v41",
            "--enable-auto-tool-choice",
            "--trust-remote-code",
            "--enable-prefix-caching",
            "--enforce-eager",
            "--speculative-config", compact({
                "method": "dspark",
                "num_speculative_tokens": spec_tokens,
                "enforce_eager": True,
            }),
            "--additional-config", P_ADDITIONAL,
            "--kv-transfer-config", kv_config("kv_producer", p_kv),
        ]
    return [
        python, "-m", "vllm.entrypoints.cli.main", "serve", d_model,
        "--host", d_host,
        "--port", str(d_port + rank),
        "--served-model-name", served,
        "--data-parallel-size", str(d_dp),
        "--data-parallel-size-local", "1",
        "--data-parallel-rank", str(rank),
        "--data-parallel-address", d_host,
        "--data-parallel-rpc-port", d_rpc,
        "--tensor-parallel-size", str(d_tp),
        "--enable-expert-parallel",
        "--max-model-len", max_model_len,
        "--max-num-batched-tokens", expected("PD_DECODE_MAX_NUM_BATCHED_TOKENS", "1024"),
        "--max-num-seqs", expected("PD_DECODE_MAX_NUM_SEQS", "64"),
        "--gpu-memory-utilization", expected("PD_DECODE_GPU_MEM_UTIL", "0.92"),
        "--block-size", block_size,
        "--quantization", "deepseek_v4_fp8",
        "--engram-config", ENGRAM,
        "--tokenizer-mode", "deepseek_v41",
        "--tool-call-parser", "deepseek_v41",
        "--reasoning-parser", "deepseek_v41",
        "--enable-auto-tool-choice",
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--compilation-config", COMPILATION,
        "--speculative-config", compact({
            "method": "dspark",
            "num_speculative_tokens": spec_tokens,
            "enforce_eager": False,
        }),
        "--additional-config", D_ADDITIONAL,
        "--kv-transfer-config", kv_config("kv_consumer", d_kv),
    ]


def engine_environment(role, rank):
    host = p_host if role == "prefill" else d_host
    nic = p_nic if role == "prefill" else d_nic
    tp = p_tp if role == "prefill" else d_tp
    return {
        "VLLM_HOST_IP": host,
        "HCCL_IF_IP": host,
        "GLOO_SOCKET_IFNAME": nic,
        "TP_SOCKET_IFNAME": nic,
        "HCCL_SOCKET_IFNAME": nic,
        "ASCEND_RT_VISIBLE_DEVICES": ",".join(
            str(offset + rank * tp + index) for index in range(tp)
        ),
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
        "HCCL_EXEC_TIMEOUT": "2040",
        "HCCL_CONNECT_TIMEOUT": "1200",
        "HCCL_OP_EXPANSION_MODE": "CCU_SCHED",
        "HCCL_BUFFSIZE": "1024" if role == "prefill" else "1600",
        "OMP_PROC_BIND": "false",
        "OMP_NUM_THREADS": "10",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    }


# Names the recipe never sets. The launchers assign none of them; an ambient
# value would reach the engines, so it is reported without failing the check,
# except HCCL_INTRA_ROCE_ENABLE, which env.sh unsets on purpose.
AMBIENT = (
    "PYTHONPATH", "MASTER_ADDR", "LD_LIBRARY_PATH",
    "VLLM_WORKER_MULTIPROC_METHOD", "VLLM_ENGINE_READY_TIMEOUT_S",
    "VLLM_LOGGING_LEVEL", "TASK_QUEUE_ENABLE",
)

prefill = load("prefill", p_dp)
decode = load("decode", d_dp)
proxy = load("proxy", 1)[0]
kv_shapes = []
ambient = {}

for role, records in (("prefill", prefill), ("decode", decode)):
    for rank, record in enumerate(records):
        argv = record["command"]
        want = engine_argv(role, rank)
        assert argv == want, (record["label"], first_difference(argv, want))

        env = record["environment"]
        want_env = engine_environment(role, rank)
        for name, value in want_env.items():
            assert env.get(name) == value, (record["label"], name, env.get(name), value)
        assert env["HCCL_INTRA_ROCE_ENABLE"] is None, (record["label"], "HCCL_INTRA_ROCE_ENABLE")
        for name in AMBIENT:
            if env[name] is not None:
                ambient.setdefault((role, name), env[name])

        kv = json.loads(argv[argv.index("--kv-transfer-config") + 1])
        extra = kv["kv_connector_extra_config"]
        assert extra == {
            "prefill": {"dp_size": p_dp, "tp_size": p_tp},
            "decode": {"dp_size": d_dp, "tp_size": d_tp},
        }, (record["label"], extra)
        kv_shapes.append(extra)
        assert json.loads(argv[argv.index("--engram-config") + 1]) == {
            "cpu_offload": True,
            "dp_shared_memory": True,
        }
        json.loads(argv[argv.index("--speculative-config") + 1])
        json.loads(argv[argv.index("--additional-config") + 1])
        if role == "decode":
            assert json.loads(argv[argv.index("--compilation-config") + 1]) == {
                "cudagraph_mode": "FULL_DECODE_ONLY",
            }

for (role, name), value in ambient.items():
    print("[check] note: ambient %s=%r reaches the %s engines; the recipe does not set it"
          % (name, value, role))

assert all(shape == kv_shapes[0] for shape in kv_shapes), "P/D KV topology drift"

# No two processes on the same host may claim the same port. The consumer only
# connects out, so it binds no KV handshake port.
claims = {}


def claim(host, port, what):
    table = claims.setdefault(host, {})
    assert port not in table, (host, port, "claimed by both", table[port], what)
    table[port] = what


claim(proxy_host, int(proxy_port), "proxy")
claim(p_host, int(p_rpc), "prefill dp rpc")
for rank in range(p_dp):
    claim(p_host, p_port + rank, "prefill rank%d api" % rank)
for index in range(p_dp * p_tp):
    claim(p_host, p_kv + index, "prefill kv handshake")
claim(d_host, int(d_rpc), "decode dp rpc")
for rank in range(d_dp):
    claim(d_host, d_port + rank, "decode rank%d api" % rank)

argv = proxy["command"]
want = [
    python, proxy_script,
    "--host", "0.0.0.0",
    "--port", proxy_port,
    "--prefiller-hosts", *([p_host] * p_dp),
    "--prefiller-ports", *[str(p_port + rank) for rank in range(p_dp)],
    "--decoder-hosts", *([d_host] * d_dp),
    "--decoder-ports", *[str(d_port + rank) for rank in range(d_dp)],
]
assert argv == want, ("proxy", first_difference(argv, want))

print("[check] %d Prefill + %d Decode dry-run commands: PASS" % (p_dp, d_dp))
print("[check] 950DT recipe environment, JSON and KV topology: PASS")
print("[check] proxy endpoint mapping (%dP + %dD) and per-host ports: PASS" % (p_dp, d_dp))
print("[check] ALL CHECKS PASSED")
PY
