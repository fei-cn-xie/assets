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
p_model = expected("PD_PREFILL_MODEL", "/weight/DeepSeek-V4-Flash-0731")
d_model = expected("PD_DECODE_MODEL", "/weight/DeepSeek-V4-Flash-0731")
served = expected("PD_SERVED_MODEL_NAME", "dsv4")
max_model_len = expected("PD_MAX_MODEL_LEN", "1048576")
block_size = expected("PD_BLOCK_SIZE", "32")
gmu = expected("PD_GPU_MEM_UTIL", "0.9")
p_seqs = expected("PD_PREFILL_MAX_NUM_SEQS", "32")
p_tokens = expected("PD_PREFILL_MAX_NUM_BATCHED_TOKENS", "16384")
d_seqs = expected("PD_DECODE_MAX_NUM_SEQS", "56")
d_tokens = expected("PD_DECODE_MAX_NUM_BATCHED_TOKENS", "1024")
spec_tokens = int(expected("PD_NUM_SPECULATIVE_TOKENS", "5"))
kv_dtype = expected("PD_KV_CACHE_DTYPE", "fp8")
indexer_dtype = expected("PD_INDEXER_KV_DTYPE", "fp8")
p_dp = int(expected("PD_PREFILL_DP_SIZE", "1"))
p_tp = int(expected("PD_PREFILL_TP_SIZE", "8"))
d_dp = int(expected("PD_DECODE_DP_SIZE", "8"))
d_tp = int(expected("PD_DECODE_TP_SIZE", "1"))
offset = int(expected("PD_DEVICE_OFFSET", "0"))
p_port = int(expected("PD_PREFILL_PORT_BASE", "9000"))
d_port = int(expected("PD_DECODE_PORT_BASE", "9100"))
p_rpc = expected("PD_PREFILL_DP_RPC_PORT", "12321")
d_rpc = expected("PD_DECODE_DP_RPC_PORT", "12325")
p_master = expected("PD_PREFILL_MASTER_PORT", "29525")
d_master = expected("PD_DECODE_MASTER_PORT", "29526")
p_kv = int(expected("PD_PREFILL_KV_PORT_BASE", "36010"))
d_kv = int(expected("PD_DECODE_KV_PORT_BASE", "37010"))
proxy_port = expected("PD_PROXY_PORT", "9060")

# A 950DT node has eight NPUs; neither stage may address a card beyond them.
assert offset + p_dp * p_tp <= 8, "prefill addresses more than 8 NPUs"
assert offset + d_dp * d_tp <= 8, "decode addresses more than 8 NPUs"

# On an eight-NPU node AscendDirectTransport randomly uses 20000-27999.
assert p_kv >= 28000 and d_kv >= 28000, "eight-NPU KV bases must be >= 28000"

# MooncakeConnectorV2 reserves DP*PP*PCP*TP worker handshake ports plus DP
# scheduler control ports per instance (PCP = PP = 1 here).
p_kv_span = p_dp * p_tp + p_dp
d_kv_span = d_dp * d_tp + d_dp

# The reference script's JSON flags.
COMPILATION = '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
LOADER = '{"enable_multithread_load":true,"num_threads":128}'
ASCEND_COMPILATION = '{"enable_npugraph_ex":true,"enable_static_kernel":false}'


def kv_args(role, port_base):
    return [
        "--kv-transfer-config.kv_connector", "MooncakeConnectorV2",
        "--kv-transfer-config.kv_role", role,
        "--kv-transfer-config.kv_port", str(port_base),
        "--kv-transfer-config.kv_connector_extra_config.prefill.dp_size", str(p_dp),
        "--kv-transfer-config.kv_connector_extra_config.prefill.tp_size", str(p_tp),
        "--kv-transfer-config.kv_connector_extra_config.decode.dp_size", str(d_dp),
        "--kv-transfer-config.kv_connector_extra_config.decode.tp_size", str(d_tp),
    ]


def common_args(host, port, master, dp, rank, rpc, tp, seqs, tokens):
    args = [
        "--served-model-name", served,
        "--host", host,
        "--port", str(port + rank),
        "--master-addr", host,
        "--master-port", master,
        "--data-parallel-size", str(dp),
    ]
    # A stage with one DP rank has no rank to declare.
    if dp > 1:
        args += ["--data-parallel-rank", str(rank)]
    args += [
        "--data-parallel-address", host,
        "--data-parallel-rpc-port", rpc,
        "--tensor-parallel-size", str(tp),
        "--prefill-context-parallel-size", "1",
        "--pipeline-parallel-size", "1",
        "--api-server-count", "1",
        "--enable-expert-parallel",
        "--max-model-len", max_model_len,
        "--max-num-seqs", seqs,
        "--max-num-batched-tokens", tokens,
        "--async-scheduling",
        "--gpu-memory-utilization", gmu,
        "--block-size", block_size,
        "--tokenizer-mode", "deepseek_v4",
        "--tool-call-parser", "deepseek_v4",
        "--enable-auto-tool-choice",
        "--reasoning-parser", "deepseek_v4",
        "--trust-remote-code",
        "--kv-cache-dtype", kv_dtype,
        "--attention_config.indexer_kv_dtype", indexer_dtype,
        "--no-disable-hybrid-kv-cache-manager",
        "--speculative-config.method", "dspark",
        "--speculative-config.num_speculative_tokens", str(spec_tokens),
    ]
    return args


def engine_argv(role, rank):
    if role == "prefill":
        return [
            python, "-m", "vllm.entrypoints.cli.main", "serve", p_model,
            *common_args(p_host, p_port, p_master, p_dp, rank, p_rpc, p_tp, p_seqs, p_tokens),
            *kv_args("kv_producer", p_kv),
            "--enforce-eager",
            "--enable-prefix-caching",
            "--additional-config.enable_cpu_binding", "true",
            "--additional-config.enable_fused_mc2", "0",
            "--additional-config.multistream_overlap_shared_expert", "true",
            "--additional-config.enable_shared_expert_dp", "false",
            "--additional-config.enable_dsa_cp", "true",
        ]
    return [
        python, "-m", "vllm.entrypoints.cli.main", "serve", d_model,
        *common_args(d_host, d_port, d_master, d_dp, rank, d_rpc, d_tp, d_seqs, d_tokens),
        *kv_args("kv_consumer", d_kv),
        "--no-enable-prefix-caching",
        "--compilation-config", COMPILATION,
        "--model-loader-extra-config", LOADER,
        "--additional-config.enable_cpu_binding", "true",
        "--additional-config.ascend_compilation_config", ASCEND_COMPILATION,
        "--additional-config.multistream_overlap_shared_expert", "true",
        "--additional-config.recompute_scheduler_enable", "true",
        "--additional-config.enable_shared_expert_dp", "true",
        "--additional-config.combine_quant_mode", "4",
    ]


def engine_environment(role, rank):
    host = p_host if role == "prefill" else d_host
    nic = p_nic if role == "prefill" else d_nic
    tp = p_tp if role == "prefill" else d_tp
    ambient_pythonpath = os.environ.get("PYTHONPATH")
    return {
        # The scripts prepend the two checkouts and keep an ambient value.
        "PYTHONPATH": codebase + "/vllm-ascend:" + codebase + "/vllm"
        + (":" + ambient_pythonpath if ambient_pythonpath else ""),
        "VLLM_HOST_IP": host,
        "HCCL_IF_IP": host,
        "MASTER_ADDR": host,
        "GLOO_SOCKET_IFNAME": nic,
        "TP_SOCKET_IFNAME": nic,
        "HCCL_SOCKET_IFNAME": nic,
        "ASCEND_RT_VISIBLE_DEVICES": ",".join(
            str(offset + rank * tp + index) for index in range(tp)
        ),
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
        "VLLM_LOGGING_LEVEL": "INFO",
        "HCCL_BUFFSIZE": "1024",
        "OMP_PROC_BIND": "false",
        "OMP_NUM_THREADS": "10",
        "TASK_QUEUE_ENABLE": "1",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    }


# Names the reference script never sets. The launchers assign none of them; an
# ambient value would reach the engines, so it is reported without failing the
# check.
AMBIENT = (
    "LD_LIBRARY_PATH", "HCCL_EXEC_TIMEOUT", "HCCL_CONNECT_TIMEOUT", "VLLM_RPC_TIMEOUT",
)

prefill = load("prefill", p_dp)
decode = load("decode", d_dp)
proxy = load("proxy", 1)[0]
kv_shapes = []
ambient = {}


def dotted(argv, prefix):
    """Every --<prefix>.<key> <value> pair of argv, as {key: value}."""
    found = {}
    for index, item in enumerate(argv):
        if item.startswith("--" + prefix + "."):
            found[item[len(prefix) + 3:]] = argv[index + 1]
    return found


for role, records in (("prefill", prefill), ("decode", decode)):
    for rank, record in enumerate(records):
        argv = record["command"]
        want = engine_argv(role, rank)
        assert argv == want, (record["label"], first_difference(argv, want))

        env = record["environment"]
        want_env = engine_environment(role, rank)
        for name, value in want_env.items():
            assert env.get(name) == value, (record["label"], name, env.get(name), value)
        # Both are unset on purpose; an ambient value must not survive.
        assert env["HCCL_INTRA_ROCE_ENABLE"] is None, (record["label"], "HCCL_INTRA_ROCE_ENABLE")
        assert env["HCCL_OP_EXPANSION_MODE"] is None, (record["label"], "HCCL_OP_EXPANSION_MODE")
        for name in AMBIENT:
            if env[name] is not None:
                ambient.setdefault((role, name), env[name])

        # The connector's topology must match the engine's own parallelism and
        # be the same on both stages.
        kv = dotted(argv, "kv-transfer-config")
        extra = {key: int(kv["kv_connector_extra_config." + key]) for key in (
            "prefill.dp_size", "prefill.tp_size", "decode.dp_size", "decode.tp_size",
        )}
        assert extra == {
            "prefill.dp_size": p_dp,
            "prefill.tp_size": p_tp,
            "decode.dp_size": d_dp,
            "decode.tp_size": d_tp,
        }, (record["label"], extra)
        kv_shapes.append(extra)
        assert kv["kv_role"] == ("kv_producer" if role == "prefill" else "kv_consumer")
        assert kv["kv_connector"] == "MooncakeConnectorV2"
        assert int(kv["kv_port"]) == (p_kv if role == "prefill" else d_kv)
        assert argv[argv.index("--data-parallel-size") + 1] == str(p_dp if role == "prefill" else d_dp)
        assert argv[argv.index("--tensor-parallel-size") + 1] == str(p_tp if role == "prefill" else d_tp)

        # The two stages must agree on the KV data types and the DSpark depth.
        assert argv[argv.index("--kv-cache-dtype") + 1] == kv_dtype
        assert argv[argv.index("--attention_config.indexer_kv_dtype") + 1] == indexer_dtype
        assert argv[argv.index("--speculative-config.num_speculative_tokens") + 1] == str(spec_tokens)

        if role == "decode":
            assert json.loads(argv[argv.index("--compilation-config") + 1]) == {
                "cudagraph_mode": "FULL_DECODE_ONLY",
            }
            assert json.loads(argv[argv.index("--model-loader-extra-config") + 1]) == {
                "enable_multithread_load": True,
                "num_threads": 128,
            }
            assert json.loads(
                argv[argv.index("--additional-config.ascend_compilation_config") + 1]
            ) == {"enable_npugraph_ex": True, "enable_static_kernel": False}

for (role, name), value in ambient.items():
    print("[check] note: ambient %s=%r reaches the %s engines; the reference script does not set it"
          % (name, value, role))

assert all(shape == kv_shapes[0] for shape in kv_shapes), "P/D KV topology drift"

# No two processes on the same host may claim the same port. MooncakeConnectorV2
# listens on both stages: worker handshake ports, then scheduler control ports.
claims = {}


def claim(host, port, what):
    table = claims.setdefault(host, {})
    assert port not in table, (host, port, "claimed by both", table[port], what)
    table[port] = what


claim(proxy_host, int(proxy_port), "proxy")
claim(p_host, int(p_rpc), "prefill dp rpc")
claim(p_host, int(p_master), "prefill torch master")
for rank in range(p_dp):
    claim(p_host, p_port + rank, "prefill rank%d api" % rank)
for index in range(p_kv_span):
    claim(p_host, p_kv + index, "prefill kv handshake")
claim(d_host, int(d_rpc), "decode dp rpc")
claim(d_host, int(d_master), "decode torch master")
for rank in range(d_dp):
    claim(d_host, d_port + rank, "decode rank%d api" % rank)
for index in range(d_kv_span):
    claim(d_host, d_kv + index, "decode kv handshake")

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
print("[check] reference environment, JSON flags and KV topology: PASS")
print("[check] proxy endpoint mapping (%dP + %dD) and per-host ports: PASS" % (p_dp, d_dp))
print("[check] ALL CHECKS PASSED")
PY
