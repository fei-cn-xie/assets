"""Static pre-flight for the 17-231-233 LWD PD launchers of
DeepSeek-V4.1-Flash-1017-w4a8 in the shape of the vllm-ascend A3 1P1D recipe
(prefill 4 DP x 4 TP, decode 8 DP x 2 TP).

    python3 check_configs.py
    python3 check_configs.py --dir other_package
    python3 check_configs.py --no-dry-run      # skip resolving the launchers

Stdlib only, no PyYAML and no imports from vLLM: the authoritative schema check
is LwdTopology on the host. What this script does is catch the mistakes that
would otherwise surface only after minutes of model loading:

* every script and config file is LF-only (README.md is not checked: Git may
  check it out as CRLF on Windows, and nothing runs it)
* the topology declares 1 edge + 2 clouds, prefill on 231 with 4 DP and decode
  on 233 with 8 DP, unique ctrl/data/coord ports equal to the bases in env.sh,
  and a full edge-cloud mesh
* pd_proxy.json lists exactly one target per cloud DP, at that DP's coord_port
* no two processes on the same host claim the same port
* each launcher, resolved with `bash <script> --dry-run`, runs the argv and the
  runtime environment this package documents: per-rank card, ports, DP rank,
  KV role and port, instance id, UCX/HCCL/NPU settings, ERROR log levels

The dry-run section needs bash; without it the launcher checks are skipped with
a note and only the file-level checks run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

LAUNCHERS = ("edge.sh", "cloud_p.sh", "cloud_d.sh", "start_proxy.sh")
FILES = ("env.sh", "pd_host_topology.yaml", "pd_proxy.json", *LAUNCHERS)
TEXT_SUFFIXES = (".sh", ".py", ".yaml", ".json")
# NAME="${NAME:-default}" (overridable) or NAME=value (fixed), exported or not.
ENV_RE = re.compile(r'^(?:export\s+)?([A-Z0-9_]+)=(?:"\$\{\1:-([^}]*)\}"|([A-Za-z0-9_,.:/ -]*))$', re.MULTILINE)
PORT_KEYS = ("ctrl_port", "data_port", "coord_port")
# Ambient variables that would change what a dry run resolves to.
STRIPPED_PREFIXES = ("LWD_", "UCX_", "HCCL_", "VLLM_", "OMP_", "ASCEND_",
                     "PYTORCH_", "TASK_QUEUE", "GLOO_", "TP_")
STRIPPED_NAMES = ("CODEBASE_DIR", "PYTHONPATH", "LD_LIBRARY_PATH", "MASTER_ADDR")
MOONCAKE_LIB_DIR = "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake"
KV_CONNECTOR = "MooncakeHybridConnector"
ENGRAM_CONFIG = '{"cpu_offload":true,"dp_shared_memory":true}'
COMMON_TAIL = [
    "--tokenizer-mode", "deepseek_v41",
    "--reasoning-parser", "deepseek_v41",
    "--tool-call-parser", "deepseek_v41",
    "--enable-auto-tool-choice",
    "--safetensors-load-strategy", "lazy",
]
QUANTIZATION = ["--quantization", "ascend"]


class Report:
    def __init__(self, label: str) -> None:
        self.label = label
        self.errors: list[str] = []
        self.notes: list[str] = []

    def check(self, ok: bool, message: str) -> bool:
        if not ok:
            self.errors.append(message)
        return bool(ok)

    def done(self) -> int:
        status = "PASS" if not self.errors else "FAIL"
        print(f"[{status}] {self.label}")
        for note in self.notes:
            print(f"        note: {note}")
        for err in self.errors:
            print(f"        ERROR: {err}")
        return 0 if not self.errors else 1


def parse_env(root: Path) -> dict[str, str]:
    text = (root / "env.sh").read_text(encoding="utf-8")
    env = {
        name: default if default is not None else plain.strip().strip('"')
        for name, default, plain in ENV_RE.findall(text)
    }
    for name, value in list(env.items()):
        env[name] = value.replace("$CODEBASE_DIR", env.get("CODEBASE_DIR", ""))
    return env


def parse_topology(text: str) -> dict:
    """Read the block layout this package uses, without PyYAML.

    Returns scalars (every `key: value` outside edges/clouds), the edge and
    cloud instances with their coordination block and DP rows, and the links.
    """
    topo: dict = {"scalars": {}, "edges": [], "clouds": [], "links": []}
    section = None
    instance = None
    dp = None
    coordination = None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        stripped = line.strip()
        if indent == 0:
            section = stripped.rstrip(":")
            instance = dp = coordination = None
            continue
        if section == "instance_links":
            match = re.match(r"-\s*\{edge:\s*(\d+),\s*cloud:\s*(\d+)\}", stripped)
            if match:
                topo["links"].append((int(match.group(1)), int(match.group(2))))
            continue
        if section not in ("edges", "clouds"):
            match = re.match(r"([a-z_]+):\s*(\S+)", stripped)
            if match:
                topo["scalars"][match.group(1)] = match.group(2).strip("\"'")
            continue
        if stripped.startswith("- id:"):
            instance = {"id": int(stripped.split(":", 1)[1]), "dp": [], "coordination": {}}
            topo[section].append(instance)
            dp = coordination = None
            continue
        if instance is None:
            continue
        if stripped == "coordination:":
            coordination = instance["coordination"]
            dp = None
            continue
        if stripped == "dp:":
            dp = coordination = None
            continue
        if stripped.startswith("- dp_idx:"):
            dp = {"dp_idx": int(stripped.split(":", 1)[1])}
            instance["dp"].append(dp)
            coordination = None
            continue
        match = re.match(r"([a-z_]+):\s*(\S+)", stripped)
        if match:
            key, value = match.group(1), match.group(2).strip("\"'")
            if key in PORT_KEYS:
                value = int(value)
            if coordination is not None:
                coordination[key] = value
            elif dp is not None:
                dp[key] = value
            else:
                instance[key] = value
    return topo


def parse_json_stream(text: str) -> list[dict]:
    """Decode the JSON objects a dry run prints one after another."""
    decoder = json.JSONDecoder()
    objects: list[dict] = []
    pos = 0
    while pos < len(text):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text):
            break
        obj, pos = decoder.raw_decode(text, pos)
        objects.append(obj)
    return objects


def resolve(root: Path, script: str, bash: str) -> tuple[list[dict], str]:
    """Run `bash <script> --dry-run` and return its (objects, stderr)."""
    env = {
        name: value for name, value in os.environ.items()
        if name not in STRIPPED_NAMES and not name.startswith(STRIPPED_PREFIXES)
    }
    env["LWD_PYTHON"] = sys.executable
    if os.name == "nt":
        # Git Bash rewrites POSIX-looking arguments and variables of a native
        # child (python.exe) into Windows paths; keep them verbatim.
        env["MSYS_NO_PATHCONV"] = "1"
        env["MSYS2_ENV_CONV_EXCL"] = "*"
    proc = subprocess.run(
        [bash, (root / script).as_posix(), "--dry-run"],
        env=env, capture_output=True, text=True, timeout=300,
    )
    if proc.returncode != 0:
        return [], f"exit {proc.returncode}: {proc.stderr.strip()}"
    try:
        return parse_json_stream(proc.stdout), proc.stderr.strip()
    except ValueError as exc:
        return [], f"unparsable dry-run output: {exc}"


def normalise(token: str) -> str:
    """Collapse the two config paths so the resolved argv is host-independent."""
    for name in ("pd_host_topology.yaml", "pd_proxy.json"):
        if token.endswith(name):
            return f"<{name}>"
    return token


def kv_extra(env: dict[str, str]) -> list[str]:
    return [
        "--kv-transfer-config.kv_connector_extra_config.prefill.dp_size", env["LWD_PREFILL_DP_SIZE"],
        "--kv-transfer-config.kv_connector_extra_config.prefill.tp_size", env["LWD_PREFILL_TP_SIZE"],
        "--kv-transfer-config.kv_connector_extra_config.decode.dp_size", env["LWD_DECODE_DP_SIZE"],
        "--kv-transfer-config.kv_connector_extra_config.decode.tp_size", env["LWD_DECODE_TP_SIZE"],
    ]


def cloud_head(env: dict[str, str], stage: str, rank: int) -> list[str]:
    upper = stage.upper()
    return [
        "-m", "vllm.entrypoints.cli.main", "serve", env[f"LWD_{upper}_MODEL"],
        "--host", "0.0.0.0",
        "--port", str(int(env[f"LWD_{upper}_PORT_BASE"]) + rank),
        "--data-parallel-size", env[f"LWD_{upper}_DP_SIZE"],
        "--data-parallel-rank", str(rank),
        "--data-parallel-address", env[f"LWD_{upper}_HOST"],
        "--data-parallel-rpc-port", env[f"LWD_{upper}_DP_RPC_PORT"],
        "--tensor-parallel-size", env[f"LWD_{upper}_TP_SIZE"],
        "--enable-expert-parallel",
        "--seed", "1024",
        "--served-model-name", env["LWD_SERVED_MODEL_NAME"],
        "--max-model-len", env["LWD_MAX_MODEL_LEN"],
        "--max-num-batched-tokens", env[f"LWD_{upper}_MAX_NUM_BATCHED_TOKENS"],
        "--max-num-seqs", env[f"LWD_{upper}_MAX_NUM_SEQS"],
    ]


def expected_argv(env: dict[str, str], role: str, rank: int) -> list[str]:
    if role == "proxy":
        return [
            "-m", "vllm.v1.lwd_control.pd.proxy",
            "--config", "<pd_proxy.json>",
            "--host", env["LWD_PROXY_HOST"],
            "--port", env["LWD_PROXY_PORT"],
        ]
    if role == "edge":
        return [
            "-m", "vllm.entrypoints.cli.main", "serve", env["LWD_EDGE_MODEL"],
            "--host", env["LWD_EDGE_HOST"],
            "--port", env["LWD_EDGE_PORT"],
            "--served-model-name", env["LWD_SERVED_MODEL_NAME"],
            "--max-model-len", env["LWD_MAX_MODEL_LEN"],
            "--max-num-batched-tokens", env["LWD_EDGE_MAX_NUM_BATCHED_TOKENS"],
            "--max-num-seqs", env["LWD_EDGE_MAX_NUM_SEQS"],
            "--gpu-memory-utilization", env["LWD_EDGE_GPU_MEM_UTIL"],
            "--data-parallel-size", "1",
            "--tensor-parallel-size", "1",
            *COMMON_TAIL,
            *QUANTIZATION,
            "--block-size", env["LWD_BLOCK_SIZE"],
            "--async-scheduling",
            "--trust-remote-code",
            "--enforce-eager",
            "--enable-prefix-caching",
            "--additional-config.enable_cpu_binding", "true",
            "--additional-config.lwd_config.path", "<pd_host_topology.yaml>",
            "--additional-config.lwd_config.role", "edge",
            "--additional-config.lwd_config.instance_id", "0",
        ]
    upper = role.upper()
    tokens = env["LWD_NUM_SPECULATIVE_TOKENS"]
    args = cloud_head(env, role, rank)
    if role == "prefill":
        args += [
            "--speculative-config", f'{{"num_speculative_tokens":{tokens},"method":"dspark"}}',
            "--trust-remote-code",
            "--block-size", env["LWD_BLOCK_SIZE"],
            *COMMON_TAIL,
            "--gpu-memory-utilization", env["LWD_PREFILL_GPU_MEM_UTIL"],
            *QUANTIZATION,
            "--enforce-eager",
            "--enable-prefix-caching",
            "--engram-config", ENGRAM_CONFIG,
            "--additional-config.enable_cpu_binding", "true",
            "--additional-config.enable_fused_mc2", "1",
            "--additional-config.enable_dsa_cp", "true",
            "--additional-config.enable_flashcomm1", "true",
            "--additional-config.enable_shared_expert_dp", "true",
            "--additional-config.lwd_config.path", "<pd_host_topology.yaml>",
            "--additional-config.lwd_config.role", "cloud",
            "--additional-config.lwd_config.instance_id", "0",
            "--kv-transfer-config.kv_connector", KV_CONNECTOR,
            "--kv-transfer-config.kv_role", "kv_producer",
            "--kv-transfer-config.kv_port", env["LWD_PREFILL_KV_PORT_BASE"],
            *kv_extra(env),
        ]
    else:
        args += [
            "--async-scheduling",
            "--block-size", env["LWD_BLOCK_SIZE"],
            "--no-enable-prefix-caching",
            "--trust-remote-code",
            *COMMON_TAIL,
            "--gpu-memory-utilization", env["LWD_DECODE_GPU_MEM_UTIL"],
            *QUANTIZATION,
            "--speculative-config",
            f'{{"num_speculative_tokens":{tokens},"method":"dspark","enforce_eager":true}}',
            "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
            "--kv-transfer-config.kv_connector", KV_CONNECTOR,
            "--kv-transfer-config.kv_role", "kv_consumer",
            "--kv-transfer-config.kv_port", env["LWD_DECODE_KV_PORT_BASE"],
            *kv_extra(env),
            "--engram-config", ENGRAM_CONFIG,
            "--additional-config.enable_cpu_binding", "true",
            "--additional-config.ascend_compilation_config",
            '{"enable_npugraph_ex":true,"enable_static_kernel":false}',
            "--additional-config.multistream_overlap_shared_expert", "true",
            "--additional-config.recompute_scheduler_enable", "true",
            "--additional-config.lwd_config.path", "<pd_host_topology.yaml>",
            "--additional-config.lwd_config.role", "cloud",
            "--additional-config.lwd_config.instance_id", "1",
        ]
    return args


def expected_environment(env: dict[str, str], role: str, rank: int) -> dict[str, str | None]:
    base = {
        "PYTHONPATH": f"{env['CODEBASE_DIR']}/vllm-ascend:{env['CODEBASE_DIR']}/vllm",
        "VLLM_LOGGING_LEVEL": "ERROR",
        "VLLM_LWD_LOG_LEVEL": "ERROR",
    }
    if role == "proxy":
        return base
    stage = {"edge": "EDGE", "prefill": "PREFILL", "decode": "DECODE"}[role]
    host = env[f"LWD_{stage}_HOST"]
    nic = env[f"LWD_{stage}_NIC"]
    library_path = f"{env['LWD_UCX_LIB_DIR']}:/usr/local/lib"
    if role == "edge":
        cards = env["LWD_EDGE_DEVICES"]
        library_path += f":{MOONCAKE_LIB_DIR}"
    else:
        tp = int(env[f"LWD_{stage}_TP_SIZE"])
        offset = int(env["LWD_DEVICE_OFFSET"])
        cards = ",".join(str(offset + rank * tp + index) for index in range(tp))
    return base | {
        "VLLM_HOST_IP": host,
        "MASTER_ADDR": host,
        "HCCL_IF_IP": host,
        "GLOO_SOCKET_IFNAME": nic,
        "TP_SOCKET_IFNAME": nic,
        "HCCL_SOCKET_IFNAME": nic,
        "ASCEND_RT_VISIBLE_DEVICES": cards,
        "UCX_TLS": "rc_verbs,tcp,self",
        "UCX_NET_DEVICES": env[f"LWD_{stage}_UCX_DEVICES"],
        "UCX_IB_MTU": "1024",
        "UCX_RNDV_THRESH": "512",
        "UCX_PROTO_ENABLE": "n",
        "UCX_RNDV_SCHEME": "put_zcopy",
        "UCX_IB_NUM_PATHS": None,
        "UCX_MAX_RNDV_LANES": None,
        "LD_LIBRARY_PATH": library_path,
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_ENGINE_READY_TIMEOUT_S": "36000",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "30000",
        "VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE": "1" if role in ("edge", "decode") else None,
        "HCCL_EXEC_TIMEOUT": "204",
        "HCCL_CONNECT_TIMEOUT": "120",
        "HCCL_BUFFSIZE": {"edge": "1024", "prefill": "1024", "decode": "1800"}[role],
        "HCCL_OP_EXPANSION_MODE": "AIV" if role in ("edge", "prefill") else None,
        "HCCL_INTRA_ROCE_ENABLE": "1" if role in ("prefill", "decode") else None,
        "OMP_PROC_BIND": "false",
        "OMP_NUM_THREADS": "10",
        "TASK_QUEUE_ENABLE": "1",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    }


def first_difference(got: list[str], want: list[str]) -> str:
    for index in range(max(len(got), len(want))):
        left = got[index] if index < len(got) else "<end>"
        right = want[index] if index < len(want) else "<end>"
        if left != right:
            return f"argv[{index}] is {left!r}, expected {right!r}"
    return "argv differs"


def check_topology(report: Report, env: dict[str, str], topo: dict) -> None:
    scalars = topo["scalars"]
    for name, want in (
        ("mode", "0"),
        ("scene", "lwd_cluster"),
        ("edges_num", "1"),
        ("clouds_num", "2"),
        ("data_plane_comm", "host"),
        ("deployment", "in_process"),
        ("up_buffer_size", "192"),
        ("down_buffer_size", "32"),
        ("enabled", "true"),
        ("enable_early_recv", "true"),
        ("handshake_timeout_s", "3600.0"),
    ):
        got = scalars.get(name)
        report.check(got == want, f"topology: {name} should be {want}, found {got}")

    edges, clouds = topo["edges"], topo["clouds"]
    if not report.check(len(edges) == 1 and len(clouds) == 2,
                        f"topology: expected 1 edge and 2 clouds, found {len(edges)} and {len(clouds)}"):
        return

    edge = edges[0]
    report.check(edge["id"] == 0, f"topology: edge id should be 0, found {edge['id']}")
    report.check(edge["dp"] == [{"dp_idx": 0, "addr": env["LWD_EDGE_HOST"]}],
                 f"topology: the edge has one DP on {env['LWD_EDGE_HOST']} and no ports, found {edge['dp']}")
    coordination = edge["coordination"]
    want_url = f"http://{env['LWD_PROXY_HOST']}:{env['LWD_PROXY_PORT']}/v1/chat/completions"
    report.check(coordination.get("enabled") == "true", "topology: edge coordination must be enabled")
    report.check(coordination.get("pd_proxy_url") == want_url,
                 f"topology: pd_proxy_url should be {want_url}, found {coordination.get('pd_proxy_url')}")
    report.check(coordination.get("tenant_key_file") == env["LWD_TENANT_KEY_FILE"],
                 f"topology: tenant_key_file should be {env['LWD_TENANT_KEY_FILE']}, "
                 f"found {coordination.get('tenant_key_file')}")

    for cloud, stage in zip(clouds, ("PREFILL", "DECODE")):
        role = stage.lower()
        cloud_id = 0 if stage == "PREFILL" else 1
        host = env[f"LWD_{stage}_HOST"]
        dp_size = int(env[f"LWD_{stage}_DP_SIZE"])
        report.check(cloud["id"] == cloud_id, f"topology: {role} cloud id should be {cloud_id}, found {cloud['id']}")
        report.check(cloud.get("stage_role") == role,
                     f"topology: cloud {cloud_id} stage_role should be {role}, found {cloud.get('stage_role')}")
        report.check(cloud["coordination"].get("enabled") == "true",
                     f"topology: {role} coordination must be enabled")
        report.check(cloud["coordination"].get("listen_host") == host,
                     f"topology: {role} listen_host should be {host}, "
                     f"found {cloud['coordination'].get('listen_host')}")
        rows = cloud["dp"]
        if not report.check([row["dp_idx"] for row in rows] == list(range(dp_size)),
                            f"topology: {role} needs DP rows 0..{dp_size - 1}, "
                            f"found {[row.get('dp_idx') for row in rows]}"):
            continue
        for row in rows:
            rank = row["dp_idx"]
            for key, base in (("ctrl_port", "CTRL"), ("data_port", "DATA"), ("coord_port", "COORD")):
                want = int(env[f"LWD_{stage}_{base}_PORT_BASE"]) + rank
                report.check(row.get(key) == want,
                             f"topology: {role} dp{rank} {key} should be {want}, found {row.get(key)}")
            report.check(row.get("addr") == host,
                         f"topology: {role} dp{rank} addr should be {host}, found {row.get('addr')}")

    report.check(sorted(topo["links"]) == [(0, 0), (0, 1)],
                 f"topology: instance_links must be a full mesh, found {topo['links']}")


def check_proxy(report: Report, root: Path, env: dict[str, str]) -> None:
    try:
        config = json.loads((root / "pd_proxy.json").read_text(encoding="utf-8"))
    except ValueError as exc:
        report.check(False, f"pd_proxy.json is not valid JSON ({exc})")
        return
    for role, stage, cloud_id in (("prefill", "PREFILL", 0), ("decode", "DECODE", 1)):
        host = env[f"LWD_{stage}_HOST"]
        base = int(env[f"LWD_{stage}_COORD_PORT_BASE"])
        want = [
            (cloud_id, rank, f"http://{host}:{base + rank}/v1/chat/completions")
            for rank in range(int(env[f"LWD_{stage}_DP_SIZE"]))
        ]
        try:
            got = [(entry["cloud_id"], entry["target_dp"], entry["url"]) for entry in config[role]]
        except (KeyError, TypeError):
            report.check(False, f"pd_proxy.json: {role} must be a list of cloud_id/target_dp/url targets")
            continue
        report.check(got == want, f"pd_proxy.json: {role} targets should be {want}, found {got}")


def check_ports(report: Report, env: dict[str, str]) -> None:
    """No two processes on one host may claim the same port."""
    claims: dict[str, dict[int, str]] = {}

    def claim(host: str, port: int, what: str) -> None:
        table = claims.setdefault(host, {})
        if port in table:
            report.check(False, f"{host}: port {port} is claimed by both {table[port]} and {what}")
        table[port] = what

    claim(env["LWD_EDGE_HOST"], int(env["LWD_EDGE_PORT"]), "edge api")
    claim(env["LWD_PROXY_HOST"], int(env["LWD_PROXY_PORT"]), "proxy")

    for stage in ("PREFILL", "DECODE"):
        host = env[f"LWD_{stage}_HOST"]
        role = stage.lower()
        dp_size = int(env[f"LWD_{stage}_DP_SIZE"])
        tp_size = int(env[f"LWD_{stage}_TP_SIZE"])
        claim(host, int(env[f"LWD_{stage}_DP_RPC_PORT"]), f"{role} dp rpc")
        for rank in range(dp_size):
            for base, what in (("PORT", "api"), ("CTRL_PORT", "ctrl"),
                               ("DATA_PORT", "data"), ("COORD_PORT", "coord")):
                claim(host, int(env[f"LWD_{stage}_{base}_BASE"]) + rank, f"{role} rank{rank} {what}")
        # One handshake port per (dp, tp) pair, counted from the shared base.
        for index in range(dp_size * tp_size):
            claim(host, int(env[f"LWD_{stage}_KV_PORT_BASE"]) + index, f"{role} kv handshake")
    report.notes.append(
        "ports per host: " + ", ".join(f"{host} {len(table)}" for host, table in sorted(claims.items()))
    )


def check_launchers(report: Report, root: Path, env: dict[str, str], bash: str) -> None:
    plan = (
        ("edge.sh", "edge", ["edge"]),
        ("cloud_p.sh", "prefill", [f"prefill-rank{rank}" for rank in range(int(env["LWD_PREFILL_DP_SIZE"]))]),
        ("cloud_d.sh", "decode", [f"decode-rank{rank}" for rank in range(int(env["LWD_DECODE_DP_SIZE"]))]),
        ("start_proxy.sh", "proxy", ["proxy"]),
    )
    for script, role, labels in plan:
        objects, stderr = resolve(root, script, bash)
        if not report.check([obj.get("label") for obj in objects] == labels,
                            f"{script}: --dry-run should resolve {labels} ({stderr or 'no output'})"):
            continue
        for rank, (obj, label) in enumerate(zip(objects, labels)):
            got_argv = [normalise(token) for token in obj.get("command", [])[1:]]
            want_argv = expected_argv(env, role, rank)
            report.check(got_argv == want_argv,
                         f"{label}: {first_difference(got_argv, want_argv)}")
            got_env = obj.get("environment", {})
            for name, want in expected_environment(env, role, rank).items():
                if os.name == "nt" and name == "LD_LIBRARY_PATH":
                    continue  # Git Bash rewrites it for native programs, knobs or not
                report.check(got_env.get(name) == want,
                             f"{label}: {name} is {got_env.get(name)!r}, expected {want!r}")
    report.notes.append("launchers resolved with `bash <script> --dry-run`")
    if os.name == "nt":
        report.notes.append("LD_LIBRARY_PATH not compared on Windows: Git Bash rewrites it for native programs")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--no-dry-run", action="store_true", help="skip resolving the launchers through bash")
    ns = parser.parse_args(argv[1:])
    root = Path(ns.dir).resolve()

    report = Report(f"edge/cloud PD, prefill 4 DP x 4 TP, decode 8 DP x 2 TP ({root.name})")
    missing = [name for name in FILES if not (root / name).is_file()]
    if not report.check(not missing, f"missing file(s): {missing}"):
        return report.done()

    crlf = sorted(
        path.name for path in root.iterdir()
        if path.is_file() and path.suffix in TEXT_SUFFIXES and b"\r\n" in path.read_bytes()
    )
    report.check(not crlf, f"CRLF line endings (breaks the host copy): {crlf}")

    env = parse_env(root)
    for name, want in (("LWD_PREFILL_DP_SIZE", "4"), ("LWD_PREFILL_TP_SIZE", "4"),
                       ("LWD_DECODE_DP_SIZE", "8"), ("LWD_DECODE_TP_SIZE", "2")):
        report.check(env.get(name) == want, f"env.sh: {name} should be {want}, found {env.get(name)}")

    check_topology(report, env, parse_topology((root / "pd_host_topology.yaml").read_text(encoding="utf-8")))
    check_proxy(report, root, env)
    check_ports(report, env)

    if ns.no_dry_run:
        report.notes.append("launcher checks skipped: --no-dry-run")
    else:
        bash = shutil.which("bash")
        if bash is None:
            report.notes.append("launcher checks skipped: bash not found")
        else:
            check_launchers(report, root, env, bash)
    return report.done()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
