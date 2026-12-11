"""Static pre-flight for the centralized Mooncake PD launchers (prefill 1 DP x 8 TP,
decode 8 DP x 1 TP) and their parity with the edge/cloud package next door.

    python3 check_configs.py
    python3 check_configs.py --dir other_package
    python3 check_configs.py --sibling ../other_package
    python3 check_configs.py --no-dry-run      # skip resolving the launchers

Stdlib only, no imports from vLLM. What this script does is catch the mistakes
that would otherwise surface only after minutes of model loading, and keep the
two packages of the performance comparison from drifting apart:

* every script and config file is LF-only (README.md is not checked: Git may
  check it out as CRLF on Windows, and nothing runs it)
* no two processes on the same host claim the same port
* each launcher, resolved with `bash <script> --dry-run`, runs the argv and the
  runtime environment this package documents: per-rank card, ports, DP rank,
  KV role and port, ERROR log level, the proxy's endpoint list
* parity with ../dsv4_p1tp8_d8tp1_17_231_233: once the flags and variables
  that only LWD needs are dropped, both packages' engines run the same argv
  and the same environment, token by token, and the shared constants of the
  two env.sh files are equal

The dry-run section needs bash; without it the launcher and parity checks are
skipped with a note and only the file-level checks run.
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

LAUNCHERS = ("prefill.sh", "decode.sh", "start_proxy.sh")
FILES = ("env.sh", *LAUNCHERS)
TEXT_SUFFIXES = (".sh", ".py", ".yaml", ".json")
# NAME="${NAME:-default}" (overridable) or NAME=value (fixed), exported or not.
ENV_RE = re.compile(r'^(?:export\s+)?([A-Z0-9_]+)=(?:"\$\{\1:-([^}]*)\}"|([A-Za-z0-9_,.:/ -]*))$', re.MULTILINE)
# Ambient variables that would change what a dry run resolves to.
STRIPPED_PREFIXES = ("PD_", "LWD_", "UCX_", "HCCL_", "VLLM_", "OMP_", "ASCEND_",
                     "PYTORCH_", "TASK_QUEUE", "GLOO_", "TP_")
STRIPPED_NAMES = ("CODEBASE_DIR", "PYTHONPATH", "LD_LIBRARY_PATH", "MASTER_ADDR")
KV_PORT_STRIDE = 100

SIBLING = "dsv4_p1tp8_d8tp1_17_231_233"
# What the edge/cloud package passes only because of LWD: each flag takes one value.
LWD_ONLY_FLAGS = frozenset((
    "--additional-config.lwd_config.path",
    "--additional-config.lwd_config.role",
    "--additional-config.lwd_config.instance_id",
))
# Environment variables that exist only for LWD; LD_LIBRARY_PATH differs by
# design (UCX libraries there, Mooncake libraries here).
LWD_ONLY_ENV = frozenset((
    "UCX_TLS", "UCX_NET_DEVICES", "UCX_IB_MTU", "UCX_RNDV_THRESH", "UCX_PROTO_ENABLE",
    "UCX_RNDV_SCHEME", "VLLM_LWD_LOG_LEVEL", "VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE",
))
# (constant here, constant in the edge/cloud package) that must stay equal.
SHARED_CONSTANTS = (
    ("CODEBASE_DIR", "CODEBASE_DIR"),
    ("PD_PREFILL_HOST", "LWD_PREFILL_HOST"),
    ("PD_PREFILL_NIC", "LWD_PREFILL_NIC"),
    ("PD_PREFILL_MODEL", "LWD_PREFILL_MODEL"),
    ("PD_DECODE_HOST", "LWD_DECODE_HOST"),
    ("PD_DECODE_NIC", "LWD_DECODE_NIC"),
    ("PD_DECODE_MODEL", "LWD_DECODE_MODEL"),
    ("PD_PROXY_HOST", "LWD_PROXY_HOST"),
    ("PD_PREFILL_DP_SIZE", "LWD_PREFILL_DP_SIZE"),
    ("PD_PREFILL_TP_SIZE", "LWD_PREFILL_TP_SIZE"),
    ("PD_DECODE_DP_SIZE", "LWD_DECODE_DP_SIZE"),
    ("PD_DECODE_TP_SIZE", "LWD_DECODE_TP_SIZE"),
    ("PD_DEVICE_OFFSET", "LWD_DEVICE_OFFSET"),
    ("PD_SERVED_MODEL_NAME", "LWD_SERVED_MODEL_NAME"),
    ("PD_MAX_MODEL_LEN", "LWD_MAX_MODEL_LEN"),
    ("PD_BLOCK_SIZE", "LWD_BLOCK_SIZE"),
    ("PD_PREFILL_GPU_MEM_UTIL", "LWD_PREFILL_GPU_MEM_UTIL"),
    ("PD_DECODE_GPU_MEM_UTIL", "LWD_DECODE_GPU_MEM_UTIL"),
    ("PD_PREFILL_MAX_NUM_SEQS", "LWD_PREFILL_MAX_NUM_SEQS"),
    ("PD_PREFILL_MAX_NUM_BATCHED_TOKENS", "LWD_PREFILL_MAX_NUM_BATCHED_TOKENS"),
    ("PD_DECODE_MAX_NUM_SEQS", "LWD_DECODE_MAX_NUM_SEQS"),
    ("PD_DECODE_MAX_NUM_BATCHED_TOKENS", "LWD_DECODE_MAX_NUM_BATCHED_TOKENS"),
    ("PD_NUM_SPECULATIVE_TOKENS", "LWD_NUM_SPECULATIVE_TOKENS"),
    ("PD_KV_CACHE_DTYPE", "LWD_KV_CACHE_DTYPE"),
    ("PD_INDEXER_KV_DTYPE", "LWD_INDEXER_KV_DTYPE"),
    ("PD_PREFILL_PORT_BASE", "LWD_PREFILL_PORT_BASE"),
    ("PD_PREFILL_MASTER_PORT_BASE", "LWD_PREFILL_MASTER_PORT_BASE"),
    ("PD_PREFILL_DP_RPC_PORT", "LWD_PREFILL_DP_RPC_PORT"),
    ("PD_PREFILL_KV_PORT_BASE", "LWD_PREFILL_KV_PORT_BASE"),
    ("PD_DECODE_PORT_BASE", "LWD_DECODE_PORT_BASE"),
    ("PD_DECODE_MASTER_PORT_BASE", "LWD_DECODE_MASTER_PORT_BASE"),
    ("PD_DECODE_DP_RPC_PORT", "LWD_DECODE_DP_RPC_PORT"),
    ("PD_DECODE_KV_PORT_BASE", "LWD_DECODE_KV_PORT_BASE"),
)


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
    env["PD_PYTHON"] = sys.executable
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


def first_difference(got: list[str], want: list[str]) -> str:
    for index in range(max(len(got), len(want))):
        left = got[index] if index < len(got) else "<end>"
        right = want[index] if index < len(want) else "<end>"
        if left != right:
            return f"argv[{index}] is {left!r}, expected {right!r}"
    return "argv differs"


def without(argv: list[str], *flags: str) -> list[str]:
    """argv without the named flags and their single values."""
    out: list[str] = []
    skip = False
    for token in argv:
        if skip:
            skip = False
        elif token in flags:
            skip = True
        else:
            out.append(token)
    return out


def engine_common(env: dict[str, str], host: str, model: str, util: str) -> list[str]:
    return [
        "-m", "vllm.entrypoints.cli.main", "serve", model,
        "--served-model-name", env["PD_SERVED_MODEL_NAME"],
        "--master-addr", host,
        "--pipeline-parallel-size", "1",
        "--api-server-count", "1",
        "--max-model-len", env["PD_MAX_MODEL_LEN"],
        "--async-scheduling",
        "--gpu-memory-utilization", util,
        "--block-size", env["PD_BLOCK_SIZE"],
        "--quantization", "ascend",
        "--tokenizer-mode", "deepseek_v4",
        "--tool-call-parser", "deepseek_v4",
        "--enable-auto-tool-choice",
        "--reasoning-parser", "deepseek_v4",
        "--trust-remote-code",
        "--additional-config.enable_cpu_binding", "true",
    ]


def stage_common(env: dict[str, str], stage: str, rank: int) -> list[str]:
    upper = stage.upper()
    dp_size = env[f"PD_{upper}_DP_SIZE"]
    args = [
        "--host", "0.0.0.0",
        "--port", str(int(env[f"PD_{upper}_PORT_BASE"]) + rank),
        "--data-parallel-size", dp_size,
        "--data-parallel-size-local", "1",
        "--data-parallel-address", env[f"PD_{upper}_HOST"],
        "--data-parallel-rpc-port", env[f"PD_{upper}_DP_RPC_PORT"],
        "--tensor-parallel-size", env[f"PD_{upper}_TP_SIZE"],
        "--prefill-context-parallel-size", "1",
        "--enable-expert-parallel",
        "--attention_config.indexer_kv_dtype", env["PD_INDEXER_KV_DTYPE"],
        "--no-disable-hybrid-kv-cache-manager",
        "--speculative-config.method", "dspark",
        "--speculative-config.num_speculative_tokens", env["PD_NUM_SPECULATIVE_TOKENS"],
        "--kv-transfer-config.kv_connector", "MooncakeConnectorV2",
        "--kv-transfer-config.kv_connector_extra_config.prefill.dp_size", env["PD_PREFILL_DP_SIZE"],
        "--kv-transfer-config.kv_connector_extra_config.prefill.tp_size", env["PD_PREFILL_TP_SIZE"],
        "--kv-transfer-config.kv_connector_extra_config.decode.dp_size", env["PD_DECODE_DP_SIZE"],
        "--kv-transfer-config.kv_connector_extra_config.decode.tp_size", env["PD_DECODE_TP_SIZE"],
    ]
    if env["PD_KV_CACHE_DTYPE"]:
        args += ["--kv-cache-dtype", env["PD_KV_CACHE_DTYPE"]]
    if int(dp_size) > 1:
        args += ["--data-parallel-rank", str(rank)]
    return args


def expected_argv(env: dict[str, str], role: str, rank: int) -> list[str]:
    if role == "proxy":
        prefiller_ports = [str(int(env["PD_PREFILL_PORT_BASE"]) + index)
                           for index in range(int(env["PD_PREFILL_DP_SIZE"]))]
        decoder_ports = [str(int(env["PD_DECODE_PORT_BASE"]) + index)
                         for index in range(int(env["PD_DECODE_DP_SIZE"]))]
        return [
            env["PD_PROXY_SCRIPT"],
            "--host", env["PD_PROXY_HOST"],
            "--port", env["PD_PROXY_PORT"],
            "--prefiller-hosts", *([env["PD_PREFILL_HOST"]] * len(prefiller_ports)),
            "--prefiller-ports", *prefiller_ports,
            "--decoder-hosts", *([env["PD_DECODE_HOST"]] * len(decoder_ports)),
            "--decoder-ports", *decoder_ports,
            "--log-level", "ERROR",
        ]
    upper = role.upper()
    args = engine_common(env, env[f"PD_{upper}_HOST"], env[f"PD_{upper}_MODEL"],
                         env[f"PD_{upper}_GPU_MEM_UTIL"])
    args += stage_common(env, role, rank)
    args += [
        "--master-port", str(int(env[f"PD_{upper}_MASTER_PORT_BASE"]) + rank),
        "--max-num-seqs", env[f"PD_{upper}_MAX_NUM_SEQS"],
        "--max-num-batched-tokens", env[f"PD_{upper}_MAX_NUM_BATCHED_TOKENS"],
    ]
    if role == "prefill":
        args += [
            "--enforce-eager",
            "--enable-prefix-caching",
            "--kv-transfer-config.kv_role", "kv_producer",
            "--kv-transfer-config.kv_port",
            str(int(env["PD_PREFILL_KV_PORT_BASE"]) + rank * KV_PORT_STRIDE),
            "--additional-config.enable_fused_mc2", "0",
            "--additional-config.multistream_overlap_shared_expert", "true",
            "--additional-config.enable_shared_expert_dp", "false",
            "--additional-config.enable_dsa_cp", "true",
        ]
    else:
        args += [
            "--no-enable-prefix-caching",
            "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
            "--model-loader-extra-config", '{"enable_multithread_load":true,"num_threads":128}',
            "--kv-transfer-config.kv_role", "kv_consumer",
            "--kv-transfer-config.kv_port",
            str(int(env["PD_DECODE_KV_PORT_BASE"]) + rank * KV_PORT_STRIDE),
            "--additional-config.ascend_compilation_config",
            '{"enable_npugraph_ex":true,"enable_static_kernel":false}',
            "--additional-config.multistream_overlap_shared_expert", "true",
            "--additional-config.recompute_scheduler_enable", "true",
        ]
    return args


def expected_environment(env: dict[str, str], role: str, rank: int) -> dict[str, str | None]:
    base = {
        "PYTHONPATH": f"{env['CODEBASE_DIR']}/vllm-ascend:{env['CODEBASE_DIR']}/vllm",
        "VLLM_LOGGING_LEVEL": "ERROR",
    }
    if role == "proxy":
        return base
    stage = role.upper()
    host = env[f"PD_{stage}_HOST"]
    nic = env[f"PD_{stage}_NIC"]
    tp = int(env[f"PD_{stage}_TP_SIZE"])
    offset = int(env["PD_DEVICE_OFFSET"])
    return base | {
        "VLLM_HOST_IP": host,
        "MASTER_ADDR": host,
        "HCCL_IF_IP": host,
        "GLOO_SOCKET_IFNAME": nic,
        "TP_SOCKET_IFNAME": nic,
        "HCCL_SOCKET_IFNAME": nic,
        "ASCEND_RT_VISIBLE_DEVICES": ",".join(str(offset + rank * tp + index) for index in range(tp)),
        "LD_LIBRARY_PATH": f"/usr/local/lib:{env['PD_MOONCAKE_LIB']}",
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_ENGINE_READY_TIMEOUT_S": "1800",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "30000",
        "HCCL_EXEC_TIMEOUT": "204",
        "HCCL_CONNECT_TIMEOUT": "120",
        "HCCL_BUFFSIZE": {"prefill": "1200", "decode": "1800"}[role],
        "HCCL_OP_EXPANSION_MODE": "AIV" if role == "prefill" else None,
        "HCCL_INTRA_ROCE_ENABLE": "1",
        "OMP_PROC_BIND": "false",
        "OMP_NUM_THREADS": "10",
        "TASK_QUEUE_ENABLE": "1",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    }


def check_ports(report: Report, env: dict[str, str]) -> None:
    """No two processes on one host may claim the same port."""
    claims: dict[str, dict[int, str]] = {}

    def claim(host: str, port: int, what: str) -> None:
        table = claims.setdefault(host, {})
        if port in table:
            report.check(False, f"{host}: port {port} is claimed by both {table[port]} and {what}")
        table[port] = what

    claim(env["PD_PROXY_HOST"], int(env["PD_PROXY_PORT"]), "proxy")
    for stage in ("PREFILL", "DECODE"):
        host = env[f"PD_{stage}_HOST"]
        role = stage.lower()
        tp = int(env[f"PD_{stage}_TP_SIZE"])
        claim(host, int(env[f"PD_{stage}_DP_RPC_PORT"]), f"{role} dp rpc")
        for rank in range(int(env[f"PD_{stage}_DP_SIZE"])):
            for base, what in (("PORT", "api"), ("MASTER_PORT", "master")):
                claim(host, int(env[f"PD_{stage}_{base}_BASE"]) + rank, f"{role} rank{rank} {what}")
            kv_base = int(env[f"PD_{stage}_KV_PORT_BASE"]) + rank * KV_PORT_STRIDE
            for index in range(tp):
                claim(host, kv_base + index, f"{role} rank{rank} kv handshake")
    report.notes.append(
        "ports per host: " + ", ".join(f"{host} {len(table)}" for host, table in sorted(claims.items()))
    )


def check_launchers(report: Report, root: Path, env: dict[str, str], bash: str) -> None:
    plan = (
        ("prefill.sh", "prefill", [f"prefill-rank{rank}" for rank in range(int(env["PD_PREFILL_DP_SIZE"]))]),
        ("decode.sh", "decode", [f"decode-rank{rank}" for rank in range(int(env["PD_DECODE_DP_SIZE"]))]),
        ("start_proxy.sh", "proxy", ["proxy"]),
    )
    for script, role, labels in plan:
        objects, stderr = resolve(root, script, bash)
        if not report.check([obj.get("label") for obj in objects] == labels,
                            f"{script}: --dry-run should resolve {labels} ({stderr or 'no output'})"):
            continue
        for rank, (obj, label) in enumerate(zip(objects, labels)):
            got_argv = obj.get("command", [])[1:]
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


def check_parity(report: Report, root: Path, env: dict[str, str], sibling: Path, bash: str) -> None:
    """The engines must run what the edge/cloud package runs, minus LWD."""
    if not report.check((sibling / "env.sh").is_file(), f"parity: {sibling} has no env.sh"):
        return
    sibling_env = parse_env(sibling)
    for mine, theirs in SHARED_CONSTANTS:
        report.check(env.get(mine) == sibling_env.get(theirs),
                     f"parity: {mine}={env.get(mine)!r} but {sibling.name}:{theirs}={sibling_env.get(theirs)!r}")

    for script, sibling_script in (("prefill.sh", "cloud_p.sh"), ("decode.sh", "cloud_d.sh")):
        mine, mine_err = resolve(root, script, bash)
        theirs, theirs_err = resolve(sibling, sibling_script, bash)
        if not report.check(len(mine) > 0 and len(mine) == len(theirs),
                            f"parity: {script} resolved {len(mine)} launch(es) ({mine_err or 'ok'}), "
                            f"{sibling.name}:{sibling_script} resolved {len(theirs)} ({theirs_err or 'ok'})"):
            continue
        for mine_obj, their_obj in zip(mine, theirs):
            label = mine_obj.get("label")
            mine_argv = mine_obj.get("command", [])[1:]
            their_argv = their_obj.get("command", [])[1:]
            # The only non-LWD difference: the API server must be reachable
            # from the proxy's host.
            mine_host = mine_argv[mine_argv.index("--host") + 1] if "--host" in mine_argv else None
            their_host = their_argv[their_argv.index("--host") + 1] if "--host" in their_argv else None
            report.check(mine_host == "0.0.0.0" and their_host == "127.0.0.1",
                         f"parity: {label}: --host is {mine_host!r} here and {their_host!r} in {sibling.name}, "
                         "expected 0.0.0.0 and 127.0.0.1")
            mine_rest = without(mine_argv, "--host")
            their_rest = without(their_argv, "--host", *LWD_ONLY_FLAGS)
            report.check(mine_rest == their_rest,
                         f"parity: {label}: {first_difference(mine_rest, their_rest)} "
                         f"(compared with {sibling.name} after dropping --host and the lwd_config flags)")
            mine_env = mine_obj.get("environment", {})
            their_env = their_obj.get("environment", {})
            for name in sorted(set(mine_env) | set(their_env)):
                if name in LWD_ONLY_ENV or name == "LD_LIBRARY_PATH":
                    continue
                report.check(mine_env.get(name) == their_env.get(name),
                             f"parity: {label}: {name} is {mine_env.get(name)!r}, "
                             f"{sibling.name} has {their_env.get(name)!r}")
    report.notes.append(
        f"parity with {sibling.name}: engine argv and environment compared after dropping "
        "the lwd_config flags, the LWD-only variables and LD_LIBRARY_PATH"
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--sibling", default=None,
                        help=f"edge/cloud package to compare with (default ../{SIBLING})")
    parser.add_argument("--no-dry-run", action="store_true", help="skip resolving the launchers through bash")
    ns = parser.parse_args(argv[1:])
    root = Path(ns.dir).resolve()
    sibling = Path(ns.sibling).resolve() if ns.sibling else root.parent / SIBLING

    report = Report(f"centralized PD, prefill 1 DP x 8 TP, decode 8 DP x 1 TP ({root.name})")
    missing = [name for name in FILES if not (root / name).is_file()]
    if not report.check(not missing, f"missing file(s): {missing}"):
        return report.done()

    crlf = sorted(
        path.name for path in root.iterdir()
        if path.is_file() and path.suffix in TEXT_SUFFIXES and b"\r\n" in path.read_bytes()
    )
    report.check(not crlf, f"CRLF line endings (breaks the host copy): {crlf}")

    env = parse_env(root)
    for name, want in (("PD_PREFILL_DP_SIZE", "1"), ("PD_PREFILL_TP_SIZE", "8"),
                       ("PD_DECODE_DP_SIZE", "8"), ("PD_DECODE_TP_SIZE", "1")):
        report.check(env.get(name) == want, f"env.sh: {name} should be {want}, found {env.get(name)}")

    check_ports(report, env)

    if ns.no_dry_run:
        report.notes.append("launcher and parity checks skipped: --no-dry-run")
    else:
        bash = shutil.which("bash")
        if bash is None:
            report.notes.append("launcher and parity checks skipped: bash not found")
        else:
            check_launchers(report, root, env, bash)
            check_parity(report, root, env, sibling, bash)
    return report.done()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
