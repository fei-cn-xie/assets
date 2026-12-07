#!/usr/bin/env python3
"""GSM8K accuracy against edge 0 of the two-edge PD package (76.76.26.194:8510).

What it measures
    GSM8K accuracy, 4-shot CoT chat prompt, the first 300 test questions, sent to
    http://76.76.26.194:8510/v1/chat/completions as model "qwen3.6" with
    batch_size=20, request_rate=1 (one request per second), max_out_len=2048 and
    temperature=0.01. The sibling file gsm8k-accuracy-194-8511.py is identical
    except for the port, so the two edges can be compared row by row.

How to run (either way gives the same run)
    python3 gsm8k-accuracy-194-8510.py              # preflight, then run `ais_bench` on this file
    python3 gsm8k-accuracy-194-8510.py -- --debug   # everything after `--` is forwarded to ais_bench
    ais_bench gsm8k-accuracy-194-8510.py            # AISBench loads this file as a custom config

    Run it on the bench server (the one that can reach 76.76.26.194 and has
    AISBench installed), not on the deployment hosts. Do NOT run the two edges at
    the same time: they share one cloud, and queueing would only make the run
    slower without changing the score.

Knobs (environment variables, all optional)
    LWD_ACC_HOST            76.76.26.194        edge host
    LWD_ACC_MODEL           qwen3.6             the edge's --served-model-name
    LWD_ACC_TEST_RANGE      [0:300]             reader_cfg.test_range; empty = whole test split
    LWD_ACC_BATCH_SIZE      20                  max concurrent requests
    LWD_ACC_REQUEST_RATE    1                   requests per second; decimals are fine (0.5 = one
                                                request every 2 s, 0.2 = every 5 s); 0, or anything
                                                below 0.001, means no pacing at all (everything is
                                                sent at once, still bounded by batch_size).
                                                AISBench validates it as a number in [0, 64000].
    LWD_ACC_MAX_OUT_LEN     2048                max_tokens per answer
    LWD_ACC_TEMPERATURE     0.01
    LWD_ACC_WORK_DIR        outputs/gsm8k-acc-194-8510/   results and logs, relative to CWD
    LWD_ACC_DATASET_DIR     (unset)             absolute gsm8k directory; default is AISBench's own
                                                lookup: <package root>/ais_bench/datasets/gsm8k
                                                (or $AIS_BENCH_DATASETS_CACHE/ais_bench/datasets/gsm8k)
    LWD_ACC_WAIT_S          0                   poll the edge port for this long before giving up
    LWD_ACC_SKIP_PREFLIGHT  0                   1 = skip the dataset / endpoint checks

Results
    <work_dir>/<timestamp>/summary/summary_<timestamp>.{csv,md,txt}   the accuracy table
    <work_dir>/<timestamp>/predictions/<model abbr>/<dataset abbr>.json   every raw answer
    <work_dir>/<timestamp>/results/<model abbr>/<dataset abbr>.json       per-question scores

Note on the answer length: the model config strips the reasoning block before
scoring (pred_postprocessor=extract_non_reasoning_content). If qwen3.6 answers
in thinking mode and 2048 tokens cut the answer off, raise LWD_ACC_MAX_OUT_LEN;
a truncated answer scores as wrong.
"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from mmengine.config import read_base

# --------------------------------------------------------------------- knobs
EDGE_HOST = os.environ.get("LWD_ACC_HOST", "76.76.26.194")
EDGE_PORT = 8510
EDGE_ABBR = "edge0-8510"
MODEL = os.environ.get("LWD_ACC_MODEL", "qwen3.6")
TEST_RANGE = os.environ.get("LWD_ACC_TEST_RANGE", "[0:300]")
BATCH_SIZE = int(os.environ.get("LWD_ACC_BATCH_SIZE", "20"))
REQUEST_RATE = float(os.environ.get("LWD_ACC_REQUEST_RATE", "1"))
if REQUEST_RATE.is_integer():
    REQUEST_RATE = int(REQUEST_RATE)
MAX_OUT_LEN = int(os.environ.get("LWD_ACC_MAX_OUT_LEN", "2048"))
TEMPERATURE = float(os.environ.get("LWD_ACC_TEMPERATURE", "0.01"))
WORK_DIR = os.environ.get("LWD_ACC_WORK_DIR", "outputs/gsm8k-acc-194-8510/")
DATASET_DIR = os.environ.get("LWD_ACC_DATASET_DIR", "")

# --------------------------------------------- AISBench custom config
# Read by mmengine when `ais_bench <this file>` loads it: models, datasets,
# summarizer and work_dir are the four top-level names AISBench consumes.
with read_base():
    from ais_bench.benchmark.configs.summarizers.example import summarizer
    from ais_bench.benchmark.configs.datasets.gsm8k.gsm8k_gen_4_shot_cot_chat_prompt import (
        gsm8k_datasets as datasets,
    )
    from ais_bench.benchmark.configs.models.vllm_api.vllm_api_general_chat import (
        models as vllm_api_general_chat,
    )

models = vllm_api_general_chat
models[0]["abbr"] = EDGE_ABBR
models[0]["model"] = MODEL
models[0]["host_ip"] = EDGE_HOST
models[0]["host_port"] = EDGE_PORT
models[0]["request_rate"] = REQUEST_RATE
models[0]["batch_size"] = BATCH_SIZE
models[0]["max_out_len"] = MAX_OUT_LEN
models[0]["generation_kwargs"] = dict(temperature=TEMPERATURE, ignore_eos=False)

RANGE_TAG = TEST_RANGE.strip("[]").replace(":", "_") if TEST_RANGE else "full"
datasets[0]["abbr"] = f"gsm8k_4shot_cot_{RANGE_TAG}"
if TEST_RANGE:
    datasets[0]["reader_cfg"]["test_range"] = TEST_RANGE
if DATASET_DIR:
    datasets[0]["path"] = DATASET_DIR

work_dir = WORK_DIR


# -------------------------------------------------------------------- runner
# Only reached when the file is executed directly; mmengine imports it under
# another module name, so this block is invisible to `ais_bench`.
if __name__ == "__main__":
    GSM8K_URL = "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/gsm8k.zip"

    def fail(message):
        print(f"[acc] {message}", file=sys.stderr)
        raise SystemExit(2)

    def aisbench_root():
        """Where AISBench resolves a relative dataset path from.

        Mirrors ais_bench/benchmark/datasets/utils/datasets.py::get_data_path:
        the directory that contains the `ais_bench` package, or
        $AIS_BENCH_DATASETS_CACHE when that is set.
        """
        import ais_bench

        package_root = os.path.dirname(os.path.dirname(os.path.abspath(ais_bench.__file__)))
        return os.environ.get("AIS_BENCH_DATASETS_CACHE") or package_root

    def wait_for_port(host, port, wait_s):
        deadline = time.monotonic() + max(0, wait_s)
        last_error = ""
        while True:
            try:
                with socket.create_connection((host, port), timeout=3):
                    return True, ""
            except OSError as exc:
                last_error = repr(exc)
                if time.monotonic() >= deadline:
                    return False, last_error
                print(f"[acc] {host}:{port} not up yet ({exc}); the edge may still be "
                      "loading (up to 605 s per LWD link)")
                time.sleep(5)

    if os.environ.get("LWD_ACC_SKIP_PREFLIGHT", "0") != "1":
        try:
            root = aisbench_root()
        except ImportError as exc:
            fail(
                f"AISBench is not importable on this server ({exc}). Install it first:\n"
                "    cd <benchmark checkout> && pip3 install -e ./ --use-pep517\n"
                "    pip3 install -r requirements/api.txt      # service (API) backends\n"
                "    ais_bench -h                              # must print the CLI help"
            )
        gsm8k_dir = DATASET_DIR or os.path.join(root, "ais_bench", "datasets", "gsm8k")
        if not os.path.isfile(os.path.join(gsm8k_dir, "test.jsonl")):
            fail(
                f"GSM8K is not deployed: {gsm8k_dir}/test.jsonl is missing.\n"
                "Download it into the AISBench datasets directory:\n"
                f"    cd {os.path.join(root, 'ais_bench', 'datasets')}\n"
                f"    wget {GSM8K_URL}\n"
                "    unzip gsm8k.zip && rm gsm8k.zip\n"
                "    ls gsm8k/   # test.jsonl test_socratic.jsonl train.jsonl train_socratic.jsonl\n"
                "or point LWD_ACC_DATASET_DIR at an existing copy."
            )

        reachable, last_error = wait_for_port(
            EDGE_HOST, EDGE_PORT, int(os.environ.get("LWD_ACC_WAIT_S", "0"))
        )
        if not reachable:
            fail(
                f"edge {EDGE_HOST}:{EDGE_PORT} is not reachable ({last_error}).\n"
                f"    ss -lntp | grep {EDGE_PORT}          # on 194: is the edge listening?\n"
                f"    curl -sS -m 3 http://{EDGE_HOST}:{EDGE_PORT}/v1/models\n"
                "    env | grep -i proxy                   # a proxy would hijack the request\n"
                "The edge binds its port only after the engine is ready, so right after a "
                "restart wait or set LWD_ACC_WAIT_S=900."
            )
        # Bypass http_proxy/HTTPS_PROXY on purpose: urllib would otherwise send
        # the request to the proxy and report the proxy's error, not the edge's.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(f"http://{EDGE_HOST}:{EDGE_PORT}/v1/models", timeout=10) as response:
                served = json.loads(response.read().decode("utf-8"))
            ids = [item.get("id") for item in served.get("data", [])]
            print(f"[acc] endpoint ok; served models: {ids}")
            if MODEL not in ids:
                print(f"[acc] WARNING: {MODEL!r} is not in the served list; "
                      "set LWD_ACC_MODEL to the edge's --served-model-name")
        except (urllib.error.URLError, OSError, ValueError) as exc:
            fail(f"GET /v1/models on {EDGE_HOST}:{EDGE_PORT} failed: {exc!r}")

    print(
        f"[acc] target={EDGE_HOST}:{EDGE_PORT} model={MODEL} dataset=gsm8k_4shot_cot "
        f"range={TEST_RANGE or 'full'} batch_size={BATCH_SIZE} request_rate={REQUEST_RATE} "
        f"max_out_len={MAX_OUT_LEN} temperature={TEMPERATURE} work_dir={WORK_DIR}"
    )
    extra = sys.argv[1:]
    if extra and extra[0] == "--":
        extra = extra[1:]
    exe = subprocess.run(["which", "ais_bench"], capture_output=True, text=True).stdout.strip()
    command = [exe or sys.executable] + ([] if exe else ["-m", "ais_bench.benchmark.cli.main"])
    command += [os.path.abspath(__file__)] + extra
    print("[acc] running:", " ".join(command), flush=True)
    raise SystemExit(subprocess.call(command))
