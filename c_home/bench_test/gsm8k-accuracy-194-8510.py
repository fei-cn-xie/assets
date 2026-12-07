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

Why this file has no `import` statement
    AISBench loads a custom config with mmengine's `Config.fromfile`, which first
    scans the file's AST (`Config._is_lazy_import`, mmengine 0.10.7
    config.py:1659-1696). ONE `import` / `from ... import` of a non-builtin
    module, one relative import, or ANY `with` statement switches it to
    lazy-import parsing; there every imported name becomes a `LazyObject`
    placeholder and calling it raises `RuntimeError` (utils.py:425-468). That is
    what `os.environ.get(...)` hit when this file still used `import os` +
    `with read_base():`. mmengine's eager path (config.py:915-925) also executes
    the file in a namespace that has no `__name__`.

    So this file deliberately:
      * loads every module with `__import__("...")` -- no import statement,
      * uses try/finally instead of `with`,
      * tests `globals().get("__name__", "")` instead of `__name__`.
    With those three rules mmengine takes the eager path and simply executes the
    file as an ordinary Python module, so the knobs, the dataset lookup and the
    runner below all work. Keep it that way when editing.

Dataset
    GSM8K, expected at /datasets/gsm8k. AISBench reads train.jsonl and test.jsonl
    (ais_bench/benchmark/datasets/gsm8k.py:29-30); the two *_socratic.jsonl files
    are fetched only for parity with the opencompass mirror and are unused.
    When the files are missing the preflight prints the download commands: the
    four files from the official GitHub repo first, the opencompass zip as the
    fallback.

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
    LWD_ACC_DATASET_ROOT    /datasets           dataset root; gsm8k is looked up at <root>/gsm8k,
                                                then at <root> itself
    LWD_ACC_DATASET_DIR     (unset)             exact gsm8k directory; skips the lookup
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

# --------------------------------------------------------------------- knobs
os = __import__("os")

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
DATASET_ROOT = os.environ.get("LWD_ACC_DATASET_ROOT", "/datasets")
DATASET_DIR = os.environ.get("LWD_ACC_DATASET_DIR", "")

# Official repo (default branch `master`, archived read-only). The opencompass zip
# carries the same four files and stays as the fallback when GitHub is unreachable.
GSM8K_FILES = ("train.jsonl", "test.jsonl", "train_socratic.jsonl", "test_socratic.jsonl")
GSM8K_GITHUB_RAW = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data"
)
GSM8K_OSS_ZIP = "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/gsm8k.zip"

# --------------------------------------------- AISBench custom config
# models, datasets, summarizer and work_dir are the four top-level names
# AISBench consumes; see the "Why this file has no import statement" note above
# for why these three imports go through __import__().
try:
    summarizer = __import__(
        "ais_bench.benchmark.configs.summarizers.example", fromlist=["summarizer"]
    ).summarizer
    datasets = __import__(
        "ais_bench.benchmark.configs.datasets.gsm8k.gsm8k_gen_4_shot_cot_chat_prompt",
        fromlist=["gsm8k_datasets"],
    ).gsm8k_datasets
    vllm_api_general_chat = __import__(
        "ais_bench.benchmark.configs.models.vllm_api.vllm_api_general_chat",
        fromlist=["models"],
    ).models
except ImportError as exc:  # only reachable when this file is executed directly
    if globals().get("__name__", "") == "__main__":
        raise SystemExit(
            f"[acc] AISBench is not importable on this server ({exc}). Install it first:\n"
            "    cd <benchmark checkout> && pip3 install -e ./ --use-pep517\n"
            "    pip3 install -r requirements/api.txt      # service (API) backends\n"
            "    ais_bench -h                              # must print the CLI help"
        )
    raise


def _has_gsm8k(path):
    """AISBench loads both splits (gsm8k.py:29-30), so both files must exist."""
    return all(os.path.isfile(os.path.join(path, name)) for name in ("train.jsonl", "test.jsonl"))


def _gsm8k_dir():
    """Where the GSM8K files are, in priority order:

    1. LWD_ACC_DATASET_DIR                              exact directory
    2. $AIS_BENCH_DATASETS_CACHE/ais_bench/datasets/gsm8k   AISBench's own cache override
    3. <LWD_ACC_DATASET_ROOT>/gsm8k, then <LWD_ACC_DATASET_ROOT>   default: /datasets
    4. <ais_bench package root>/ais_bench/datasets/gsm8k    AISBench's own default

    Returns the first candidate holding train.jsonl + test.jsonl; when none does,
    the directory the download instructions create (<root>/gsm8k by default).
    """
    candidates = []
    if DATASET_DIR:
        candidates.append(DATASET_DIR)
    cache = os.environ.get("AIS_BENCH_DATASETS_CACHE")
    if cache:
        candidates.append(os.path.join(cache, "ais_bench", "datasets", "gsm8k"))
    candidates.append(os.path.join(DATASET_ROOT, "gsm8k"))
    candidates.append(DATASET_ROOT)
    try:
        ais_bench = __import__("ais_bench")
        package_root = os.path.dirname(os.path.dirname(os.path.abspath(ais_bench.__file__)))
        candidates.append(os.path.join(package_root, "ais_bench", "datasets", "gsm8k"))
    except ImportError:
        pass
    for path in candidates:
        if _has_gsm8k(path):
            return path
    return candidates[0] if DATASET_DIR else os.path.join(DATASET_ROOT, "gsm8k")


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
datasets[0]["path"] = _gsm8k_dir()

work_dir = WORK_DIR


# -------------------------------------------------------------------- runner
# Only reached when the file is executed directly; mmengine never sets
# __name__ to "__main__" (its eager path has no __name__ at all).
if globals().get("__name__", "") == "__main__":
    json = __import__("json")
    socket = __import__("socket")
    subprocess = __import__("subprocess")
    sys = __import__("sys")
    time = __import__("time")
    urllib_request = __import__("urllib.request", fromlist=["request"])
    urllib_error = __import__("urllib.error", fromlist=["error"])

    def fail(message):
        print(f"[acc] {message}", file=sys.stderr)
        raise SystemExit(2)

    def wait_for_port(host, port, wait_s):
        deadline = time.monotonic() + max(0, wait_s)
        last_error = ""
        while True:
            connection = None
            try:
                connection = socket.create_connection((host, port), timeout=3)
                return True, ""
            except OSError as exc:
                last_error = repr(exc)
                if time.monotonic() >= deadline:
                    return False, last_error
                print(f"[acc] {host}:{port} not up yet ({exc}); the edge may still be "
                      "loading (up to 605 s per LWD link)")
                time.sleep(5)
            finally:
                if connection is not None:
                    connection.close()

    if os.environ.get("LWD_ACC_SKIP_PREFLIGHT", "0") != "1":
        gsm8k_dir = _gsm8k_dir()
        if not _has_gsm8k(gsm8k_dir):
            target = DATASET_DIR or os.path.join(DATASET_ROOT, "gsm8k")
            fail(
                f"GSM8K is not deployed: {gsm8k_dir} needs train.jsonl and test.jsonl.\n"
                "Download it from GitHub (official repo, four files, about 11 MB):\n"
                f"    mkdir -p {target} && cd {target}\n"
                f"    for f in {' '.join(GSM8K_FILES)}; do\n"
                f"        wget -O \"$f\" \"{GSM8K_GITHUB_RAW}/$f\""
                f" || curl -fL -o \"$f\" \"{GSM8K_GITHUB_RAW}/$f\"\n"
                "    done\n"
                "    ls -l      # train.jsonl test.jsonl train_socratic.jsonl test_socratic.jsonl\n"
                "If GitHub is unreachable, use the opencompass mirror (zip, same files):\n"
                f"    cd {DATASET_ROOT}\n"
                f"    wget {GSM8K_OSS_ZIP}\n"
                "    unzip gsm8k.zip && rm gsm8k.zip\n"
                "or point LWD_ACC_DATASET_DIR at an existing copy."
            )
        print(f"[acc] dataset: {gsm8k_dir}")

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
        opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
        response = None
        try:
            response = opener.open(f"http://{EDGE_HOST}:{EDGE_PORT}/v1/models", timeout=10)
            served = json.loads(response.read().decode("utf-8"))
            ids = [item.get("id") for item in served.get("data", [])]
            print(f"[acc] endpoint ok; served models: {ids}")
            if MODEL not in ids:
                print(f"[acc] WARNING: {MODEL!r} is not in the served list; "
                      "set LWD_ACC_MODEL to the edge's --served-model-name")
        except (urllib_error.URLError, OSError, ValueError) as exc:
            fail(f"GET /v1/models on {EDGE_HOST}:{EDGE_PORT} failed: {exc!r}")
        finally:
            if response is not None:
                response.close()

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
