# mooncake_p8tp1_d8tp1_248_250：DeepSeek‑V4.1‑Flash 950DT 原生 1P1D 集中式 PD 分离（248 Prefill / 250 Decode）

**集中式 = 没有边端、没有 LWD 控制面**：客户端直接打 proxy；proxy 把每个请求先投给一个 prefill 引擎、再投给一个 decode 引擎。
两端按官网 950DT 1P1D 配方跑 8 DP × 1 TP（EP8），各占本机 8 张卡，P→D 的 KV 走 MooncakeHybridConnector。

```
client ──9060──▶ LB proxy（248，CPU）  vllm-ascend 的 load_balance_proxy_server_example.py
                   ├── prefill  248  8 DP × 1 TP  NPU 0-7  API 7100-7107  kv_producer 28010-28017
                   └── decode   250  8 DP × 1 TP  NPU 0-7  API 7100-7107  kv_consumer 29010 起（只连不绑）
                          KV：MooncakeHybridConnector P→D
```

目录名 = `{方案}_p{P的DP}tp{P的TP}_d{D的DP}tp{D的TP}_{P主机}_{D主机}`。

本包和 [`../dsv41_p8tp1_d8tp1_248_250`](../dsv41_p8tp1_d8tp1_248_250) 用同一批主机、卡和端口，**两包不能同时跑**。区别在写法：
本包按 `mooncake_*` 集中式包的骨架重写（常量布局、公共函数、按 rank 拉起、`--dry-run`、日志），引擎参数与环境变量以官网 §5.2.1 为准，JSON 参数原样照搬。

## 1. 拓扑

| 角色 | 主机 | 卡 | 并行 | 端口 |
| --- | --- | --- | --- | --- |
| proxy | `76.76.26.248` | — | — | **9060**（客户端入口） |
| prefill | `76.76.26.248` | NPU `0-7`（每 rank 1 张） | **8 DP × 1 TP / EP8** | API 7100-7107、DP rpc 12321、KV 28010-28017 |
| decode | `76.76.26.250` | NPU `0-7`（每 rank 1 张） | **8 DP × 1 TP / EP8** | API 7100-7107、DP rpc 12321、KV 29010 起（只连不绑） |

- 模型：248、250 都是 `/weight/DeepSeek-V4.1-Flash-1214`。950DT 要用官方原始 **MXFP** checkpoint（`--quantization deepseek_v4_fp8`）；路径不同时用 `PD_PREFILL_MODEL` / `PD_DECODE_MODEL` 覆盖。
- 网卡：两机都是 `enp145s0f0`（Gloo / TP / HCCL socket）。
- 每个 DP rank 是一个独立的 `vllm serve` 进程：rank r 用卡 `r`、API 端口 `7100+r`；proxy 给每个 rank 配一个端点（8P + 8D）。
- P、D 是不同主机上的独立 DP group，所以两端可以复用同一个 DP rpc 端口 `12321`。
- 引擎 API 绑本机服务 IP（官网写法 `--host "$local_ip"`），proxy 跨机访问 250 的 decode。

## 2. 文件

| 文件 | 作用 |
| --- | --- |
| `env.sh` | 全部常量、官网配方的运行时环境、按角色（prefill / decode）选 IP / 网卡、启动前端口检查、`--dry-run`、按 rank 拉起并等待 |
| `prefill.sh` | prefill 引擎（248，NPU 0-7），拉起 8 个 rank 进程 |
| `decode.sh` | decode 引擎（250，NPU 0-7），拉起 8 个 rank 进程 |
| `start_proxy.sh` | 按路径调用 vllm-ascend 的 `examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py`；默认先等全部 16 个后端可读 |
| `check_configs.sh` | 静态自检（拉起**前**）：语法、行尾、17 条 dry-run 的完整命令行与环境、JSON、同机端口占用、proxy 端点映射 |
| `verify_dp.sh` | 只读自检（拉起**后**）：按主机自动判角色，查引擎 / worker 进程数、API 端口、KV 握手端口、一次真实请求 |
| `.gitattributes` / `.gitignore` | 强制 LF 行尾；运行产生的 `logs/` 不入库 |

## 3. 启动

把整个目录拷到两台机器（248、250）的**同一路径**（`/vllm-workspace` 下要有 `vllm/`、`vllm-ascend/`），在已加载 CANN 的容器里执行。每个服务占一个前台终端。

```bash
# 0) 可选：先过静态自检（不占 NPU；任一机执行）
bash check_configs.sh

# 1) 250 · Decode（8 个 rank 在同一个终端里）
bash decode.sh

# 2) 248 · Prefill，可以与 Decode 同时加载
bash prefill.sh

# 3) 248 另一终端 · Proxy（默认会等 16 个引擎全部就绪）
bash start_proxy.sh
```

自测：

```bash
curl --noproxy '*' -sS http://76.76.26.248:9060/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv41","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"temperature":0,"max_tokens":32}'
```

`--dry-run` 只打印将要执行的命令行与关键环境变量（每个 rank 一行 JSON），不启动任何进程：`bash prefill.sh --dry-run`（8 行）、`bash decode.sh --dry-run`（8 行）、`bash start_proxy.sh --dry-run`（1 行）。

**日志**：`logs/{proxy,prefill-rank0..7,decode-rank0..7}.log`，每份的第一行是实际执行的命令。按 Ctrl+C 停止对应前台进程组。

**拉起后的自检**（只读，不启停进程）：

```bash
bash verify_dp.sh                 # 自动判定本机角色（248 = prefill + proxy，250 = decode）
bash verify_dp.sh --role proxy    # 只查一个角色（proxy / prefill / decode）
bash verify_dp.sh --quick         # 跳过最后那次真实请求
```

## 4. 参数来源

引擎的命令行、并行度、端口和环境变量取自 vllm-ascend 的 DeepSeek‑V4.1‑Flash **950DT 1P1D 配方**
（`docs/source/tutorials/models/DeepSeek-V4.1-Flash.md` §5.2.1 "DP8 Prefill and DP8 Decode"；官网
<https://docs.vllm.ai/projects/ascend/zh-cn/v0.30.0/tutorials/models/DeepSeek-V4.1-Flash.html>）。
JSON 形式的参数（`--engram-config`、`--speculative-config`、`--additional-config`、`--kv-transfer-config`、`--compilation-config`）按官网原样写，只把其中的数字换成 `env.sh` 的常量。

与官网配方的差别只有四处：

| 项 | 官网 §5.2.1 | 本包 | 说明 |
| --- | --- | --- | --- |
| 拉起方式 | `launch_online_dp.py` + `run_dp_template.sh` | shell 循环（`pd_run_ranks`） | 同样是每 rank 一个进程；`vllm serve` 写成 `python -m vllm.entrypoints.cli.main serve`，与 30rc_1124 各包一致 |
| KV 基端口 | 26010 / 27010 | **28010 / 29010** | 8 卡节点的 AscendDirectTransport 随机占用 20000-27999（通用 PD 指南），官网基端口落在该段，可能间歇 `ZMQError: Address already in use` |
| proxy 端口 | 1999 | **9060** | 沿用 248 上对外服务的端口 |
| `HCCL_INTRA_ROCE_ENABLE` | 不设置 | 显式 `unset` | Ascend 950PR/950DT 不支持该变量，误设会让 HCCL 选到无效配置地址 |

没有引入官网未设置的变量：`PYTHONPATH`、`MASTER_ADDR`、`LD_LIBRARY_PATH`、`VLLM_LOGGING_LEVEL`、`VLLM_WORKER_MULTIPROC_METHOD`、`VLLM_ENGINE_READY_TIMEOUT_S`、`TASK_QUEUE_ENABLE` 都不由脚本赋值，容器里已有的值原样继承。也没有 30rc_1124 旧包里的 A3 参数（`--quantization ascend`、`--seed`、`--safetensors-load-strategy lazy`、`--async-scheduling`、fused MC2 等）。

关键参数（严格对应官网 §5.2.1）：

| 项 | Prefill | Decode |
| --- | --- | --- |
| DP / TP / EP | 8 / 1 / 8 | 8 / 1 / 8 |
| `max-model-len` | 1048576 | 1048576 |
| `max-num-batched-tokens` | **4096** | **1024** |
| `max-num-seqs` | **16** | **64** |
| `gpu-memory-utilization` | **0.90** | **0.92** |
| prefix caching | 开启 | 开启 |
| 图模式 | `--enforce-eager` | `FULL_DECODE_ONLY` |
| DSpark 5 token | draft `enforce_eager:true` | draft `enforce_eager:false` |
| `multistream_engram_overlap` | `false` | `true` |
| Decode 专属 | — | `combine_quant_mode:4`、`scheduler_config.recompute_scheduler_enable:true` |
| HCCL | `CCU_SCHED`、buffer `1024` | `CCU_SCHED`、buffer `1600` |

两端共有：MooncakeHybridConnector、`block-size 128`、Engram `cpu_offload + dp_shared_memory`、三个 `deepseek_v41` tokenizer/parser 参数、
`enable_cpu_binding`、`multistream_overlap_shared_expert`、`multistream_dsv4_dsa_overlap`、`VLLM_USE_V2_MODEL_RUNNER=1`、
`ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`（默认 UB，不需要 RoCE endpoint 文件）、`HCCL_CONNECT_TIMEOUT=1200`、`HCCL_EXEC_TIMEOUT=2040`、
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000`、`OMP_PROC_BIND=false`、`OMP_NUM_THREADS=10`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`。

## 5. 需要注意的

1. **KV 端口**：prefill 的 8 个 rank 共用基端口 28010，连接器按 `kv_port + DP rank × TP` 派生握手端口，实际绑定 28010-28017；decode 只连不绑，29010 起只是声明。同角色所有 rank 必须用同一个基端口，两端的 `prefill` / `decode` 拓扑值必须一致（`check_configs.sh` 会校验）。
2. **Engram 共享内存**：`dp_shared_memory` 让本机 8 个 DP rank 共享主机内存里的 Engram 表，容器要有足够的共享内存（官网 950DT 容器用 `--shm-size=512g`）和主机内存。
3. **proxy 等待**：`start_proxy.sh` 默认轮询全部 16 个 `/v1/models`（超时 `PD_PROXY_WAIT_S=36000` 秒），后端已就绪时立即通过；`PD_SKIP_BACKEND_WAIT=1` 跳过等待。
4. **rank 失败不会自动停其他 rank**：任一 rank 非零退出时，脚本等其余 rank 结束后以 1 退出（`mooncake_*` 包的行为）。
5. **两包不能同时跑**：与 `../dsv41_p8tp1_d8tp1_248_250` 共用主机、卡和端口。
6. **未设置日志级别**：官网配方不设 `VLLM_LOGGING_LEVEL`，日志按 vLLM 默认级别输出，`Application startup complete.` 会出现在各 rank 的日志里。

## 6. 可调项

`env.sh` 里的常量都可以提前 export 覆盖（`PD_PREFILL_HOST`、`PD_*_PORT_BASE`、`PD_DEVICE_OFFSET`、`PD_*_MODEL`、`PD_PROXY_SCRIPT`、`PD_PROXY_WAIT_S` 等），`check_configs.sh` 按同样的覆盖值校验。改主机或 DP/TP 后，按仓规范同步改目录名。

运行时环境变量（`HCCL_*`、`OMP_*`、`VLLM_*`）按官网配方无条件赋值，外部同名变量不会生效。

## 7. 本目录做过的校验

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| Shell 语法与行尾 | `bash -n` × 6；检查 6 个 shell 文件是否含 CR | PASS，全部 LF |
| `check_configs.sh` | 在本包上运行（实际执行 8P + 8D + 1 Proxy 的 dry-run） | PASS：`ALL CHECKS PASSED` |
| 改错拦截 | 在副本上分别改错 10 处：decode KV 基端口、decode draft `enforce_eager`、prefill `HCCL_BUFFSIZE`、proxy `--host`、prefill API 端口算式、Engram `dp_shared_memory`、`VLLM_USE_V2_MODEL_RUNNER`、删掉 `--enforce-eager`、导出 `HCCL_INTRA_ROCE_ENABLE`、decode 批量 token 取错 | 10/10 被拦下 |
| 外部变量与覆盖项 | 带 `LD_LIBRARY_PATH` / `PYTHONPATH` / `VLLM_LOGGING_LEVEL` / `HCCL_INTRA_ROCE_ENABLE` / `HCCL_BUFFSIZE` 外部值运行；再覆盖 `PD_DECODE_KV_PORT_BASE` / `PD_PROXY_PORT` 运行；再把 `PD_PREFILL_KV_PORT_BASE` 覆盖到 26010 | 前两者 PASS（官网未设置的变量只提示，`HCCL_INTRA_ROCE_ENABLE` 与 `HCCL_BUFFSIZE` 被脚本覆盖）；后者被拦下 |
| 拉起路径 | 用只记录、不执行的 shim 真实执行三个脚本（不启动 vLLM） | 8 + 8 + 1 次调用、17 份日志（首行是各自的命令），退出码均为 0 |
| `verify_dp.sh` | 三种角色各跑一次（没有引擎在运行） | 无运行时错误，全部报 FAIL（符合预期）；`--role auto` 在非 248/250 的主机上以 2 退出并提示显式指定角色 |

校验在 Windows + Git Bash 上完成（Python 3.12.14，`PD_PYTHON` 指向它），未读取权重、未占用 NPU。ShellCheck 未安装，因此没有执行 ShellCheck。

**没有做的**（需要真机）：在 248/250 的 NPU 上真正拉起；16 个引擎的就绪时间；MooncakeHybridConnector 的实际 KV 握手；Engram 表在主机内存中的实际占用；proxy 两跳与端到端正确性。
