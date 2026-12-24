# central_dsv4_p1tp8_d8tp1_248_250：DeepSeek‑V4‑Flash‑0731 950DT 集中式 PD 分离（248 Prefill TP8 / 250 Decode DP8）

**集中式 = 没有边端、没有 LWD 控制面**：客户端直接打 proxy；proxy 把每个请求先投给 prefill 引擎、再投给一个 decode 引擎。
Prefill 是 1 个 TP8 引擎，Decode 是 8 个 DP rank（各 1 张卡），P→D 的 KV 走 MooncakeConnectorV2。

```
client ──9060──▶ LB proxy（248，CPU）  vllm-ascend 的 load_balance_proxy_server_example.py
                   ├── prefill  248  1 DP × 8 TP  NPU 0-7  API 9000       kv_producer 36010-36018
                   └── decode   250  8 DP × 1 TP  NPU 0-7  API 9100-9107  kv_consumer 37010-37025
                          KV：MooncakeConnectorV2 P→D
```

目录名 = `{方案}_{模型}_p{P的DP}tp{P的TP}_d{D的DP}tp{D的TP}_{P主机}_{D主机}`。

## 1. 拓扑

| 角色 | 主机 | 卡 | 并行 | 端口 |
| --- | --- | --- | --- | --- |
| proxy | `76.76.26.248` | — | — | **9060**（客户端入口） |
| prefill | `76.76.26.248` | NPU `0-7`（一个引擎全用） | **1 DP × 8 TP / EP8** | API 9000、DP rpc 12321、torch master 29525、KV 36010-36018 |
| decode | `76.76.26.250` | NPU `0-7`（每 rank 1 张） | **8 DP × 1 TP / EP8** | API 9100-9107、DP rpc 12325、torch master 29526、KV 37010-37025 |

- 模型：248、250 都是 `/weight/DeepSeek-V4-Flash-0731`。950DT 用官方原版 checkpoint（不是 `w8a8` / `w4a4c8`）；路径不同时用 `PD_PREFILL_MODEL` / `PD_DECODE_MODEL` 覆盖。
- 网卡：两机都是 `enp145s0f0`（Gloo / TP / HCCL socket）。
- Prefill 阶段只有一个 `vllm serve` 进程（TP8）；Decode 每个 DP rank 一个独立进程：rank r 用卡 `r`、API 端口 `9100+r`；proxy 给每个 rank 配一个端点（1P + 8D）。
- P、D 是不同主机上的独立 DP group。
- 引擎 API 绑本机服务 IP，proxy 跨机访问 250 的 decode。
- KV 端口：MooncakeConnectorV2 每个实例从 `kv_port` 起占 `DP×PP×PCP×TP` 个 worker 握手端口，再加 `DP` 个调度控制端口（本包 PCP = PP = 1），所以 P 是 36010-36018、D 是 37010-37025。

## 2. 文件

| 文件 | 作用 |
| --- | --- |
| `env.sh` | 全部常量、参考脚本的运行时环境、按角色（prefill / decode）选 IP / 网卡、启动前端口检查、`--dry-run`、按 rank 拉起并等待 |
| `prefill.sh` | prefill 引擎（248，NPU 0-7），拉起 1 个 TP8 进程 |
| `decode.sh` | decode 引擎（250，NPU 0-7），拉起 8 个 rank 进程 |
| `start_proxy.sh` | 按路径调用 vllm-ascend 的 `examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py`；默认先等全部 9 个后端可读 |
| `check_configs.sh` | 静态自检（拉起**前**）：语法、行尾、10 条 dry-run 的完整命令行与环境、JSON、同机端口占用、proxy 端点映射 |
| `verify_dp.sh` | 只读自检（拉起**后**）：按主机自动判角色，查引擎 / worker 进程数、API 端口、KV 端口、一次真实请求 |
| `.gitattributes` / `.gitignore` | 强制 LF 行尾；运行产生的 `logs/` 不入库 |

## 3. 启动

把整个目录拷到两台机器（248、250）的**同一路径**（`/vllm-workspace` 下要有 `vllm/`、`vllm-ascend/`），在已加载 CANN 的容器里执行。每个服务占一个前台终端。

```bash
# 0) 可选：先过静态自检（不占 NPU；任一机执行）
bash check_configs.sh

# 1) 250 · Decode（8 个 rank 在同一个终端里）
bash decode.sh

# 2) 248 · Prefill（1 个 TP8 引擎），可以与 Decode 同时加载
bash prefill.sh

# 3) 248 另一终端 · Proxy（默认会等 9 个引擎全部就绪）
bash start_proxy.sh
```

自测：

```bash
curl --noproxy '*' -sS http://76.76.26.248:9060/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv4","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"temperature":0,"max_tokens":32}'
```

`--dry-run` 只打印将要执行的命令行与关键环境变量（每个 rank 一行 JSON），不启动任何进程：`bash prefill.sh --dry-run`（1 行）、`bash decode.sh --dry-run`（8 行）、`bash start_proxy.sh --dry-run`（1 行）。

**日志**：`logs/{proxy,prefill-rank0,decode-rank0..7}.log`，每份的第一行是实际执行的命令。按 Ctrl+C 停止对应前台进程组。

**拉起后的自检**（只读，不启停进程）：

```bash
bash verify_dp.sh                 # 自动判定本机角色（248 = prefill + proxy，250 = decode）
bash verify_dp.sh --role proxy    # 只查一个角色（proxy / prefill / decode）
bash verify_dp.sh --quick         # 跳过最后那次真实请求
```

## 4. 参数来源

- **结构**（proxy 先 P 后 D；没有边端、没有 LWD；proxy 用 vllm-ascend 自带的 `load_balance_proxy_server_example.py`）：官网 v0.30.0《DeepSeek‑V4‑Flash》§5.2「PD 分离部署」
  （<https://docs.vllm.ai/projects/ascend/zh-cn/v0.30.0/tutorials/models/DeepSeek-V4-Flash.html#52-pd>）。
- **引擎参数与环境变量**：本机 `private_home/vllm_script/temp` 里已验证的边云脚本的 P（243，TP8）/ D（244，DP8）引擎，去掉 LWD / UCX / 边端相关项。该脚本的运行前提（见它的 `start.txt`）：相同版本的权重、配套分支 `feat/pd-sep-lwd-v0.30.0`（vLLM 01718f6b57、vLLM-Ascend f0c3d6c48）。

与官网 §5.2 的 950DT 配方的差别：

| 项 | 官网 §5.2（950DT，单机） | 本包 | 说明 |
| --- | --- | --- | --- |
| 拓扑 | 单机：P 占 NPU 0-3（DP1/TP1 + PCP4），D 占 NPU 4-7（DP4/TP1） | 两机：248 跑 P（DP1/TP8，NPU 0-7），250 跑 D（DP8/TP1，NPU 0-7） | 按要求用 248 / 250 两台设备；P 的并行度取参考脚本的 TP8 |
| Model Runner | `VLLM_USE_V2_MODEL_RUNNER=1` | `0` | 参考脚本取值；官网的 1 是 PCP 的前提 |
| Prefill `--additional-config` | `enable_shared_expert_dp: true` | `enable_shared_expert_dp: false`、`enable_dsa_cp: true` | 参考脚本 |
| `--async-scheduling` | 只在 Decode | 两端都开 | 参考脚本 |
| DSpark `enforce_eager` | P `true` / D `false` | 不设 | 参考脚本只设 `method` 和 `num_speculative_tokens` |
| `--seed 1024` | 有 | 无 | 参考脚本未设 |
| `--model-loader-extra-config` | P、D 都有 | 只在 Decode | 参考脚本 |
| `HCCL_OP_EXPANSION_MODE` | `CCU_SCHED` | 显式 `unset` | 参考脚本 |
| `HCCL_EXEC_TIMEOUT` / `HCCL_CONNECT_TIMEOUT` | `204` / `120` | 不设 | 参考脚本未设 |
| 拉起方式 | `launch_online_dp.py` + `run_prefill.sh` / `run_decode.sh` | shell 循环（`pd_run_ranks`） | 同样是每 rank 一个进程；`vllm serve` 写成 `python -m vllm.entrypoints.cli.main serve` |
| API 端口 | P 7100、D 7200 起 | P 9000、D 9100 起 | 参考脚本 |
| KV 基端口 | 30000 / 30100 | 36010 / 37010 | 参考脚本 |
| proxy 端口 | 1999 | 9060 | 沿用 248 上对外服务的端口 |

相对参考脚本去掉 / 改动的东西：

- 去掉 LWD：`VLLM_ASCEND_LWD_*`、`--additional-config.lwd_config.*`（`path` / `role` / `instance_id`）、LWD proxy、租户密钥、150 边端。
- 去掉 UCX：`UCX_*` 环境变量、`LD_LIBRARY_PATH` 里的 ucx 目录。
- `--host`：参考脚本绑 `127.0.0.1`（它的 proxy / 边端在本机）；本包绑本机服务 IP，因为 proxy 在 248 上要跨机访问 250。
- KV 传输网络：参考脚本设 `kv_connector_extra_config.ascend_local_comm_res_path=/etc/hixlep`（RoCE）；本包不设，用 UB 自动配置（见 §5.1）。
- 其余原样保留：`serve()` / `cloud_rank()` 里的引擎参数和 `engine_env` 的环境变量。

关键参数（严格对应参考脚本）：

| 项 | Prefill | Decode |
| --- | --- | --- |
| DP / TP / EP | 1 / 8 / 8 | 8 / 1 / 8 |
| `max-model-len` | 1048576 | 1048576 |
| `max-num-batched-tokens` | **16384** | **1024** |
| `max-num-seqs` | **32** | **56** |
| `gpu-memory-utilization` | 0.9 | 0.9 |
| prefix caching | 开启 | 关闭 |
| 图模式 | `--enforce-eager` | `FULL_DECODE_ONLY` |
| DSpark 5 token | `method` + `num_speculative_tokens` | `method` + `num_speculative_tokens` |
| `multistream_overlap_shared_expert` | `true` | `true` |
| `enable_shared_expert_dp` | `false` | `true` |
| 专属 | `enable_fused_mc2: 0`、`enable_dsa_cp: true` | `enable_npugraph_ex`、`enable_static_kernel: false`、`recompute_scheduler_enable`、`combine_quant_mode: 4`、多线程加载权重 |

两端共有：MooncakeConnectorV2、`block-size 32`、`kv-cache-dtype fp8`、`attention_config.indexer_kv_dtype fp8`、
`--no-disable-hybrid-kv-cache-manager`、三个 `deepseek_v4` tokenizer/parser 参数、`enable_cpu_binding`、
`--async-scheduling`、`VLLM_USE_V2_MODEL_RUNNER=0`、`VLLM_WORKER_MULTIPROC_METHOD=spawn`、`VLLM_ENGINE_READY_TIMEOUT_S=3600`、
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000`、`VLLM_LOGGING_LEVEL=INFO`、`HCCL_BUFFSIZE=1024`、`TASK_QUEUE_ENABLE=1`、
`OMP_PROC_BIND=false`、`OMP_NUM_THREADS=10`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`、
`ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`（默认 UB）、`ASCEND_RT_VISIBLE_DEVICES` 按 rank 分配。

## 5. 需要注意的

1. **KV 传输网络**：两机只设 `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`（UB 自动配置），**不设** `ascend_local_comm_res_path`，不需要 `/etc/hixlep` 端点文件——与 248 / 250 现有包一致。参考脚本在 243 / 244 上走的是 RoCE + `/etc/hixlep`；如果 248 / 250 也要 RoCE，需要在两个引擎的 `--kv-transfer-config` 里补上 `kv_connector_extra_config.ascend_local_comm_res_path`（P、D 两端都要），并准备好 `/etc/hixlep/ub_endpoint_npu_<物理卡号>.json`。
2. **Model Runner V1**：`VLLM_USE_V2_MODEL_RUNNER=0` 是参考脚本的取值。官网 §5.2 的 950DT 配方用 1，那是因为它用 PCP；本包 P 用 TP8 + `enable_dsa_cp`，不开 PCP。
3. **Prefill 不传 `--data-parallel-rank`**：DP=1 时没有 rank 可声明（参考脚本的启动器在 dp-size 为 1 时会过滤掉这个参数）。`check_configs.sh` 会校验这一点。
4. **proxy 等待**：`start_proxy.sh` 默认轮询全部 9 个 `/v1/models`（超时 `PD_PROXY_WAIT_S=36000` 秒），后端已就绪时立即通过；`PD_SKIP_BACKEND_WAIT=1` 跳过等待。
5. **rank 失败不会自动停其他 rank**：任一 rank 非零退出时，脚本等其余 rank 结束后以 1 退出。
6. **不能与同机其它包同时跑**：与 `../mooncake_p8tp1_d8tp1_248_250`、`../dsv41_p8tp1_d8tp1_248_250` 共用 248 / 250 的卡，proxy 端口同为 9060。
7. **未设置的变量**：`LD_LIBRARY_PATH`、`HCCL_EXEC_TIMEOUT`、`HCCL_CONNECT_TIMEOUT`、`VLLM_RPC_TIMEOUT` 参考脚本没有设，容器里已有的值原样继承，`check_configs.sh` 会提示。`HCCL_INTRA_ROCE_ENABLE` 与 `HCCL_OP_EXPANSION_MODE` 被显式 `unset`，外部同名变量不会生效。
8. **`PYTHONPATH`**：两个引擎都把它设为 `$CODEBASE_DIR/vllm-ascend:$CODEBASE_DIR/vllm`（保留容器里已有的值），与参考脚本一致。

## 6. 可调项

`env.sh` 里的常量都可以提前 export 覆盖（`PD_PREFILL_HOST`、`PD_*_PORT_BASE`、`PD_*_MASTER_PORT`、`PD_*_KV_PORT_BASE`、`PD_DEVICE_OFFSET`、`PD_*_MODEL`、`PD_PROXY_SCRIPT`、`PD_PROXY_WAIT_S` 等），`check_configs.sh` 按同样的覆盖值校验。改主机或 DP/TP 后，按仓规范同步改目录名。

运行时环境变量（`HCCL_*`、`OMP_*`、`VLLM_*`、`TASK_QUEUE_ENABLE`）按参考脚本无条件赋值，外部同名变量不会生效。

## 7. 本目录做过的校验

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| Shell 语法与行尾 | `bash -n` × 6；检查 6 个 shell 文件是否含 CR | PASS，全部 LF |
| `check_configs.sh` | 在本包上运行（实际执行 1P + 8D + 1 Proxy 的 dry-run） | PASS：`ALL CHECKS PASSED` |
| 改错拦截 | 在副本上分别改错 17 处：decode 的 `kv_role`、KV 基端口、DP rank、图模式、prefix caching、`combine_quant_mode`；prefill 的可见卡、API 端口、DP=1 时多传 rank、`enable_shared_expert_dp`、多一个参数；env 的 Model Runner、UB 配置、删掉 `unset HCCL_*`；proxy 的监听地址、decoder 地址、端口 | 17/17 被拦下 |
| 外部变量与覆盖项 | 带 `LD_LIBRARY_PATH` / `HCCL_EXEC_TIMEOUT` / `HCCL_CONNECT_TIMEOUT` / `VLLM_RPC_TIMEOUT` 外部值运行；带 `HCCL_INTRA_ROCE_ENABLE` / `HCCL_OP_EXPANSION_MODE` 外部值运行；带 `PYTHONPATH` 外部值运行；覆盖 `PD_DECODE_KV_PORT_BASE` / `PD_PROXY_PORT` 运行；把 `PD_PREFILL_KV_PORT_BASE` 覆盖到 26010 | 前四项 PASS（未设置的变量只提示，两个 HCCL 变量被脚本 unset，`PYTHONPATH` 被保留）；最后一项被拦下 |
| 拉起路径 | 用只记录、不执行的 shim 真实执行三个脚本（不启动 vLLM） | 1 + 8 + 1 次调用、10 份日志（首行是各自的命令），退出码均为 0；prefill 不带 `--data-parallel-rank`，decode 带 0..7 |
| `verify_dp.sh` | 三种角色各跑一次（没有引擎在运行，主机地址改到 TEST-NET） | 无运行时错误，全部报 FAIL（符合预期）；`--role auto` 在非 248/250 的主机上以 2 退出并提示显式指定角色 |

校验在 Windows + Git Bash 上完成（Python 3.12.14，`PD_PYTHON` 指向它），未读取权重、未占用 NPU。ShellCheck 未安装，因此没有执行 ShellCheck。

**没有做的**（需要真机）：在 248/250 的 NPU 上真正拉起；9 个引擎的就绪时间；MooncakeConnectorV2 的实际 KV 握手与端口占用（`verify_dp.sh` 按"至少 worker 握手端口在监听"判定）；proxy 两跳与端到端正确性；UB 自动配置下的跨机 KV 传输。
