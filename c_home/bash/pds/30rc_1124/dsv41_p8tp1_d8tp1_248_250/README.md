# dsv41_p8tp1_d8tp1_248_250：DeepSeek‑V4.1‑Flash 950DT 原生 1P1D PD 分离

本包按 **vLLM / vLLM Ascend v0.30.0** 的 **950DT 原生 DP8 Prefill + DP8 Decode** 配方生成，
不使用旧目录里的 edge、LWD 控制面或 A3 的 W4A8/W8A8 参数。

- 官方模型配方：[DeepSeek‑V4.1‑Flash §5.2.1](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md#521-dp8-prefill-and-dp8-decode)
- 官方通信与端口指南：[Prefill‑Decode Disaggregation](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/docs/source/tutorials/features/pd_disaggregation_mooncake_multi_node.md)
- 固定的版本来源：vllm-ascend tag `v0.30.0`，commit `c09d3e20b9c45c80b34ae3781440d90904a44023`。

> 官方将 PD 教程定位为示例/参考设计，不推荐直接作为生产部署方案；生产方案建议使用 MindIE Motor + vLLM Ascend。

## 1. 拓扑

```text
client ──9060──▶ PD proxy (248, CPU)
                    ├── 248:7100-7107  Prefill DP8/TP1/EP8, NPU 0-7
                    └── 250:7100-7107  Decode  DP8/TP1/EP8, NPU 0-7
                                      P → D KV: MooncakeHybridConnector / 默认 UB
```

| 角色 | 主机 | 卡与并行 | 端口 |
| --- | --- | --- | --- |
| Prefill | `76.76.26.248` | NPU `0-7`，**8 DP × 1 TP / EP8** | API `7100-7107`、DP RPC `12321`、KV `28010-28017` |
| Decode | `76.76.26.250` | NPU `0-7`，**8 DP × 1 TP / EP8** | API `7100-7107`、DP RPC `12321`、KV consumer `29010-29017` |
| PD Proxy | `76.76.26.248` | CPU，上游 non-layerwise proxy | **`9060`** |

每个 DP rank 是一个独立的 `vllm serve` 进程，使用 `--data-parallel-size-local 1`；rank `r` 使用卡 `r`
和 API 端口 `7100+r`。P、D 是不同主机上的独立 DP group，所以可复用 RPC 端口 `12321`。

- 权重：两机默认均为 `/weight/DeepSeek-V4.1-Flash-1214`，应为官方原始 **MXFP** checkpoint。
- 量化：`--quantization deepseek_v4_fp8`；Model Runner：`VLLM_USE_V2_MODEL_RUNNER=1`。
- 通信：两机都设置 `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`，默认 UB，不需要 RoCE endpoint 文件。
- 网卡：沿用 `mooncake_p4tp4_d8tp2_231_233` 的固定 IP + socket 网卡方式，Gloo / TP / HCCL 默认使用
  两机已确认的 RoCE 网卡 **`enp145s0f0`**，服务地址仍为 `76.x`。
- **`HCCL_INTRA_ROCE_ENABLE` 必须保持 unset**：[CANN 官方说明](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/commlib/hcclug/docs/zh/user_guide/hccl_env/HCCL_INTRA_ROCE_ENABLE.md)
  Ascend 950PR/950DT 不支持该变量，不能照搬 A3 参考包的 `=1`。误设会在 MoE 初始化阶段报
  `Config_Error(EI0016): ... for config addr is invalid`，随后所有 Worker/EngineCore 退出。
- 两机 RoCE **GID Index 均为 0**；当前默认 UB 不使用 `UCX_IB_GID_INDEX`，无需额外配置该变量。
- Proxy：直接调用 `$CODEBASE_DIR/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py`，本仓不复制 proxy 代码。

### 引擎配方中 KV 端口的唯一有意差异

950DT §5.2.1 示例写 `26010/27010`，但同一 tag 的通用端口指南说明：8 NPU 节点的
AscendDirectTransport 会随机使用 `20000-27999`，推荐 `kv_port >= 28000`，否则可能间歇出现
`ZMQError: Address already in use`。因此本包将基端口就近改为 **28010 / 29010**，其余连接器字段不变。

## 2. 关键参数（严格对应 950DT 原生配方）

| 项 | Prefill | Decode |
| --- | --- | --- |
| DP / TP / EP | 8 / 1 / 8 | 8 / 1 / 8 |
| `max-model-len` | 1048576 | 1048576 |
| `max-num-batched-tokens` | **4096** | **1024** |
| `max-num-seqs` | **16** | **64** |
| `gpu-memory-utilization` | **0.90** | **0.92** |
| prefix caching | **开启** | **开启** |
| target 图模式 | `--enforce-eager` | `FULL_DECODE_ONLY` |
| DSpark 5 tokens | draft `enforce_eager:true` | draft `enforce_eager:false` |
| `multistream_engram_overlap` | `false` | `true` |
| Decode 专属项 | — | `combine_quant_mode:4`、`scheduler_config.recompute_scheduler_enable:true` |
| HCCL | `CCU_SCHED`、buffer `1024` | `CCU_SCHED`、buffer `1600` |

两端共有：MooncakeHybridConnector、`block-size 128`、Engram `cpu_offload + dp_shared_memory`、
三个 `deepseek_v41` tokenizer/parser 参数、`enable_cpu_binding`、`multistream_overlap_shared_expert` 和
`multistream_dsv4_dsa_overlap`。未混入 A3 的 `quantization ascend`、V1 runner、A3 fused MC2 参数、
KV Pool、`MultiConnector`、SWA replay 开关或 LWD 参数。

共同超时为 `HCCL_CONNECT_TIMEOUT=1200`、`HCCL_EXEC_TIMEOUT=2040`、
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000`，另有 `OMP_PROC_BIND=false`、`OMP_NUM_THREADS=10`。

## 3. 前置条件

1. 两台都是 8×96 GiB 的 950DT，容器内可见 NPU `0-7`。
2. 两机使用同一版本的官方 **v0.30.0 A5 镜像**，或严格匹配的 vLLM / vLLM Ascend v0.30.0 源码环境。
   不要用旧 Mooncake 安装命令覆盖镜像内配套依赖。
3. 自动 UB 需要 **HIXL 9.1.0+**；容器按官方 950DT 要求映射 `/dev/ummu`、`/dev/uburma` 和 `urma_admin`。
4. 给 Engram CPU offload 和本地 DP 共享预留足够主机内存与共享内存。
5. 两机的权重目录都存在 `config.json`。路径不同时用 `PD_PREFILL_MODEL` / `PD_DECODE_MODEL` 覆盖。
6. `/vllm-workspace/vllm-ascend` 是 v0.30.0 checkout；proxy 文件必须存在。
7. 两机互通上述 API、RPC 和 KV 端口；两机的 RoCE 网卡均已确认为 **`enp145s0f0`**，脚本默认直接使用，
   不依赖容器安装 `iproute2`。也可用 `PD_PREFILL_NIC` / `PD_DECODE_NIC` 覆盖；显式设为空时才通过 `ip` 自动识别。

## 4. 文件

| 文件 | 作用 |
| --- | --- |
| `env.sh` | 主机、模型、并行度、端口、950DT 环境、网卡识别、日志和 dry-run 公共函数 |
| `prefill.sh` | 248 上启动 8 个 Prefill rank |
| `decode.sh` | 250 上启动 8 个 Decode rank |
| `start_proxy.sh` | 248 上启动上游 PD Proxy；默认先等全部 16 个后端可读 |
| `check_configs.sh` | 不占 NPU 的静态检查：语法、行尾、17 条 dry-run、JSON、环境、KV 拓扑和 proxy 映射 |
| `verify_dp.sh` | 拉起后的只读端点/KV 端口检查和一次真实请求 |

## 5. 启动与验证

把整个目录复制到两台机器的同一路径，在两台机器的容器内执行：

```bash
# 可选但不占 NPU：任一机执行；在 Windows/Git Bash 也可执行
bash check_configs.sh

# 250：Decode（一个前台终端，8 个 rank）
bash decode.sh

# 248：Prefill（一个前台终端，8 个 rank；可与 Decode 同时加载）
bash prefill.sh

# 248：等全部引擎显示 Application startup complete 后，另一个终端执行
bash start_proxy.sh
```

`start_proxy.sh` 默认会轮询全部 16 个 `/v1/models`，超时为 36000 秒；确认后端已就绪时也会立即通过。
可用 `PD_SKIP_BACKEND_WAIT=1 bash start_proxy.sh` 跳过等待。

拉起后只读检查：

```bash
# 248：8 个 P API、8 个 KV listener、proxy 和真实请求
bash verify_dp.sh --role prefill

# 250：8 个 D API
bash verify_dp.sh --role decode

# 只查 proxy 健康；--quick 跳过真实请求
bash verify_dp.sh --role proxy --quick
```

手工请求：

```bash
curl --noproxy '*' -sS http://76.76.26.248:9060/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv41","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"temperature":0,"max_completion_tokens":32}'
```

日志写入 `logs/prefill-rank0..7.log`、`logs/decode-rank0..7.log` 和 `logs/proxy.log`，首行是实际命令。
按 Ctrl+C 停止对应前台进程组。任一 rank 非零退出时，启动脚本会终止同组其他 rank 并返回该错误，
避免只剩部分 DP rank 继续运行。

## 6. Dry-run 与常用覆盖项

```bash
bash prefill.sh --dry-run       # 8 条 JSON，不读权重、不占 NPU
bash decode.sh --dry-run        # 8 条 JSON
bash start_proxy.sh --dry-run   # 1 条 JSON

# 路径或网卡不同的例子
PD_MODEL=/data/weights/DeepSeek-V4.1-Flash bash prefill.sh
PD_DECODE_NIC=enp145s0f0 bash decode.sh
```

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `PD_MODEL` | `/weight/DeepSeek-V4.1-Flash-1214` | 两机共同的 MXFP 权重路径 |
| `PD_PREFILL_MODEL` / `PD_DECODE_MODEL` | `$PD_MODEL` | 分机覆盖权重路径 |
| `PD_ENABLE_DSPARK` | `1` | `1` = 官方 DSpark 配置；`0` = P/D 均不传 speculation，用于与边云式做 DSpark-off 对比 |
| `CODEBASE_DIR` | `/vllm-workspace` | `vllm/`、`vllm-ascend/` 的父目录 |
| `PD_ASCEND_DIR` | `$CODEBASE_DIR/vllm-ascend/examples/disaggregated_prefill_v1` | 上游 proxy 所在目录 |
| `PD_PREFILL_NIC` / `PD_DECODE_NIC` | `enp145s0f0` | 两机已确认的 RoCE 网卡；显式设为空则用 `ip` 自动识别 |
| `PD_ASCEND_GLOBAL_RESOURCE_CONFIG` | 空 | 默认 UB 保持为空；UBoE 才显式设置协议 |
| `PD_PROXY_WAIT_S` / `PD_SKIP_BACKEND_WAIT` | `36000` / `0` | Proxy 后端等待时间 / 跳过等待 |

修改主机或 DP/TP 后，应按仓规范同步重命名目录。`check_configs.sh` 会检查实际 dry-run 的
IP、端口、DP/TP、卡映射、950DT 环境、P/D KV 形状及 Proxy 端点，防止只改一处造成漂移。

与 `../../32rc_1222/dsv41_p8tp1_d8tp1_150_248_250` 做边云/集中式性能对比时，两边均设
`PD_ENABLE_DSPARK=0`，并使用相同输入/输出长度、并发、warmup、seed、流式设置和日志级别。

## 7. 本机校验记录与边界

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| Shell 语法 | Git Bash `bash -n`：env / prefill / decode / start_proxy / verify_dp / check_configs | **PASS（6/6）** |
| 行尾 | 检查上述 6 个 shell 文件是否含 CR | **PASS，全部 LF** |
| Dry-run | `check_configs.sh` 实际执行 P / D / Proxy dry-run | **PASS：8P + 8D + 1 Proxy，共 17 条记录** |
| DSpark-off dry-run | `PD_ENABLE_DSPARK=0 bash check_configs.sh` | **PASS：P/D 均不传 speculation** |
| 引擎参数与环境 | 逐 rank 校验 DP/TP、卡映射、MXFP/V2、UB、HCCL、调度参数及所有 JSON | **PASS** |
| KV 与 Proxy | P/D 的 DP8/TP1 声明一致；KV base 均 ≥ 28000；Proxy 为 8 个 248 端点 + 8 个 250 端点 | **PASS** |
| 公共运行函数 | 模拟 3 个正常 rank 及日志，再让 rank 2 返回 42、其余 rank 常驻 | **PASS：正常路径/日志成功；失败返回 42，3 秒内停止其余 rank** |

完整自检输出为 `ALL CHECKS PASSED`。校验在 Windows + Git Bash 上完成，未读取权重、未占用 NPU。
ShellCheck 未安装，因此本次没有执行 ShellCheck。

**未在 248/250 的 NPU 上实际拉起**。真机首跑仍需确认 MXFP 权重路径、HIXL/UB 版本、容器设备映射、
Engram 内存、16 个引擎就绪、Mooncake KV 传输和端到端请求。
