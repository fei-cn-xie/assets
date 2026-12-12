# mooncake_p1tp8_d1tp8_231_233：DeepSeek‑V4.1‑Flash‑1017‑w4a8 集中式 PD 分离（231 Prefill / 233 Decode）

**集中式 = 没有边端、没有 LWD 控制面**：客户端直接打 proxy；proxy 把每个请求先投给 prefill 引擎、再投给 decode 引擎，
P→D 的 KV 走 MooncakeHybridConnector。

```
client ──9060──▶ LB proxy（231，CPU）  vllm-ascend 的 load_balance_proxy_server_example.py
                   ├── prefill  231  1 DP × 8 TP  NPU 8-15  API 8360  kv_producer 31000-31007
                   └── decode   233  1 DP × 8 TP  NPU 8-15  API 8370  kv_consumer 31100 起
                          KV：MooncakeHybridConnector P→D
```

本包是 [`../dsv41_p1tp8_d1tp8_17_231_233`](../dsv41_p1tp8_d1tp8_17_231_233)（边云式 LWD PD）的集中式对照，供性能对比：
除 LWD 相关配置外，两包的参数完全相同，`check_configs.py` 会逐 token 校验。

目录名 = `{方案}_p{P的DP}tp{P的TP}_d{D的DP}tp{D的TP}_{P主机}_{D主机}`。

## 1. 拓扑

| 角色 | 主机 | 卡 | 并行 | 端口 |
| --- | --- | --- | --- | --- |
| proxy | `76.76.26.231` | — | — | **9060**（客户端入口） |
| prefill | `76.76.26.231` | NPU `8-15` | **1 DP × 8 TP** | API 8360、master 29701、DP rpc 13445、KV 31000-31007 |
| decode | `76.76.26.233` | NPU `8-15` | **1 DP × 8 TP** | API 8370、master 29711、DP rpc 13446、KV 31100 起（只连不绑） |

- 模型：231、233 都是 `/weight/DeepSeek-V4.1-Flash-1017-w4a8`（两机文件系统不共享）。
- 网卡：231、233 都是 `enp196s0f0`。
- 每个阶段是一个 `vllm serve` 进程，占 8 张卡；prefill 的 Mooncake 握手端口按 TP rank 占用 31000-31007。
- 引擎的 API server 绑 `0.0.0.0`，因为 proxy 在 231 上，要跨机访问 233 的 decode。

## 2. 文件

| 文件 | 作用 |
| --- | --- |
| `env.sh` | 全部常量、运行时环境、按角色（prefill / decode）选 IP / 网卡、启动前检查、`--dry-run` |
| `prefill.sh` | prefill 引擎（231，NPU 8-15），单个进程 |
| `decode.sh` | decode 引擎（233，NPU 8-15），单个进程 |
| `start_proxy.sh` | 按路径调用 vllm-ascend 的 `examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py`（**不是**边云式包里的 LWD proxy） |
| `check_configs.py` | 静态自检（拉起**前**）：端口冲突、三个脚本解析出的命令行与环境、与边云式包的交叉校验 |
| `verify_dp.sh` | 只读自检（拉起**后**）：按主机自动判角色，查引擎 / worker 进程数、API 端口、一次真实请求 |
| `.gitattributes` / `.gitignore` | 强制 LF 行尾；运行产生的 `logs/` 不入库 |

## 3. 启动

把整个目录拷到两台机器（231、233）的**同一路径**（`/vllm-workspace` 下要有 `vllm/`、`vllm-ascend/`），在已加载 CANN 的容器里执行。每个服务占一个前台终端。

```bash
# 0) 可选：先过静态自检（不占 NPU；会同时校验与边云式包的一致性）
python3 check_configs.py

# 1) 233 · Decode
bash decode.sh

# 2) 231 · Prefill，可以与 Decode 同时加载
bash prefill.sh

# 3) 231 另一终端 · Proxy（两个引擎就绪后）
bash start_proxy.sh
```

自测（打 proxy 9060，流末尾应有 `[DONE]`）：

```bash
curl --noproxy '*' -sN http://76.76.26.231:9060/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv41","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"max_tokens":32,"stream":true}'
```

`--dry-run` 只打印将要执行的命令行与关键环境变量，不启动任何进程：`bash prefill.sh --dry-run`。

**日志**：`logs/{proxy,prefill-rank0,decode-rank0}.log`，每份的第一行是实际执行的命令。按 Ctrl+C 停止。

**拉起后的自检**（只读，不启停进程）：

```bash
bash verify_dp.sh                 # 自动判定本机角色（231 = prefill + proxy，233 = decode）
bash verify_dp.sh --role proxy    # 只查一个角色（proxy / prefill / decode）
bash verify_dp.sh --quick         # 跳过最后那次真实请求
```

## 4. 参数来源

- **模型相关参数**：vllm-ascend 的 DeepSeek-V4.1-Flash A3 1P1D 配方（`docs/source/tutorials/models/DeepSeek-V4.1-Flash.md` §5.2.2），
  按"每个阶段 1 DP × 8 TP"调整。配方本身是 prefill DP4/TP4、decode DP8/TP2。相对 V4 0731 的包改了什么、为什么，见边云式包的 README §4。
- **部署骨架**：沿用同目录下的集中式包：主机、网卡、卡位、端口、proxy、日志行为。

与边云式包的差异（对比口径）：

| 项 | 边云式 `../dsv41_p1tp8_d1tp8_17_231_233` | 本包 | 说明 |
| --- | --- | --- | --- |
| 客户端入口 | edge `17:9060`（占 NPU 0） | proxy `231:9060`（不占 NPU） | 端口相同、主机不同，压测客户端要改目标主机 |
| proxy | `vllm.v1.lwd_control.pd.proxy` + `pd_proxy.json`，在 231:8650 | vllm-ascend 的 `load_balance_proxy_server_example.py`，在 231:9060 | 集中式没有 LWD 控制面；两个 proxy 都在 231 上 |
| 边端 | 有 | 无 | 少 1 张卡的 embedding / 采样，也没有边云 UCX 传输 |
| 拓扑 | `pd_host_topology.yaml` | 无 | |
| 引擎 `--host` | `127.0.0.1` | `0.0.0.0` | proxy 要跨机访问 decode 的 API |
| `--additional-config.lwd_config.*` | 3 个 | 无 | |
| UCX 环境、libucp 检查 | 有 | 无 | LWD host 数据面专用 |
| `VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE` | 有（edge、decode） | 无 | |
| `VLLM_LWD_LOG_LEVEL` | `ERROR` | 不设置 | LWD 专用日志 |
| `LD_LIBRARY_PATH` | UCX 库 + `/usr/local/lib` | `/usr/local/lib` + Mooncake 库 | 集中式参考包注明不加 Mooncake 库则首次 KV 传输失败 |
| proxy 日志级别 | 随 `VLLM_LOGGING_LEVEL` | `--log-level ERROR` | |
| **其余全部** | 主机、网卡、卡位、端口、并行度、模型路径、每一条引擎参数、`VLLM_USE_V2_MODEL_RUNNER=0`、dspark、HCCL / OMP / 超时、`VLLM_LOGGING_LEVEL=ERROR`、日志行为 | **相同** | `check_configs.py` 逐 token、逐变量校验 |

## 5. 需要注意的

1. **Engram 只开 `cpu_offload`**：配方写的是 `{"cpu_offload":true,"dp_shared_memory":true}`，但 `dp_shared_memory` 要求每机 DP > 1 或 PCP > 1
   （vllm-ascend `patch/platform/patch_engram_config.py`），本部署每机只有 1 个 rank，带着它会在配置校验阶段直接报错。Engram 表放在主机内存，需要预留主机内存。
2. **w4a8 未被官方配方覆盖**：配方只写了 w8a8。本包沿用 `--quantization ascend`；vllm-ascend 里有 W4A8 的 MoE 与 fused MC2 实现。
3. **proxy 不是 LWD proxy**：集中式 proxy 做负载均衡 + 两跳，默认单个 uvicorn worker。上游脚本有 `--workers` 选项，本包没有启用；高并发下如果 proxy 自身成为瓶颈，先确认是不是它。
4. **不能与其他包同时跑**：与边云式包共用 231 / 233 的卡和同一批端口，只能先后跑。两个 proxy 都在 231 上（8650 与 9060 不冲突，但引擎端口冲突）。

## 6. 可调项

`env.sh` 里的常量都可以提前 export 覆盖（`PD_PREFILL_HOST`、`PD_*_PORT_BASE`、`PD_DEVICE_OFFSET`、`PD_*_MODEL`、`PD_MOONCAKE_LIB`、`PD_PROXY_SCRIPT` 等）。
两个引擎脚本都只拉一个进程，DP 必须是 1。

运行时环境变量（`HCCL_*`、`OMP_*`、`VLLM_*`）按边云式包的做法无条件赋值，外部同名变量不会生效。

## 7. 本目录做过的校验

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| 脚本语法 | `bash -n` × 5；shellcheck 0.11（`-S style`） | 全部通过，无告警 |
| `check_configs.py` | 在本包上运行（含与边云式包的交叉校验）；再在副本上分别改错 decode 的 `kv_port`、共享常量 `PD_MAX_MODEL_LEN`、proxy 主机、删掉 prefill 的一个参数 | 本包 PASS；4 种改错都被拦下 |
| 与边云式包互比 | 用一个只记录、不执行的 `python3` 垫片实跑两包的 prefill / decode；集中式 argv 去掉 `--host`、边云式去掉 3 个 `lwd_config` 参数后逐 token 比对，环境去掉 LWD 专用变量后比对 | prefill（集中式 87 / 边云式 93 个 token）、decode（89 / 95）全部一致；环境一致 |
| 拉起路径 | 用垫片真实执行三个脚本（不启动 vLLM） | 三个服务各一条记录、3 份日志（日志首行是各自的命令），全部退出码 0 |
| `verify_dp.sh` | 三种角色各跑一次（没有引擎在运行） | 无运行时错误，全部报 FAIL（符合预期） |

**没有做的**（需要真机）：在 NPU 上真正拉起；proxy 与引擎之间的实际两跳；`MooncakeHybridConnector` 在集中式 + 单进程 TP8 下的 KV 握手；Engram 表在主机内存中的实际占用；端到端正确性。
