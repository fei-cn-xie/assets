# mooncake_p1tp8_d8tp1_231_233：DeepSeek‑V4‑Flash‑0731‑w8a8 集中式 PD 分离（231 Prefill / 233 Decode）

**集中式 = 没有边端、没有 LWD 控制面**：客户端直接打 proxy；proxy 把每个请求先投给一个 prefill 引擎、再投给一个 decode 引擎，
P→D 的 KV 走 Mooncake 连接器。

```
client ──9060──▶ LB proxy（231，CPU）  vllm-ascend 的 load_balance_proxy_server_example.py
                   ├── prefill  231  1 DP × 8 TP  NPU 8-15  API 8360       kv_producer 31000
                   └── decode   233  8 DP × 1 TP  NPU 8-15  API 8370-8377  kv_consumer 31100 起（每 rank +100）
                          KV：MooncakeConnectorV2 P→D
```

本包是 [`../dsv4_p1tp8_d8tp1_17_231_233`](../dsv4_p1tp8_d8tp1_17_231_233)（边云式 LWD PD）的集中式对照，供性能对比：
除 LWD 相关配置外，两包的参数完全相同，`check_configs.py` 会逐 token 校验。

目录名 = `{方案}_p{P的DP}tp{P的TP}_d{D的DP}tp{D的TP}_{P主机}_{D主机}`。

## 1. 拓扑

| 角色 | 主机 | 卡 | 并行 | 端口 |
| --- | --- | --- | --- | --- |
| proxy | `76.76.26.231` | — | — | **9060**（客户端入口） |
| prefill | `76.76.26.231` | NPU `8-15` | **1 DP × 8 TP** | API 8360、master 29701、DP rpc 13445、KV 31000 |
| decode | `76.76.26.233` | NPU `8-15`（每 rank 1 张） | **8 DP × 1 TP** | API 8370-8377、master 29711-29718、DP rpc 13446、KV 31100 / 31200 / … / 31800 |

- 模型：231 `/mnt1/deepseek-v4-flash-0731-w8a8`，233 `/mnt/mnt1/deepseek-v4-flash-0731-w8a8`（两机文件系统不共享）。
- 网卡：231、233 都是 `enp196s0f0`。
- decode 的每个 DP rank 是一个独立的 `vllm serve` 进程，各占一张卡、各有一个 API 端口；proxy 配 8 个 decoder 端点。
- 引擎的 API server 绑 `0.0.0.0`，因为 proxy 在 231 上，要跨机访问 233 的 decode。

## 2. 文件

| 文件 | 作用 |
| --- | --- |
| `env.sh` | 全部常量、运行时环境、按角色（prefill / decode）选 IP / 网卡、启动前检查、`--dry-run` |
| `prefill.sh` | prefill 引擎（231，NPU 8-15），单个进程 |
| `decode.sh` | decode 引擎（233，NPU 8-15），循环拉起 8 个 rank 进程 |
| `start_proxy.sh` | 按路径调用 vllm-ascend 的 `examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py`（**不是**边云式包里的 LWD proxy） |
| `check_configs.py` | 静态自检（拉起**前**）：端口冲突、三个脚本解析出的命令行与环境、与边云式包的交叉校验 |
| `verify_dp.sh` | 只读自检（拉起**后**）：按主机自动判角色，查引擎 / worker 进程数、API 端口、一次真实请求 |
| `.gitattributes` / `.gitignore` | 强制 LF 行尾；运行产生的 `logs/` 不入库 |

## 3. 启动

把整个目录拷到两台机器（231、233）的**同一路径**（`/vllm-workspace` 下要有 `vllm/`、`vllm-ascend/`），在已加载 CANN 的容器里执行。每个服务占一个前台终端。

```bash
# 0) 可选：先过静态自检（不占 NPU；会同时校验与边云式包的一致性）
python3 check_configs.py

# 1) 233 · Decode（8 个 rank 在同一个终端里）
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
  -d '{"model":"dsv4","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"max_tokens":32,"stream":true}'
```

`--dry-run` 只打印将要执行的命令行与关键环境变量，不启动任何进程：`bash prefill.sh --dry-run`（decode 打印 8 份，每 rank 一份）。

**日志**：`logs/{proxy,prefill-rank0,decode-rank0..7}.log`，每份的第一行是实际执行的命令。按 Ctrl+C 停止。

**拉起后的自检**（只读，不启停进程）：

```bash
bash verify_dp.sh                 # 自动判定本机角色（231 = prefill + proxy，233 = decode）
bash verify_dp.sh --role proxy    # 只查一个角色（proxy / prefill / decode）
bash verify_dp.sh --quick         # 跳过最后那次真实请求
```

## 4. 与边云式包的差异（对比口径）

| 项 | 边云式 `../dsv4_p1tp8_d8tp1_17_231_233` | 本包 | 说明 |
| --- | --- | --- | --- |
| 客户端入口 | edge `17:9060`（占 NPU 0） | proxy `231:9060`（不占 NPU） | 端口相同、主机不同，压测客户端要改目标主机 |
| proxy | `vllm.v1.lwd_control.pd.proxy` + `pd_proxy.json`，在 231:8650 | vllm-ascend 的 `load_balance_proxy_server_example.py`，在 231:9060 | 集中式没有 LWD 控制面；两个 proxy 都在 231 上 |
| 边端 | 有 | 无 | 少 1 张卡的 embedding / 采样，也没有边云 UCX 传输 |
| 拓扑 | `pd_host_topology.yaml` | 无 | |
| 引擎 `--host` | `127.0.0.1` | `0.0.0.0` | proxy 要跨机访问引擎 API |
| `--additional-config.lwd_config.*` | 3 个 | 无 | |
| UCX 环境、libucp 检查 | 有 | 无 | LWD host 数据面专用 |
| `VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE` | 有（edge、decode） | 无 | |
| `VLLM_LWD_LOG_LEVEL` | `ERROR` | 不设置 | LWD 专用日志 |
| `LD_LIBRARY_PATH` | UCX 库 + `/usr/local/lib` | `/usr/local/lib` + Mooncake 库 | 集中式参考包注明不加 Mooncake 库则首次 KV 传输失败 |
| proxy 日志级别 | 随 `VLLM_LOGGING_LEVEL` | `--log-level ERROR` | |
| **其余全部** | 主机、网卡、卡位、端口、并行度、模型路径、每一条引擎参数、`VLLM_USE_V2_MODEL_RUNNER=0`、dspark、HCCL / OMP / 超时、`VLLM_LOGGING_LEVEL=ERROR`、日志行为 | **相同** | `check_configs.py` 逐 token、逐变量校验 |

## 5. 性能对比时要注意

1. **两套不能同时跑**：共用 231 / 233 的 16 张卡和同一批端口，只能先后跑。两个 proxy 也都在 231 上（8650 与 9060 不冲突，但引擎端口冲突）。
2. **客户端入口的端口相同、主机不同**：边云式打 `76.76.26.17:9060`（edge），集中式打 `76.76.26.231:9060`（proxy），压测脚本要改目标主机。
3. **方案本身的差异**：集中式没有边端那 1 张卡的开销，也没有边云之间的 UCX 传输；这部分差异属于方案本身，不是配置漂移。
4. **proxy 不是同一个程序**：集中式 proxy 做负载均衡 + 两跳，默认单个 uvicorn worker。上游脚本有 `--workers` 选项，本包没有启用；高并发下如果 proxy 自身成为瓶颈，先确认是不是它。
5. **日志级别固定 ERROR**：两边一致；排障时两边都要临时改 `pd_log_env` / `lwd_log_env`。
6. **rank 级行为一致**：两边 decode 都是 8 个独立进程、各一张卡、各一个端口，proxy / LWD proxy 都按 rank 投递。

## 6. 可调项

`env.sh` 里的常量都可以提前 export 覆盖（`PD_PREFILL_HOST`、`PD_*_PORT_BASE`、`PD_DEVICE_OFFSET`、`PD_*_DP_SIZE` / `PD_*_TP_SIZE`、`PD_*_MODEL`、`PD_MOONCAKE_LIB`、`PD_PROXY_SCRIPT` 等）。`prefill.sh` 只拉一个引擎，`PD_PREFILL_DP_SIZE` 必须是 1。

运行时环境变量（`HCCL_*`、`OMP_*`、`VLLM_*`）按边云式包的做法无条件赋值，外部同名变量不会生效。

## 7. 本目录做过的校验

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| 脚本语法 | `bash -n` × 5；shellcheck 0.11（`-S style`） | 全部通过，无告警 |
| 命令行与环境 | 用一个只记录、不执行的 `python3` 垫片，分别实跑源目录的 prefill / decode × 8 和本包的 `prefill.sh` / `decode.sh`；源目录 argv 去掉 3 个 `lwd_config` 参数、`--host` 换成 `0.0.0.0` 后逐 token 比对，环境去掉 LWD 专用变量后比对 | prefill 85 个 token、decode 每 rank 88 个 token 全部一致；环境一致（`LD_LIBRARY_PATH` 按设计不同） |
| `check_configs.py` | 在本包上运行（含与边云式包的交叉校验）；再在副本上分别改错 prefill master 端口、`kv_port` 算式、日志级别、共享常量、删掉一个引擎参数、误加一个 `lwd_config` 参数、proxy 主机 | 本包 PASS；7 种改错都被拦下 |
| 拉起路径 | 用垫片真实执行三个脚本（不启动 vLLM） | decode 拉起 8 个进程、生成 8 份日志（日志首行是各自的命令），全部退出码 0 |
| `verify_dp.sh` | 三种角色各跑一次（没有引擎在运行） | 无运行时错误，全部报 FAIL（符合预期） |

**没有做的**（需要真机）：在 NPU 上真正拉起；proxy 与引擎之间的实际两跳；`MooncakeConnectorV2` 在集中式 + 每 rank 独立进程下的 KV 握手；proxy 的 `--workers` 调优。
