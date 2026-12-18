# dsv41_p4tp4_d8tp2_18_231_233：DeepSeek‑V4.1‑Flash‑1017‑w4a8 边云式 PD 分离（18 边 / 231 Prefill / 233 Decode）

**边云式 = 有 LWD 控制面**：边端（18）负责分词、embedding、采样与对外 API；云端按官方配方跑 prefill 4 DP × 4 TP（231）和
decode 8 DP × 2 TP（233），各占满 16 张逻辑卡，P→D 的 KV 走 MooncakeHybridConnector，边云数据面走 UCX。

```
client ──9060──▶ edge (18, NPU 0, TP=1 DP=1)
                   └──▶ PD proxy (231:8650, CPU)
                          ├── cloud 0 prefill  coord 8460-8463  231 NPU 0-15  4 DP × 4 TP  kv_producer 30000-30015
                          └── cloud 1 decode   coord 8470-8477  233 NPU 0-15  8 DP × 2 TP  kv_consumer 30100 起
                                   ▲  KV：MooncakeHybridConnector P→D
                   edge ──UCX host 数据面──▶ 两个 cloud（ctrl 6260-6263 / 6270-6277，data 7260-7263 / 7270-7277）
```

目录名 = `{方案}_p{P的DP}tp{P的TP}_d{D的DP}tp{D的TP}_{边端主机}_{P主机}_{D主机}`。

## 1. 拓扑

| 角色 | 主机 | 卡 | 并行 | 端口 |
| --- | --- | --- | --- | --- |
| edge | `76.76.26.18` | NPU `0` | TP=1 / DP=1 | **对外 9060** |
| proxy | `76.76.26.231` | — | — | 8650 |
| cloud 0 / prefill | `76.76.26.231` | NPU `0-15` | **4 DP × 4 TP** | API 7100-7103、DP rpc 12321、KV 30000-30015、ctrl 6260-6263、data 7260-7263、coord 8460-8463 |
| cloud 1 / decode | `76.76.26.233` | NPU `0-15` | **8 DP × 2 TP** | API 7100-7107、DP rpc 12321、KV 30100 起（只连不绑）、ctrl 6270-6277、data 7270-7277、coord 8470-8477 |

- 模型：18 `/mnt3/DeepSeek-V4.1-Flash-1017-w4a8`，231、233 `/weight/DeepSeek-V4.1-Flash-1017-w4a8`。
- 网卡 / UCX 设备：18 `enp189s0f0` + `rocep67s0f0:1,enp67s0f0np0`（沿用 17 的取值，未在 18 上核对，见 §6.6）；231、233
  `enp196s0f0` + `rocep162s0f0:1,enp162s0f0`。
- 每个 DP rank 是一个独立的 `vllm serve` 进程：prefill rank r 用卡 `4r..4r+3`，decode rank r 用卡 `2r, 2r+1`。
- 边端不监听任何 LWD 端口；9060 是唯一需要对外开放的端口。

## 2. 与 17 包的差别

本目录由 `../dsv41_p4tp4_d8tp2_17_231_233` 复制而来，**只改了边端这一侧**：

| 文件 | 改动 |
| --- | --- |
| `env.sh` | `LWD_EDGE_HOST` 17 → 18；`LWD_EDGE_MODEL` `/home/extra/DeepSeek-V4.1-Flash-1017-w4a8` → `/mnt3/DeepSeek-V4.1-Flash-1017-w4a8`；相应注释 |
| `edge.sh` | 注释里的主机号 |
| `pd_host_topology.yaml` | `edges[0].dp[0].addr` → `76.76.26.18`；`edges[0].coordination.consumer_id` → `edge-18` |
| `check_configs.py` / `verify_dp.sh` | 注释里的主机号 |
| `cloud_p.sh` / `cloud_d.sh` / `start_proxy.sh` / `pd_proxy.json` / `.gitattributes` / `.gitignore` | 逐字节相同 |

其余全部一致：并行度、端口基数、引擎参数、UCX / HCCL 环境、拓扑形状、proxy 目标（云端仍是 231 / 233）。
拓扑内容变了，所以 `LwdTopology` 的 digest 不再是 17 包的 `bb5e63e515bf6346`，三台主机日志里的 `[LWD][config] ... digest=` 仍必须一致。

## 3. 文件

| 文件 | 作用 |
| --- | --- |
| `env.sh` | 全部常量、运行时环境、按角色（edge / prefill / decode）选择 IP / 网卡 / UCX 设备、启动前检查、`--dry-run`、按 rank 拉起并等待 |
| `edge.sh` | 边端（18，NPU 0）；**最后启动** |
| `cloud_p.sh` | 云端 prefill（231，NPU 0-15），拉起 4 个 rank 进程 |
| `cloud_d.sh` | 云端 decode（233，NPU 0-15），拉起 8 个 rank 进程 |
| `start_proxy.sh` | `python -m vllm.v1.lwd_control.pd.proxy`（**不是**集中式用的 `load_balance_proxy_server_example.py`） |
| `pd_host_topology.yaml` | LWD 拓扑（`lwd_cluster` + `pd.enabled: true` + 两个云实例）；**三台主机必须用同一份** |
| `pd_proxy.json` | proxy 的投递目标：prefill dp0..3→8460..8463，decode dp0..7→8470..8477（即拓扑里的 `coord_port`） |
| `check_configs.py` | 静态自检（拉起**前**）：拓扑形状 / 端口 / 链路、proxy 目标、端口冲突、四个脚本解析出的每个 rank 的命令行与环境 |
| `verify_dp.sh` | 只读自检（拉起**后**）：按主机自动判角色，查引擎 / worker 进程数、API 与 coord 端口、KV 握手端口、一次真实请求 |
| `.gitattributes` / `.gitignore` | 强制 LF 行尾；运行产生的 `logs/` 不入库 |

## 4. 启动

把整个目录拷到三台机器的**同一路径**（`/vllm-workspace` 下要有 `vllm/`、`vllm-ascend/`、`ucx/lib/`），在已加载 CANN 的容器里执行。
容器需要以 `--ipc=host` 启动（Engram 共享内存，见 §6.1）。每个服务占一个前台终端。

```bash
# 0) 可选：先过静态自检（不占 NPU）
python3 check_configs.py

# 1) 18 首次部署：创建租户密钥。后续启动复用同一个文件。
(umask 077; head -c 32 /dev/urandom > /vllm-workspace/lwd_tenant.key)

# 2) 233 · Decode（8 个 rank 在同一个终端里）
bash cloud_d.sh

# 3) 231 · Prefill，可以与 Decode 同时加载
bash cloud_p.sh

# 4) 231 另一终端 · Proxy
bash start_proxy.sh

# 5) 18 · Edge（Prefill、Decode、Proxy 就绪后）
bash edge.sh
```

**边端前置条件**：`/vllm-workspace/lwd_tenant.key` 必须存在且不少于 16 字节，缺失时 `edge.sh` 直接报错退出。

自测（打边端 9060，流末尾应有 `[DONE]`）：

```bash
curl --noproxy '*' -sN http://76.76.26.18:9060/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv41","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"max_tokens":32,"stream":true}'
```

`--dry-run` 只打印将要执行的命令行与关键环境变量，不启动任何进程：`bash cloud_p.sh --dry-run`（打印 4 份，decode 8 份）。

**日志**：`logs/{edge,proxy,prefill-rank0..3,decode-rank0..7}.log`，每份的第一行是实际执行的命令。按 Ctrl+C 停止。

**拉起后的自检**（只读，不启停进程）：

```bash
bash verify_dp.sh                  # 自动判定本机角色（18 = edge，231 = prefill，233 = decode）
bash verify_dp.sh --role decode    # 强制角色
bash verify_dp.sh --quick          # 跳过最后那次真实请求
```

## 5. 参数来源

云端引擎的命令行、并行度、端口和环境变量取自 vllm-ascend 的 DeepSeek-V4.1-Flash A3 1P1D 配方
（`docs/source/tutorials/models/DeepSeek-V4.1-Flash.md` §5.2.2），逐项对应：

- prefill：`--data-parallel-size 4 --tensor-parallel-size 4`，API 7100 起，DP rpc 12321，KV 30000，`kv_producer`，
  `--max-num-batched-tokens 8192 --max-num-seqs 16 --gpu-memory-utilization 0.9`，eager + prefix caching，dspark 5 token，
  `--engram-config '{"cpu_offload":true,"dp_shared_memory":true}'`，`enable_fused_mc2 1` / `enable_dsa_cp` / `enable_flashcomm1` /
  `enable_shared_expert_dp`，`HCCL_BUFFSIZE=1024` + `HCCL_OP_EXPANSION_MODE=AIV`。
- decode：`--data-parallel-size 8 --tensor-parallel-size 2`，API 7100 起，DP rpc 12321，KV 30100，`kv_consumer`，
  `--max-num-batched-tokens 512 --max-num-seqs 72 --gpu-memory-utilization 0.95`，`--async-scheduling`，无 prefix caching，
  `FULL_DECODE_ONLY`，dspark 5 token（draft eager），`ascend_compilation_config` / `multistream_overlap_shared_expert` /
  `recompute_scheduler_enable`，`HCCL_BUFFSIZE=1800`。
- 两端共有：`--served-model-name dsv41`、`--max-model-len 1048576`、`--block-size 128`、`--quantization ascend`、
  `deepseek_v41` 的 tokenizer / tool-call / reasoning parser、`--seed 1024`、`--safetensors-load-strategy lazy`、
  `MooncakeHybridConnector`、`VLLM_USE_V2_MODEL_RUNNER=0`、`VLLM_ENGINE_READY_TIMEOUT_S=36000`、`--host 0.0.0.0`。

为边云式增加的部分：三个 `--additional-config.lwd_config.*` 参数、LWD 拓扑与 proxy、UCX 环境与 libucp 检查、
`VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE`（edge、decode）、`VLLM_LWD_LOG_LEVEL=ERROR`。

与配方的差别：

| 项 | 配方 | 本包 | 原因 |
| --- | --- | --- | --- |
| 拉起方式 | `launch_online_dp.py` + `run_dp_template.sh` | `cloud_p.sh` / `cloud_d.sh` 里的 shell 循环 | 同样是每 rank 一个进程；本仓只放 shell |
| JSON 参数 | `--speculative-config '{...}'` 等整体 JSON | 等价的点号写法（`--speculative-config.method dspark` 等） | 与本目录其他包一致 |
| 边端 | 无 | 沿用 0731 包的边端参数 + 配方 §5.1 A3 单机配置的 32 / 8192 / 0.9 | 配方没有 LWD 边端 |
| 日志 | INFO | `VLLM_LOGGING_LEVEL=ERROR`、`VLLM_LWD_LOG_LEVEL=ERROR` | 与本目录其他包一致 |
| 拓扑 `up_buffer_size` | 无 | 192 MiB | 见 §6.2 |

## 6. 需要注意的

1. **Engram 共享内存**：配方要求 `dp_shared_memory`，它需要每机 DP > 1（本包满足）以及共享 IPC 命名空间，容器要以 `--ipc=host` 启动；
   Engram 表放在主机内存，需要预留主机内存。
2. **`up_buffer_size` 192 MiB**：UCX 块策略只认识 `deepseek_v4` 和 `qwen*`，`deepseek_v41` 会按显式值生效且不做校验。一帧
   `max_num_batched_tokens × hidden_size × 2` 字节必须放得下；运行时报 `submit_send` fast-fail 时，把拓扑里这个值调大（三台主机同改）。
   边端要为 12 条连接各留 8 个 UP 块和 8 个 DOWN 块，约 21 GiB 主机内存。
3. **边云式 + V4.1 没有现成脚本**：代码里有 V4.1 的 LWD 适配（边端做 Engram 哈希、云端持有 Engram 表），但没有可参考的启动脚本，也没有对应测试。
4. **w4a8 未被官方配方覆盖**：配方只写了 w8a8。本包沿用配方的 `--quantization ascend`；vllm-ascend 里有 W4A8 的 MoE 与 fused MC2 实现。
5. **卡位**：两台云主机的 16 张逻辑卡全部使用（0-15），与 0731 包（8-15）不同；不能与其他包同时跑。
6. **18 的网卡 / RoCE 设备名未核对**：`enp189s0f0`、`rocep67s0f0:1,enp67s0f0np0` 是 17 的取值。拉起前在 18 上用 `ip -br addr`、`ibdev`
   确认；不一致时 `LWD_EDGE_NIC=... LWD_EDGE_UCX_DEVICES=... bash edge.sh`，或直接改 `env.sh` 里这两行。

## 7. 可调项

`env.sh` 里的常量都可以提前 export 覆盖（`LWD_EDGE_HOST`、`LWD_EDGE_NIC`、`LWD_EDGE_UCX_DEVICES`、`LWD_*_PORT_BASE`、
`LWD_DEVICE_OFFSET`、`LWD_*_MODEL` 等）。改端口基数或并行度时要同步改 `pd_host_topology.yaml` / `pd_proxy.json`，
`check_configs.py` 会逐项比对。

运行时环境变量（`UCX_*`、`HCCL_*`、`OMP_*`、`VLLM_*`）无条件赋值，外部同名变量不会生效。日志级别固定为 ERROR，排障时临时改 `lwd_log_env`。

## 8. 本目录做过的校验

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| 脚本语法 | `bash -n` × 6（env / edge / cloud_p / cloud_d / start_proxy / verify_dp） | 全部通过 |
| 行尾 | 逐文件检查 `*.sh` / `*.yaml` / `*.json` / `*.py` 是否含 CRLF | 无 CRLF |
| `check_configs.py` | 在本包上运行（Windows + Git Bash + Python 3.12），含四个脚本的 `--dry-run`：edge 1 + prefill 4 + decode 8 + proxy 1 条记录 | PASS；端口分布 18 → 1 个、231 → 34 个、233 → 49 个 |
| 边端解析结果 | `bash edge.sh --dry-run` | `--host 76.76.26.18`、模型 `/mnt3/DeepSeek-V4.1-Flash-1017-w4a8`、`VLLM_HOST_IP` / `MASTER_ADDR` / `HCCL_IF_IP` 均为 18，卡 `0` |
| 与 17 包逐文件比对 | SHA-256 | 云端 4 个文件与 17 包完全相同；其余 5 个只改了边端主机号、权重路径、`consumer_id` |

**沿用 17 包的结论、本目录没有重跑**：shellcheck；与集中式包逐 token 比对 12 条云端 argv 与环境；用上游
`vllm/config/lwd/topology.py` 的 `LwdTopology.from_file` 加载拓扑；`verify_dp.sh` 三种角色实跑。云端文件未变，前两项对云端仍然成立；
拓扑内容已变，需要在真机上看一眼三台主机的 digest 是否一致。

**没有做的**（需要真机）：在 NPU 上真正拉起；18 上的网卡 / RoCE 设备名；Engram 表在主机内存中的实际占用；
`MooncakeHybridConnector` 在边云式 V4.1 下的 KV 握手；`up_buffer_size` 192 MiB 对这个权重的实际余量；端到端正确性。
