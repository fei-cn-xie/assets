# dsv41_p1tp8_d1tp8_17_234_234：DeepSeek‑V4.1‑Flash‑1017‑w4a8 边云式 PD 分离（17 边 / 234 同机 Prefill + Decode）

**边云式 = 有 LWD 控制面**：边端（17，NPU 7）负责分词、embedding、采样与对外 API；云端两个阶段都在 234 上，
prefill 用 NPU 0-7、decode 用 NPU 8-15，各是 1 DP × 8 TP 的单个进程，P→D 的 KV 走 MooncakeHybridConnector（同机），
边云数据面走 UCX。

```
client ──9060──▶ edge (17, NPU 7, TP=1 DP=1)
                   └──▶ PD proxy (234:8650, CPU)
                          ├── cloud 0 prefill  coord 8460  234 NPU 0-7   1 DP × 8 TP  kv_producer 30000-30007
                          └── cloud 1 decode   coord 8470  234 NPU 8-15  1 DP × 8 TP  kv_consumer 30100 起
                                   ▲  KV：MooncakeHybridConnector P→D（同机）
                   edge ──UCX host 数据面──▶ 两个 cloud（ctrl 6260 / 6270，data 7260 / 7270）
```

目录名 = `{方案}_p{P的DP}tp{P的TP}_d{D的DP}tp{D的TP}_{边端主机}_{P主机}_{D主机}`。

## 1. 拓扑

| 角色 | 主机 | 卡 | 并行 | 端口 |
| --- | --- | --- | --- | --- |
| edge | `76.76.26.17` | NPU `7` | TP=1 / DP=1 | **对外 9060** |
| proxy | `76.76.26.234` | — | — | 8650 |
| cloud 0 / prefill | `76.76.26.234` | NPU `0-7` | **1 DP × 8 TP** | API 7100、KV 30000-30007、ctrl 6260、data 7260、coord 8460 |
| cloud 1 / decode | `76.76.26.234` | NPU `8-15` | **1 DP × 8 TP** | API 7101、KV 30100 起（只连不绑）、ctrl 6270、data 7270、coord 8470 |

- 模型：17 `/home/extra/DeepSeek-V4.1-Flash-1017-w4a8`；234 `/weight/DeepSeek-V4.1-Flash-1017-w4a8`（沿用 231/233 的路径，见 §5.1）。
- 网卡：17 `enp189s0f0`，234 `enp196s0f0`（与 233 相同）。UCX 设备列表：17 `rocep67s0f0:1,enp67s0f0np0,enp189s0f0`，234 `rocep162s0f0:1,enp162s0f0,enp196s0f0`——RoCE 设备在前，服务网卡在末尾作 TCP 兜底（见 §5.6）。
- 每个云阶段一个 `vllm serve` 进程，两个阶段不共享卡。
- 边端不监听任何 LWD 端口；9060 是唯一需要对外开放的端口。

## 2. 文件

| 文件 | 作用 |
| --- | --- |
| `env.sh` | 全部常量、运行时环境、按角色（edge / prefill / decode）选择 IP / 网卡 / UCX 设备、启动前检查、`--dry-run` |
| `edge.sh` | 边端（17，NPU 7）；**最后启动** |
| `cloud_p.sh` | 云端 prefill（234，NPU 0-7），单个进程 |
| `cloud_d.sh` | 云端 decode（234，NPU 8-15），单个进程 |
| `start_proxy.sh` | `python -m vllm.v1.lwd_control.pd.proxy`（**不是**集中式用的 `load_balance_proxy_server_example.py`） |
| `pd_host_topology.yaml` | LWD 拓扑（`lwd_cluster` + `pd.enabled: true` + 两个云实例）；**两台主机必须用同一份** |
| `pd_proxy.json` | proxy 的投递目标：prefill dp0→8460，decode dp0→8470（即拓扑里的 `coord_port`） |
| `verify_dp.sh` | 只读自检（拉起**后**）：17 查边端；234 一次查两个阶段（进程数、API、coord、KV 握手端口、proxy） |
| `.gitattributes` / `.gitignore` | 强制 LF 行尾；运行产生的 `logs/` 不入库 |

## 3. 启动

把整个目录拷到 17 和 234 的**同一路径**（`/vllm-workspace` 下要有 `vllm/`、`vllm-ascend/`、`ucx/lib/`），在已加载 CANN 的容器里执行。
本包不用 Engram `dp_shared_memory`，因此不要求容器 `--ipc=host`。每个服务占一个前台终端。

```bash
# 0) 可选：先看每个脚本将要执行的命令行与环境（不占 NPU）
bash cloud_p.sh --dry-run

# 1) 17 首次部署：创建租户密钥。后续启动复用同一个文件。
(umask 077; head -c 32 /dev/urandom > /vllm-workspace/lwd_tenant.key)

# 2) 234 · Decode（NPU 8-15）
bash cloud_d.sh

# 3) 234 另一终端 · Prefill（NPU 0-7），可以与 Decode 同时加载
bash cloud_p.sh

# 4) 234 第三个终端 · Proxy（两个阶段就绪后）
bash start_proxy.sh

# 5) 17 · Edge（Prefill、Decode、Proxy 就绪后）
bash edge.sh
```

**边端前置条件**：`/vllm-workspace/lwd_tenant.key` 必须存在且不少于 16 字节，缺失时 `edge.sh` 直接报错退出。

自测（打边端 9060，流末尾应有 `[DONE]`）：

```bash
curl --noproxy '*' -sN http://76.76.26.17:9060/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv41","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"max_tokens":32,"stream":true}'
```

**日志**：`logs/{edge,proxy,prefill,decode}.log`，每份的第一行是实际执行的命令。按 Ctrl+C 停止。

**拉起后的自检**（只读，不启停进程）：

```bash
bash verify_dp.sh                # 自动判定：17 = edge，234 = 两个云阶段
bash verify_dp.sh --role cloud   # 强制角色（edge | cloud）
bash verify_dp.sh --quick        # 跳过边端那次真实请求
```

## 4. 参数来源与改动

引擎参数取自 vllm-ascend 的 DeepSeek-V4.1-Flash A3 1P1D 配方（`docs/source/tutorials/models/DeepSeek-V4.1-Flash.md` §5.2.2），
与 [`../dsv41_p4tp4_d8tp2_17_231_233`](../dsv41_p4tp4_d8tp2_17_231_233/README.md) 逐项相同；那个包已在 17/231/233 上拉起过。
因为这里每个云阶段只有 1 个 DP rank，下面几项与配方不同：

| 项 | 配方 | 本包 | 原因 |
| --- | --- | --- | --- |
| 并行度 | prefill 4 DP × 4 TP，decode 8 DP × 2 TP | 都是 **1 DP × 8 TP** | 本拓扑的要求 |
| 进程 | 每个 DP rank 一个进程 | 每个阶段一个进程；不传 `--data-parallel-rank` / `-address` / `-rpc-port` | DP=1 不需要外部 DP，也没有 DP rpc 端口 |
| Engram | `{"cpu_offload":true,"dp_shared_memory":true}` | `{"cpu_offload":true}` | `dp_shared_memory` 要求每机 DP > 1 或 PCP > 1 |
| prefill `additional-config` | `enable_fused_mc2 1`、`enable_dsa_cp`、`enable_flashcomm1`、`enable_shared_expert_dp` | `enable_fused_mc2 0`、`enable_shared_expert_dp false`；不传 `enable_dsa_cp` / `enable_flashcomm1` | 这四项依赖 sequence-parallel MoE，而 SP 需要 DP > 1；取值与 0731 包的 1DP×8TP prefill 一致 |
| decode API 端口 | 7100 | **7101** | 两个阶段在同一台机器上，API 端口不能相同 |
| 边端 | 无 | 配方 §5.1 A3 单机配置的 32 / 8192 / 0.9 | 配方没有 LWD 边端 |
| 日志 | INFO | `VLLM_LOGGING_LEVEL=ERROR`、`VLLM_LWD_LOG_LEVEL=ERROR` | 与本目录其他包一致 |
| 拓扑 `up_buffer_size` | 无 | 192 MiB | 见 `pd_host_topology.yaml` 里的注释 |

其余保持配方原样：API 7100、KV 30000 / 30100、dspark 5 token、prefill 8192 / 16 / 0.9 + eager + prefix caching、
decode 512 / 72 / 0.95 + 异步调度 + 无 prefix caching + `FULL_DECODE_ONLY`、`deepseek_v41` 的三个 parser、
`--seed 1024`、`--max-model-len 1048576`、`--block-size 128`、`--quantization ascend`、`--host 0.0.0.0`、
`VLLM_USE_V2_MODEL_RUNNER=0`、`VLLM_ENGINE_READY_TIMEOUT_S=36000`、prefill `HCCL_BUFFSIZE=1024` + `AIV`、decode `HCCL_BUFFSIZE=1800`。

## 5. 需要注意的

1. **模型路径是沿用的**：234 用 `/weight/DeepSeek-V4.1-Flash-1017-w4a8`，网卡沿用 233 的 `enp196s0f0`。
   路径不同时启动前 `export LWD_PREFILL_MODEL=... LWD_DECODE_MODEL=...`。
2. **proxy 放在 234**：与 17/231/233 包把 proxy 放在 prefill 主机一致。要换位置时同时改 `LWD_PROXY_HOST`、拓扑里的 `pd_proxy_url` 和 `start_proxy.sh` 的运行机器。
3. **代码前提**：V4.1 的边云 PD 需要 `fix/lwd-pd-engram-lookback` 分支上的修复（vllm 与 vllm-ascend 两个仓都要带上），否则 prefill 会在加载阶段或第一个请求处失败。
4. **显存**：每个阶段只有 8 张逻辑卡（每张 64 GB）。552B 的 w4a8 权重摊到 8 张卡上约 35–38 GB/张，0.9 / 0.95 利用率下留给 KV 和激活的只有约 20 GB/张，比 16 卡方案紧得多。
5. **同机两个阶段**：两份权重（各 8 张卡）和两份 Engram 表（主机内存）同时存在，加载时主机内存峰值是单阶段的两倍。
6. **RoCE 优先，TCP 兜底**：两端的 UCX 设备列表末尾都加了服务网卡。RoCE 两端可达时走 RoCE；某端容器里没有 RoCE 设备、或两端 RoCE 网段不通时，UCX 退到服务网 TCP（`76.76.26.17` ↔ `76.76.26.234`），吞吐会明显下降。
   强制只用 TCP：`export UCX_TLS=tcp,self`；强制只用 RoCE：`export UCX_TLS=rc_verbs,self`。
7. **并发**：prefill 和 decode 各只有一个实例，所有请求都压在这一个 prefill 进程上。

## 6. 可调项

`env.sh` 里的常量都可以提前 export 覆盖（`LWD_EDGE_HOST`、`LWD_*_PORT_BASE`、`LWD_PREFILL_DEVICE_OFFSET`、`LWD_DECODE_DEVICE_OFFSET`、`LWD_*_MODEL` 等）。
改端口基数时要同步改 `pd_host_topology.yaml` / `pd_proxy.json`。

运行时环境变量（`UCX_*`、`HCCL_*`、`OMP_*`、`VLLM_*`）无条件赋值，外部同名变量不会生效；唯一例外是 `UCX_TLS`，它有默认值，可以提前 export 覆盖。

## 7. 本目录做过的校验

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| 脚本语法 | `bash -n` × 6 | 全部通过 |
| `--dry-run` | 四个脚本各跑一次，打印解析出的命令行与环境 | prefill 卡 `0,1,2,3,4,5,6,7`、API 7100、KV 30000；decode 卡 `8,…,15`、API 7101、KV 30100；边端卡 `7`、9060；proxy `234:8650`；UCX：云端 `rc_verbs,tcp,self` + `rocep162s0f0:1,enp162s0f0,enp196s0f0`，边端 `rocep67s0f0:1,enp67s0f0np0,enp189s0f0` |
| 拓扑 | 用上游 `vllm/config/lwd/topology.py` 的 `LwdTopology.from_file` 加载 | 通过，`digest=21c6a82ddebac815`；边端无端口，prefill 6260/7260/8460，decode 6270/7270/8470 |
| 端口 | 逐项核对 234 上 prefill / decode / proxy 的端口 | 无重叠 |
| shellcheck | — | 本次未能运行（被本机应用控制策略拦截）；脚本主体与已通过 shellcheck 的 17/231/233 包一致 |

**没有做的**（需要真机）：在 NPU 上真正拉起；TP=8、DP=1 下 MoE 通信与 Engram 查表的实际行为；8 张卡是否装得下权重 + KV；端到端正确性。

按仓内约定，本目录只放 shell 与配置，没有随附 `check_configs.py`。
