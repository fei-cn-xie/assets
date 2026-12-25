# lwd_dsv41_p1tp8_d1tp8_17_234_234：DeepSeek‑V4.1‑Flash‑1017‑w4a8 边云式 PD 分离（17 边 / 234 同机 Prefill + Decode，v0.32.0rc，MRV2）

**边云式 = 有 LWD 控制面**：边端（17，NPU 7）负责分词、embedding、采样结果还原与对外 API；云端两个阶段都在 234 上，
prefill 用 NPU 0-7、decode 用 NPU 8-15，各是 1 DP × 8 TP 的单个进程，P→D 的 KV 走 MooncakeConnectorV2（同机），
边云数据面走 UCX（UCP）。三个角色都跑 Model Runner V2。

```
client ──9060──▶ edge (17, NPU 7, TP=1 DP=1)
                   └──▶ PD proxy (234:8650, CPU)
                          ├── cloud 0 prefill  coord 8460  234 NPU 0-7   1 DP × 8 TP  kv_producer 30000-30007
                          └── cloud 1 decode   coord 8470  234 NPU 8-15  1 DP × 8 TP  kv_consumer 30100 起
                                   ▲  KV：MooncakeConnectorV2 P→D（同机）
                   edge ──UCX host 数据面──▶ 两个 cloud（ctrl 6260 / 6270，data 7260 / 7270）
```

目录名 = `{方案}_p{P的DP}tp{P的TP}_d{D的DP}tp{D的TP}_{边端主机}_{P主机}_{D主机}`。

## 0. 与 30rc 包的关系

拓扑、主机、网卡、端口、模型路径与 [`30rc_1124/dsv41_p1tp8_d1tp8_17_234_234`](../../30rc_1124/dsv41_p1tp8_d1tp8_17_234_234/README.md) 相同。
不同的只有两类：

- **引擎参数**换成 vLLM Ascend v0.32.0rc 文档的 DeepSeek‑V4.1‑Flash A3 单节点共置配方（§5.1），逐项差异见 §4。
- **LWD 接口**按 `feat/lwd-pd-v0.32.0` 当前代码更新，30rc 包里的这些写法在本分支不再成立：

| 项 | 30rc 包 | 本包 | 依据（当前分支） |
| --- | --- | --- | --- |
| KV connector | `MooncakeHybridConnector` | `MooncakeConnectorV2` | 云引擎启动即校验，PD 只接受它（`vllm/vllm/v1/lwd_control/control_cloud_scheduler/lwd_cloud_engine.py:180-189`） |
| `VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE` | 边端与 decode 置 1 | 三个角色都置 0 | PD 要求真实 DOWN 帧与边端还原，置 1 直接报错（`vllm/vllm/v1/lwd_control/control_scheduler/lwd_base_engine.py:136-144`） |
| proxy 参数 | `--config` | `--config` + `--topology` | proxy 启动时用拓扑校验路由，两者都必填（`vllm/vllm/v1/lwd_control/pd/proxy.py:826-835`） |
| 拓扑 | 无 `backend`、无 tail 模式 | `backend: ucp`、`decode_tail_token_id: true` | V2 + Engram 的 decode 必须走 tail‑ID（见 §5） |
| `up_buffer_size` | 192（当时按 hidden 估） | 384（显式必填） | PD 强制显式值，三角色 token 预算独立无法自动推导（`vllm/vllm/config/lwd/topology.py:782-790`） |
| UCX MTU 变量 | `UCX_IB_MTU=1024` | `UCX_IB_PATH_MTU=1024` | 本机 UCX 源码里只有 `IB_PATH_MTU` 这个配置项（`ucx/src/uct/ib/base/ib_iface.c:259`） |
| Model Runner | V1 | V2 | 见 §5 |

## 1. 拓扑

| 角色 | 主机 | 卡 | 并行 | 端口 |
| --- | --- | --- | --- | --- |
| edge | `76.76.26.17` | NPU `7` | TP=1 / DP=1 | **对外 9060** |
| proxy | `76.76.26.234` | — | — | 8650 |
| cloud 0 / prefill | `76.76.26.234` | NPU `0-7` | **1 DP × 8 TP** | API 7100（回环）、KV 30000-30007、ctrl 6260、data 7260、coord 8460 |
| cloud 1 / decode | `76.76.26.234` | NPU `8-15` | **1 DP × 8 TP** | API 7101（回环）、KV 30100 起（只连不绑）、ctrl 6270、data 7270、coord 8470 |

- 模型：17 `/home/extra/DeepSeek-V4.1-Flash-1017-w4a8`；234 `/weight/DeepSeek-V4.1-Flash-1017-w4a8`（沿用 30rc 包的路径）。
- 网卡：17 `enp189s0f0`，234 `enp196s0f0`。UCX 设备列表：17 `rocep67s0f0:1,enp67s0f0np0,enp189s0f0`，234 `rocep162s0f0:1,enp162s0f0,enp196s0f0`——RoCE 设备在前，服务网卡在末尾作 TCP 兜底（见 §6.6）。
- 每个云阶段一个 `vllm serve` 进程，两个阶段不共享卡。
- 边端不监听任何 LWD 端口；9060 是唯一需要对外开放的端口。云端 API 只绑回环，外网访问不到。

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
| `check_topology.sh` | 静态自检（拉起**前**）：`bash -n`、行尾、四个 `--dry-run`、上游拓扑 schema、proxy 路由 |
| `verify_dp.sh` | 只读自检（拉起**后**）：17 查边端；234 一次查两个阶段（进程数、API、coord、KV 握手端口、proxy） |
| `.gitattributes` / `.gitignore` | 强制 LF 行尾；运行产生的 `logs/` 不入库 |

## 3. 启动

把整个目录拷到 17 和 234 的**同一路径**（`/vllm-workspace` 下要有 `vllm/`、`vllm-ascend/`，两个仓都在 `feat/lwd-pd-v0.32.0`；`ucx/lib/` 下要有 `libucp.so*`），在已加载 CANN 的容器里执行。
本包不用 Engram `dp_shared_memory`，因此不要求容器 `--ipc=host`；需要 `--net=host`（LWD 端口与 UCX）。每个服务占一个前台终端。

```bash
# 0) 可选：静态自检（不占 NPU、不加载权重）
bash check_topology.sh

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

**日志**：`logs/{edge,proxy,prefill,decode}.log`，每份的第一行是实际执行的命令。日志级别默认 INFO（V2 首次上真机需要 `[LWD][config] digest=`、`[LWD][ucx-block]`、`[cloud-params]` 这些行）；按 Ctrl+C 停止。

**拉起后的自检**（只读，不启停进程）：

```bash
bash verify_dp.sh                # 自动判定：17 = edge，234 = 两个云阶段
bash verify_dp.sh --role cloud   # 强制角色（edge | cloud）
bash verify_dp.sh --quick        # 跳过边端那次真实请求
```

## 4. 参数来源与改动

引擎参数取自 vllm-ascend 的 DeepSeek‑V4.1‑Flash A3 单节点共置配方（`vllm-ascend/docs/source/tutorials/models/DeepSeek-V4.1-Flash.md` §5.1，v0.32.0rc），三个角色都从它出发：

| 项 | §5.1 A3 | 本包 | 原因 |
| --- | --- | --- | --- |
| 并行度 | DP4 × TP4（16 卡单机） | 边端 TP1；prefill / decode 各 **1 DP × 8 TP** | 本拓扑 |
| 进程 | 单引擎 | 三个引擎 + LWD proxy | 边云 PD |
| `--max-model-len` / `--max-num-batched-tokens` / `--max-num-seqs` / `--gpu-memory-utilization` | 150000 / 8192 / 32 / 0.9 | 三个角色都相同 | 保持配方 |
| `VLLM_USE_V2_MODEL_RUNNER` / `VLLM_ENGINE_READY_TIMEOUT_S` / `HCCL_BUFFSIZE` / `HCCL_OP_EXPANSION_MODE` / `PYTORCH_NPU_ALLOC_CONF` | 1 / 36000 / 1024 / `AIV` / `expandable_segments:True` | 相同 | 保持配方 |
| `--speculative-config` | dspark 5 | 两个云端相同；边端不传 | 边端没有 draft |
| `--no-swa-bounded-replay` | 有 | 三个角色都传 | 保持配方 |
| `--safetensors-load-strategy lazy` / `--quantization ascend` / `--block-size 128` / 三个 `deepseek_v41` parser / `--enable-auto-tool-choice` | 有 | 三个角色都传 | 保持配方 |
| `--async-scheduling` | 有 | 边端与 decode 传，prefill 不传 | prefill 阶段不需要；配方自己的 1P1D prefill 也不传 |
| `--compilation-config` | `FULL_DECODE_ONLY` | 只有 decode 传；prefill 用 `--enforce-eager` | prefill 阶段不需要 ACL 图 |
| 前缀缓存 | 默认开 | prefill 开、decode `--no-enable-prefix-caching`、边端开 | PD 的 decode 只接 P 传来的 KV |
| `--engram-config` | `{"cpu_offload":true,"dp_shared_memory":true}` | `{"cpu_offload":true}` | `dp_shared_memory` 要求 DP > 1（`vllm/vllm/config/engram.py:94-98`），本拓扑每阶段只有 1 个 DP rank |
| `enable_fused_mc2` / `enable_shared_expert_dp` | 1 / true | 0 / false | 二者依赖 sequence-parallel MoE，而 SP 需要 DP > 1；取值与 30rc 包的 1DP×8TP 一致 |
| `enable_flashcomm1` / `enable_cpu_binding` | false / true | 相同 | 保持配方 |
| `ascend_compilation_config` | npugraph_ex true、static_kernel false | 只有 decode 传 | prefill 是 eager |
| `--enable-expert-parallel` | 有 | 两个云端传 | 边端 TP=1，没有 MoE |
| KV connector | 无 | `MooncakeConnectorV2` producer / consumer | LWD PD 的要求，见 §0 |

30rc 包在 17/234 上用过的几项，配方里没有设置，本包沿用：云端 `HCCL_INTRA_ROCE_ENABLE=1`、`HCCL_EXEC_TIMEOUT=204`、`HCCL_CONNECT_TIMEOUT=120`、`--seed 1024`；
`OMP_PROC_BIND=false`、`OMP_NUM_THREADS=10`、`TASK_QUEUE_ENABLE=1`、`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000` 取自当前分支的 `vllm/examples/lwd/pd_1p8d`。
`--master-addr` / `--master-port` / `--pipeline-parallel-size 1` / `--api-server-count 1` 同样取自那个示例；单机单 DP 的引擎不会去绑 master 端口，三个角色仍各给一个。

## 5. Model Runner V2：当前代码支持到什么程度

结论：**边端和云端都有 V2 实现，本拓扑（1 DP × 8 TP、Engram、tail‑ID）在代码层面成立**；但分支自己的文档写明 DSpark + V2 尚未做 NPU 真机验证。

代码里能确认的：

- 边端 V2 runner：`LwdEdgeModelRunnerV2`（`vllm-ascend/vllm_ascend/worker/lwd_edge_model/v2/model_runner.py:19-22`），由 worker 按 `use_v2_model_runner` 选择（`.../lwd_edge_model/lwd_edge_worker.py:41-50`）。
- 云端 V2 runner：`LwdAscendCloudModelRunnerV2`（`.../lwd_cloud_model/v2/model_runner.py:29-52`），DSV4.1 走 `LwdAscendCloudEngramModelState`（`.../lwd_cloud_model/v2/model_state.py:138`），由 `LwdCloudWorker.init_device` 按同一开关选择（`.../lwd_cloud_model/lwd_cloud_worker.py:109-116`）。
- 边云必须同为 V2：握手与 engine/worker 一致性检查都拒绝混用（`vllm/vllm/v1/lwd_control/lwd_comm/lwd_handshake.py:91-93`、`:202-203`；`.../control_scheduler/lwd_base_engine.py:322-333`）。所以 `LWD_USE_V2_MODEL_RUNNER` 是整个部署一个开关，不是按角色的。
- Engram + V2 的 PD decode 只能用 tail‑ID：tail embedding 还原不了 Engram 的 lookback，decode 启动即报错（`.../lwd_cloud_model/v2/model_state.py:148-160`；`vllm/vllm/v1/worker/gpu/lwd/model_runner.py:103-121`）。拓扑里 `decode_tail_token_id: true`，边云两端会协商这个模式，不一致同样报错（`.../control_edge_scheduler/lwd_edge_engine.py:833-861`）。
- V2 启动校验会拒绝：非标准 MTP、DSpark adaptive verification、batch‑sharded sampling、DCP > 1、DBO、decode cloud 的 PCP、Engram + tail embedding（`vllm/vllm/v1/worker/gpu/lwd/model_runner.py:77-121`）。本包都不涉及。
- TP=8 在 Engram 的允许范围内（TP ∈ {1,2,4,8}、PP=DCP=1，`vllm-ascend/vllm_ascend/platform.py:2144-2150`）。

没有验证的：

- `vllm/docs/design/lwd_model_runner_v2.md:3` 标为"实现候选……新主线 NPU ST 与 RFC 评审尚未完成"；`:256` 写明 DSV4.1 Engram 的 eager、DSpark eager、PIECEWISE/FULL "代码已落地，但尚未完成 NPU 真机验证"。
- 上游示例 `vllm/examples/lwd/pd_1p8d/start.txt:105-109` 以 V1 为已知可用基线，并写明 "DSpark + V2 尚未完成 NPU 真机验证"。

要对照 V1：`export LWD_USE_V2_MODEL_RUNNER=0` 后三个角色一起重启。V1 在本分支仍然保留，但本包的参数是按 V2 与 §5.1 写的，V1 下没有跑过。

## 6. 需要注意的

1. **模型路径是沿用的**：234 用 `/weight/DeepSeek-V4.1-Flash-1017-w4a8`，网卡沿用 30rc 包的 `enp196s0f0`。路径不同时启动前 `export LWD_PREFILL_MODEL=... LWD_DECODE_MODEL=...`。
2. **proxy 放在 234**：与 30rc 包一致。要换位置时同时改 `LWD_PROXY_HOST`、拓扑里的 `pd_proxy_url` 和 `start_proxy.sh` 的运行机器。
3. **代码前提**：两个仓都在 `feat/lwd-pd-v0.32.0`（本次核对：vllm `a7cbe038d5`、vllm-ascend `ec7d9a145f`）。30rc 包 README 提到的 `fix/lwd-pd-engram-lookback` 修复已并入该分支。
4. **显存**：每个阶段只有 8 张逻辑卡（每张 64 GB）。552B 的 w4a8 权重摊到 8 张卡上约 35–38 GB/张，0.9 利用率下留给 KV 和激活的只有约 20 GB/张，比 16 卡方案紧得多。
5. **同机两个阶段**：两份权重（各 8 张卡）和两份 Engram 表（主机内存）同时存在，加载时主机内存峰值是单阶段的两倍。
6. **RoCE 优先，TCP 兜底**：两端的 UCX 设备列表末尾都加了服务网卡。30rc 包的提交记录显示 17 与 234 的 RoCE 并不总是互通，所以本包默认 `backend: ucp`（`UCX_TLS=rc_verbs,tcp,self`），RoCE 两端可达时走 RoCE，否则退到服务网 TCP（`76.76.26.17` ↔ `76.76.26.234`），吞吐会明显下降。
   - 强制只用 TCP：`export UCX_TLS=tcp,self`。
   - 改用 UCT（只走 RoCE，没有兜底）：拓扑里 `backend: uct`，并 `export LWD_HOST_BACKEND=uct`，两端一致后重启整组。
7. **并发**：prefill 和 decode 各只有一个实例，所有请求都压在这一个 prefill 进程上。
8. **decode 的预算**：8192 / 32 / 0.9 来自 §5.1（单机共置）。配方自己的 1P1D 给 decode 的是 512 / 72 / 0.95，要换用 `export LWD_DECODE_MAX_NUM_BATCHED_TOKENS=512 LWD_DECODE_MAX_NUM_SEQS=72 LWD_DECODE_GPU_MEM_UTIL=0.95`。
9. **`up_buffer_size: 384`**：UP 帧是 `max_num_batched_tokens × 每 token 元素数 × 2 字节`，每 token 元素数是 hidden_size 加上 Engram 尾段（`4 × Engram 层数 × (max_ngram_size − 1) × n_heads`）。384 MiB 覆盖 8192 token、每 token 24576 元素。启动日志 `[LWD][ucx-block] ... auto=<N>MiB source=explicit up_buffer_size=384` 里的 N 更大时，两端同时调大这个值。

## 7. 可调项

`env.sh` 里的常量都可以提前 export 覆盖（`LWD_EDGE_HOST`、`LWD_*_PORT_BASE`、`LWD_PREFILL_DEVICE_OFFSET`、`LWD_DECODE_DEVICE_OFFSET`、`LWD_*_MODEL`、`LWD_USE_V2_MODEL_RUNNER`、`LWD_HOST_BACKEND` 等）。
改端口基数时要同步改 `pd_host_topology.yaml` / `pd_proxy.json`；`check_topology.sh` 的断言按默认值写，覆盖后以 `--dry-run` 输出为准。

运行时环境变量（`UCX_*`、`HCCL_*`、`OMP_*`、`VLLM_*`）无条件赋值，外部同名变量不会生效；例外是 `UCX_TLS`（仅 UCP）、`VLLM_LOGGING_LEVEL`、`VLLM_LWD_LOG_LEVEL` 和云端的 `HCCL_INTRA_ROCE_ENABLE`，它们有默认值，可以提前 export 覆盖。

## 8. 本目录做过的校验

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| 脚本语法与行尾 | `bash -n` × 7，逐文件数 CR | 全部通过，无 CR |
| `--dry-run` | 四个脚本各跑一次，打印解析出的命令行与环境 | prefill 卡 `0,1,2,3,4,5,6,7`、API 7100、KV 30000；decode 卡 `8,…,15`、API 7101、KV 30100；边端卡 `7`、9060；proxy `234:8650` |
| 拓扑 | 用上游 `vllm/vllm/config/lwd/topology.py` 的 `LwdTopology.from_file` 加载（pydantic 2.14.3、PyYAML 6.0.3） | 通过，`digest=6555c05f8f8d731d` |
| proxy 路由 | 按 `LwdPdProxyConfig.validate_topology` 的规则比对 `pd_proxy.json` 与拓扑的 `coord_url` | 一致；`max_attempts` = `cloud_attempt_capacity` |
| `check_topology.sh` 自身 | 在副本上注入 22 种错误：拓扑的 backend / tail‑ID / `up_buffer_size` / 租户密钥 / proxy URL、`LWD_HOST_BACKEND` 与拓扑不符、V1/V2、卡号、decode token 预算、connector、KV role、Engram、fused MC2、缺 `--no-swa-bounded-replay`、缺 `--compilation-config`、边端 instance_id、边端多传 speculative config、proxy 端口、proxy 缺 `--topology`、`EDGE_SKIP_SAMPLE=1`、非法 JSON、CRLF 行尾 | 22/22 被拦下 |
| shellcheck | — | 本次未能运行（本机没有）；脚本主体与已通过 shellcheck 的 30rc 包一致 |

**没有做的**（需要真机）：在 NPU 上真正拉起；V2 + DSpark + Engram 的实际行为；8 张卡是否装得下权重 + KV；`up_buffer_size=384` 是否覆盖真实帧；端到端正确性。
