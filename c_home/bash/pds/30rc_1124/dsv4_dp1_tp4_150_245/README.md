# dsv4_dp1_tp4_150_245：DeepSeek‑V4‑Flash‑0731 边云式 PD 分离（150 边 / 245 云）

**边云式 = 有 LWD 控制面**：边端（150）负责分词、embedding、采样与对外 API；云端两个实例（prefill / decode）
各跑 1 DP × 4 TP，P→D 的 KV 走 Mooncake 连接器，边云数据面走 UCX（RoCE 优先）。

```
client ──9060──▶ edge (150, NPU 1, TP=1 DP=1)
                   └──▶ PD proxy (245:8102, CPU)
                          ├── cloud 0 prefill  coord 8100  NPU 0-3  kv_producer 14570-14573
                          └── cloud 1 decode   coord 8101  NPU 4-7  kv_consumer
                                   ▲  KV: Mooncake P→D
                   edge ──UCX host 数据面──▶ 两个 cloud（ctrl 6100/6101, data 7200/7201）
```

目录名 = `{方案}_dp{每云DP数}_tp{每副本TP数}_{边端主机}_{云端主机}`。

## 1. 拓扑

| 角色 | 主机 | 卡 | 并行 | 端口 |
| --- | --- | --- | --- | --- |
| edge | `76.76.26.150`（A2 / 910B4） | NPU `1` | TP=1 / DP=1 | **对外 9060**，master 29527 |
| cloud 0 / prefill | `76.76.26.245`（A5 / 950DT） | NPU `0,1,2,3` | TP=4 / DP=1 | API 8600（回环）、ctrl 6100、data 7200、coord 8100、master 29525、Mooncake 14570‑14573 |
| cloud 1 / decode | `76.76.26.245` | NPU `4,5,6,7` | TP=4 / DP=1 | API 8601（回环）、ctrl 6101、data 7201、coord 8101、master 29526、Mooncake 14580 起 |
| PD proxy | `76.76.26.245` | — | — | 8102 |

- 模型：150 用 `/home/weight/DeepSeek-V4-Flash-0731`，245 用 `/weight/DeepSeek-V4-Flash-0731`（两机文件系统不共享）。
- 网卡 / GID：150 `enp131s0f0`、gid index **11**；245 `enp145s0f0`、gid index **1**（按给定值固定，启动时会与本机 GID 表核对，不符只告警）。
- 边端不监听任何 LWD 端口；9060 是唯一需要对外开放的端口。proxy 与 coord 端口只在 150↔245 之间用。

## 2. 文件

| 文件 | 作用 |
| --- | --- |
| `pd_host_topology.yaml` | LWD 拓扑（`lwd_cluster` + `pd.enabled: true` + 两个云实例）；**两端必须用同一份** |
| `pd_proxy.json` | LWD proxy 的投递目标：prefill dp0→8100、decode dp0→8101（即拓扑里的 `coord_port`） |
| `env.sh` | 主机/网卡/端口/卡位、RoCE 探测与 TCP 退化、libucp 预检、模型/端口/租户密钥预检、云端监听等待、`--dry-run` |
| `edge.sh` | 边端（150，NPU 1）；**最后启动** |
| `cloud_p.sh` / `cloud_d.sh` | 云端 prefill / decode（245，NPU 0‑3 / 4‑7） |
| `start_proxy.sh` | `python -m vllm.v1.lwd_control.pd.proxy`（**不是**集中式用的 `load_balance_proxy_server_example.py`） |
| `check_topology.sh` | 拉起前自检：上游 schema 校验拓扑并打印 `digest`、上游 `LwdPdProxyConfig` 校验 proxy、与 `env.sh`/启动脚本交叉比对、UP 块是否够大 |

## 3. 启动

把整个目录拷到两台机器的**同一路径**（`/vllm-workspace` 下要有 `vllm/`、`vllm-ascend/`、`ucx/lib/`）。

```bash
# 0) 可选：先自检（只需 pydantic + pyyaml，不占 NPU；两端打印的 digest 必须相同）
bash check_topology.sh

# 1) 云端 245：各占一个终端。引擎先绑监听再加载权重，从不等边端
bash cloud_p.sh
bash cloud_d.sh
bash start_proxy.sh

# 2) 边端 150：最后启动。edge.sh 会先轮询云端 6 个端口和 proxy，等到了再拉起引擎
bash edge.sh
```

**边端前置条件**：`/vllm-workspace/lwd_tenant.key` 必须存在。PD 边端在引擎组装阶段就读它（`pd/edge_runtime.py`
`validate_clouds` → `lwd_edge_probe.py:128-136`），缺失时 `edge.sh` 直接 `exit 9`；没有的话在 150 上建一个：

```bash
head -c 32 /dev/urandom > /vllm-workspace/lwd_tenant.key
```

curl 自测（打边端 9060）：

```bash
curl -s http://76.76.26.150:9060/v1/models

curl -s http://76.76.26.150:9060/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv4","messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

`--dry-run` 只打印将要执行的命令行与关键环境变量，并把其中所有 JSON 参数（`--kv-transfer-config`、
`--additional-config`、`--attention-config`、`--compilation-config`、`--speculative-config`）真正解析一遍，
格式不对时直接以退出码 2 失败：`bash cloud_p.sh --dry-run`。

## 4. 与两个参考包的关系

PD 骨架取自 `../sidecar`（拓扑 schema、per-stage 端口、Mooncake producer/consumer、LWD proxy），
DeepSeek‑V4 相关参数与主机侧逻辑取自 `../../../base/lwd_dp1_tp8_150_243`（DSV4 模型参数、RoCE/GID 探测、各种预检）。

| 项 | `../sidecar`（Qwen3.6‑27B PD） | `base/lwd_dp1_tp8_150_243`（DSV4 非 PD） | 本包 | 原因 |
| --- | --- | --- | --- | --- |
| 拓扑 | `lwd_cluster` + PD | `single_instance`，无 PD | `lwd_cluster` + PD | 边云式 PD |
| 云端卡 | P `0,1` / D `2,3`，TP=2 | 单云 `0‑7`，TP=8 | P `0‑3` / D `4‑7`，TP=4 | 官方 950DT 单机 PD 配方对 0731 就是 4+4 |
| KV 搬运 | MooncakeConnectorV1 | 无 | **MooncakeHybridConnector** | DSV4 的 PD e2e 配置与 A2/A3 官方配方都用它，且它认 LWD 的 handoff；V2 不能用（见 §5.11）；V1 可作退路 |
| `up_buffer_size` | 256 | 省略（按模型推导） | **512** | PD 必须显式；0731 权重实测 `hidden=4096`、hash 层 3、top‑k 6，8192 token 下自动值是 128 MiB，512 是 4 倍余量；`check_topology.sh` 会按本机 `config.json` 打印精确值 |
| host 传输 | `sidecar` | `in_process` | `sidecar` | 与参考的 PD 包一致；换 `in_process` 只需改拓扑里一个词（**两端同改**） |
| 前缀缓存 | 默认开 | 显式开 | 三方显式开 | PD 下云端"前缀缓存 + KV connector"的限制被解除（`lwd_cloud_engine.py:119-131`） |
| `--kv-cache-dtype` | 无 | 云端 `fp8` | P、D 都 `fp8` | P/D 的 KV dtype 必须一致，搬运过来才能直接用；边端不能加 |
| MTP | 开（`method=mtp`） | 关 | 关 | LWD 只有 `mtp` 适配，0731 权重是 `dspark`；MTP 在 LWD 里也只属于云端 |
| 云端 API server | `0.0.0.0:8600/8601` | 回环 `9070` | 回环 `8600/8601` | PD 路径只打 `coord_port`（独立的 uvicorn 监听），没人调 8600/8601；`LWD_CLOUD_HOST_BIND=0.0.0.0` 可放开 |
| RoCE GID | 5 | 150=10、243=1 | 150=**11**、245=**1** | 按给定值 |
| 日志级别 | ERROR | INFO | INFO | 首轮拉起要看链路/握手/PD 注册进展；压测时 `VLLM_LOGGING_LEVEL=ERROR VLLM_LWD_LOG_LEVEL=ERROR` |

**三端必须一致的参数**：`--max-model-len` 会进 PD 的输入处理器 ABI 指纹（`lwd_mm_identity.compute_processor_fingerprint`），
不一致时每个请求都会报 `PD input processor ABI does not match this cloud`；P 与 D 的 KV 布局（`--block-size`、
`--kv-cache-dtype`、`--attention-config`）必须一致，否则边端在 `validate_clouds` 里报
`PD requires P/D peers sharing the prefix hash ABI`。这三组都从 `env.sh` 的同一组变量取值。

## 5. 排障要点

1. **边端会静默等链路**：边端在 worker 初始化里逐条等 UCX 链路，单条超时 **605s**，4 条链路串行最坏约 40 分钟。
   `edge.sh` 启动前先轮询云端 `6100/7200/8100`、`6101/7201/8101` 和 proxy `8102`（默认最多 3600s，`LWD_SKIP_CLOUD_WAIT=1` 跳过），
   就是为了不让云端加载 280 GiB 权重吃掉这 605s。
2. **云端必须先起**：云端绑定监听后就不等边端；边端连不上只会一直重试到上述超时。
3. **缺 libucp 会伪装成网络问题**：数据面按名字加载 `libucp.so.0`（`ucx_ucp.py:34-41`），缺库时只在 605s 后报
   `[LWD][handshake] host link not ready`。`lwd_require_ucx_runtime` 启动前预检，缺库直接 `exit 5`；换路径用 `LWD_UCX_LIB_DIR=<dir>`。
4. **两份拓扑必须一致**：每端启动日志里的 `[LWD][config] ... digest=<16 hex>` 要相同（当前分支的代码算出来是
   `dad15c720446ed1e`，随 vllm 版本可能变化，两端一致即可）；运行时不校验，只能靠 `check_topology.sh` 或日志人工比对。
5. **sidecar 模式的前置条件**：每机一个 transport daemon，由首个引擎进程自动拉起，依赖 `memfd_create` 与可写的 `/tmp`
   （ctl socket `/tmp/lwd-host-comm-<uid>.sock`）。容器若禁 memfd，把拓扑里 `deployment: sidecar` 改成 `in_process`（两端同改）。
6. **云端 `--headless` 在本分支起不来**（`run_headless` 没有握手应答者，5 分钟后 `Did not receive response from front-end process`），
   这是 vllm 代码缺陷、本仓不打补丁；所以两个云端都起普通 API server 并绑回环。
7. **`up_buffer_size` 太小**：启动时只告警（`explicit up_buffer_size=… < auto_required=…`），到第一个超大的 UP 帧才在
   `submit_send` 失败。`check_topology.sh` 会在拉起前把它拦下。
8. **950DT 上的 KV dtype**：`auto` 会让 FP8 注意力计划配上 bf16 的 SWA 缓存，图捕获时报
   `ori_kv head dimension ... 512. It should be 608.`，所以云端固定 `fp8`（`LWD_CLOUD_KV_CACHE_DTYPE`）。
9. **DSV4 边端加载**：`tid2eid` 路由表按 `layers.<i>.(ffn|mlp).gate.tid2eid` 全名匹配，checkpoint 里带 `.weight` 后缀会匹配不上；
   边端固定 `--safetensors-load-strategy lazy`，避免把全量层权重读进内存。详见 `base/lwd_dp1_tp8_150_243/README.md` §8。
10. **RoCE 没走通时**：看启动行 `[lwd] … RoCE data plane: device=… gid_index=…` 或 `falling back to TCP`；
    配置 ≠ 实际，发请求时看 `/sys/class/infiniband/<dev>/ports/1/counters/port_{xmit,rcv}_data` 是否增长。
11. **连接器只能用 `MooncakeHybridConnector` 或 `MooncakeConnectorV1`，不能用 `MooncakeConnectorV2`**：LWD 云端的请求没有
    `prompt_token_ids`（prompt 以 embedding 形式到达，`lwd_cloud_engine.py:818-829`），D 侧导入量必须取自
    `kv_transfer_params["lwd_handoff"]["i_end"]`。V1（`mooncake_connector.py:1937-1944`）和 Hybrid
    （`mooncake_hybrid_connector.py:1495-1502`）都读了它；V2（`mooncake/pull_scheduler.py:588-590`）按 token 数算，
    得到 0，D 不导入任何 KV、整段重算，然后在 hash‑MoE 记账里报 `Missing LWD Hash MoE expert IDs`
    （`lwd_hash_routing.py:92`；Hybrid 曾在 2026‑11‑19 因此修过，提交 `97503f549e`）。V2 正是 950DT 集中式 PD 配方用的连接器，
    照抄配方会踩到这里。

## 6. 本目录做过的校验

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| 脚本语法 | `bash -n` × 6（Git Bash） | 全部通过 |
| 拓扑合法性 | 直接跑上游 `vllm/config/lwd/topology.py`（pydantic 2.14 + pyyaml） | PASS，`digest=dad15c720446ed1e`；`lwd_cluster`/host/PD/sidecar，边端无端口，云端 `ctrl=6100 data=7200 coord=8100` / `6101/7201/8101`，`ranks` 为空 |
| proxy 配置 | 上游 `LwdPdProxyConfig.from_file` | PASS；两个目标与拓扑 `coord_url` 逐条一致 |
| `check_topology.sh` 的校验逻辑 | 在本机用真实上游模块执行其内嵌 Python：正常配置、故意把 `hidden_size` 调到 40000（自动值 640 MiB > 512） | 前者 ALL CHECKS PASSED，后者报 `up_buffer_size 512MiB is below the 640MiB …` 并退出 1 |
| 命令行 / 环境 | `bash cloud_p.sh --dry-run`、`cloud_d.sh`、`edge.sh`、`start_proxy.sh` | 边端 `--port 9060`、卡 `1`、`--safetensors-load-strategy lazy`、无 KV connector/MTP；P `--enforce-eager`、卡 `0,1,2,3`、`kv_producer` 14570 dp1×tp4；D `FULL_DECODE_ONLY`、卡 `4,5,6,7`、`kv_consumer` 14580；`VLLM_USE_V2_MODEL_RUNNER` 未设置；`VLLM_ENGINE_READY_TIMEOUT_S=3600`、`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000` |
| RoCE 探测 / GID | 假 sysfs 树（`rocep131s0f0` / `rocep145s0f0`，state=ACTIVE，本机 IP 的 RoCE v2 IPv4 GID 在 11 / 1） | 分别得到 `UCX_NET_DEVICES=rocep131s0f0:1,enp131s0f0` / `rocep145s0f0:1,enp145s0f0`、`UCX_IB_GID_INDEX=11` / `1`；固定值与 GID 表不符时告警并仍按给定值用；无 RoCE 设备或 `LWD_UCX_TCP_ONLY=1` 时退化为 `tcp,self` |

**没有做的**（需要真机）：NPU 上真正拉起；150/245 的 RoCE 设备名与 GID 表；FP8 权重在 4+4 卡上的显存余量；
DSV4 在 LWD PD 下的端到端正确性——Hybrid 连接器搬运 DSV4 的多组 KV 缓存（SWA / 压缩 KV / indexer）只在 A2/A3 的 w8a8
配方与 e2e 配置里用过，950DT + FP8 KV 没有跑过；`tid2eid` 在 0731 权重里的实际命名；`base` 包记录的"边端 150 尚未拉起"也还没有结论。

## 7. 常用可调项（`env.sh`，都可提前 export 覆盖）

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `LWD_PREFILL_DEVICES` / `LWD_DECODE_DEVICES` | `0,1,2,3` / `4,5,6,7` | 改卡位时同步改 `LWD_CLOUD_TP`，并按约定改目录名 |
| `LWD_CLOUD_TP` / `LWD_CLOUD_DP` | `4` / `1` | 也会写进 `--kv-transfer-config` 的 `prefill`/`decode` 声明 |
| `LWD_EDGE_PORT` | `9060` | 边端对外端口 |
| `LWD_PROXY_PORT` | `8102` | 必须与拓扑里的 `pd_proxy_url` 一致（`check_topology.sh` 会断言） |
| `LWD_CLOUD_HOST_BIND` | `127.0.0.1` | 云端 API server 绑定地址 |
| `LWD_MAX_MODEL_LEN` / `LWD_MAX_NUM_SEQS` / `LWD_MAX_NUM_BATCHED_TOKENS` | `65536` / `128` / `8192` | 三端共用 |
| `LWD_GPU_MEM_UTIL` | `0.90` | 三端共用 |
| `LWD_ENABLE_PREFIX_CACHING` | `1` | 三端共用 |
| `LWD_CLOUD_KV_CACHE_DTYPE` | `fp8` | P、D 必须相同；边端不加 |
| `LWD_PREFILL_CUDAGRAPH_MODE` / `LWD_DECODE_CUDAGRAPH_MODE` | 空（eager）/ `FULL_DECODE_ONLY` | 置空则该阶段 `--enforce-eager` |
| `LWD_KV_CONNECTOR` | `MooncakeHybridConnector` | 只能是 `MooncakeHybridConnector` 或 `MooncakeConnectorV1`；P、D 要一起换（§5.11） |
| `LWD_ENABLE_MTP` | `0` | 置 1 需 checkpoint 带经典 `mtp.*`；只加在云端 |
| `LWD_EDGE_UCX_IB_GID_INDEX` / `LWD_CLOUD_UCX_IB_GID_INDEX` | `11` / `1` | 置空则自动探测 |
| `LWD_UCX_TCP_ONLY` | `0` | 1 = 固定 TCP |
| `LWD_UCX_NET_DEVICES_EDGE` / `_CLOUD` | 空 | 显式指定 `UCX_NET_DEVICES` |
| `LWD_UCX_LIB_DIR` | `$CODEBASE_DIR/ucx/lib` | libucp 所在目录 |
| `LWD_CLOUD_HCCL_EXPANSION_MODE` | `AIV` | 950DT 官方配方用 `CCU_SCHED`；首轮沿用所有已验证 LWD 包的 `AIV` |
| `LWD_TENANT_KEY_FILE` | `/vllm-workspace/lwd_tenant.key` | 必须与拓扑里的 `tenant_key_file` 一致 |
| `LWD_SKIP_CLOUD_WAIT` / `LWD_CLOUD_WAIT_S` | `0` / `3600` | 边端是否/多久等待云端监听 |
| `VLLM_LOGGING_LEVEL` / `VLLM_LWD_LOG_LEVEL` | `INFO` | 压测改 `ERROR` |
