# lwd_dp1_tp8_150_243：DeepSeek‑V4‑Flash‑0731 非 PD 边云拉起

**一个引擎跨两台机器**：边端负责分词、embedding、采样与对外 API，云端负责全部 transformer 层。
**没有** PD 分离：没有 PD proxy、没有 Mooncake KV 搬运、没有 `stage_role`，Prefill 与 Decode 都在这同一个边云引擎里完成。

| 定位 | 说明 |
| --- | --- |
| 边端 | `76.76.26.150`，NPU `1`（910B4），TP=1 / DP=1，对外端口 **9060** |
| 云端 | `76.76.26.243`，NPU `0-7`（Ascend 950DT），TP=8 / DP=1 |
| 模型 | 150：`/home/weight/DeepSeek-V4-Flash-0731`；243：`/weight/DeepSeek-V4-Flash-0731`（两机文件系统不共享，路径逐机不同；实测权重是 **FP8**，由 vLLM 自动识别，见 §11） |
| 数据面 | host（UCX）：RoCE 优先，不可用时自动退化 TCP；`in_process` |
| 代码 | `/vllm-workspace/{vllm,vllm-ascend}`，分支 `feat/pd-sep-lwd-v0.30.0` |
| 参数来源 | `c_home/bash/pds/30rc_1124/lwd_dp2_tp4_17_231`（已用 curl 验证过的 host 数据面包）+ vllm‑ascend 官方 DeepSeek‑V4‑Flash 教程的单机参数 |

## 1. 为什么云端是 TP=8 / DP=1

这不是随意选的，是拓扑与引擎的三条规则共同决定的：

1. 非 PD 拓扑要求**边、云声明相同的 DP 数**（`vllm/config/lwd/topology.py:411-417`）；
2. 边端引擎**只能以 `--data-parallel-size 1` 启动**（`vllm/v1/engine/core.py:1338-1342`，"one edge process serves every DP connection"）；
3. 云端引擎的 `--data-parallel-size` **必须等于拓扑里声明的云 DP 数**（同文件 `:1344-1350`）。

所以边、云各 1 个 DP；8 张卡全部给 TP。TP 本身不在拓扑里声明，由 `--tensor-parallel-size` 给出。

## 2. 端口

| 端口 | 位置 | 用途 |
| --- | --- | --- |
| `9060` | 边端 | **唯一对外端口**，客户端打这里 |
| `9070` | 云端 | API server，但**只监听回环 `127.0.0.1`**，外部访问不到，也没有任何调用方 |
| `6100` | 云端 | LWD 控制面 `ctrl_port`（ZMQ，边端连出） |
| `7200` | 云端 | LWD 数据面 `data_port`（UCX listener，边端连出） |
| `29527` / `29525` | 边 / 云 | 各自 torch world 的 `--master-port` |

边端**不监听**任何 LWD 端口（`topology.py:401-407`、`:481-485`），所以拓扑里它没有 `ctrl_port` / `data_port` / `coord_port`。

**云端为什么不监听对外端口**：边端只通过 `ctrl_port`（ZMQ）和 `data_port`（UCX）找云端（`lwd_comm/lwd_control_plane_factory.py:77-82`、`:108-112`），
边端对云端唯一的 HTTP 客户端是协调探针，而它在 `coordination` 未启用时直接返回（`control_edge_scheduler/lwd_edge_probe.py:101-110`）——
本拓扑没有 coordination 块，所以云端的 API server **没有任何调用方**，不该对外开。
`cloud.sh` 因此把它绑到回环 `LWD_CLOUD_HOST_BIND`（默认 `127.0.0.1`）。
`LWD_CLOUD_HEADLESS=1` 可以连这个 API server 都不起，但**本分支的 headless 起不来**（见 §8.9），所以默认不是它。

## 3. 文件

| 文件 | 作用 |
| --- | --- |
| `lwd_host_topology.yaml` | 拓扑：`single_instance` + `pd.enabled: false` + `data_plane_comm: host`；两端必须用同一份 |
| `env.sh` | 公共环境：主机/网卡/端口/并行度、RoCE 探测与 TCP 退化、libucp 预检、端口预检、云端监听等待、`--dry-run` |
| `cloud.sh` | 云端启动（**先启动**） |
| `edge.sh` | 边端启动（**后启动**） |
| `check_topology.sh` | 用上游 schema 校验拓扑并打印 `digest`（两端应一致） |

## 4. 启动

把整个目录拷到两台机器的**同一路径**，两端必须是同一份 `lwd_host_topology.yaml`。
权重路径按主机写死在 `env.sh`（150 是 `/home/weight/DeepSeek-V4-Flash-0731`，243 是 `/weight/DeepSeek-V4-Flash-0731`，
两机文件系统不共享）；目录名不同时用 `LWD_EDGE_MODEL=... bash edge.sh` / `LWD_CLOUD_MODEL=... bash cloud.sh` 覆盖，
启动时 `lwd_model_preflight` 会检查该目录下有没有 `config.json` 并打印 `model_type` 等字段。

```bash
# 0) 可选：先自检拓扑（只需 pydantic + pyyaml，不占 NPU）
bash check_topology.sh          # 两端打印的 digest 必须相同

# 1) 云端 243：先启动。它先绑定 6100/7200，再加载权重，且从不等待边端
bash cloud.sh

# 2) 边端 150：最后启动。edge.sh 会先轮询云端的 6100/7200，等到了再拉起引擎
bash edge.sh
```

curl 自测（打边端 9060）：

```bash
curl -s http://76.76.26.150:9060/v1/models

curl -s http://76.76.26.150:9060/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv4","messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

`--dry-run` 只打印将要执行的命令行与关键环境变量，不真正启动：

```bash
bash cloud.sh --dry-run
bash edge.sh --dry-run
```

## 5. 两端必须一致的参数

| 项 | 原因 |
| --- | --- |
| `--max-num-batched-tokens`、`--max-num-seqs` | 边端启动时会与云端逐项比对；不一致会让云端把 prefill 永远压在 decode 后面且**不报任何错**（`control_edge_scheduler/lwd_edge_engine.py:319-337`）。两个脚本从 `env.sh` 的同一组变量取值 |
| 前缀缓存开关 | 边端同样会比对（同一文件 `:212-220`）；两个脚本都显式传 `--enable-prefix-caching` |
| 拓扑文件 | `LwdTopology` 会算 `digest`，但**运行时不校验两端是否一致**，只能靠 `check_topology.sh` 或日志里的 `[LWD][config] ... digest=` 人工比对 |

`--block-size`、TP、图模式等**不参与**这项比对，两端可以不同（本包就是边端 TP=1、云端 TP=8）。

## 6. RoCE / TCP 的选择与 GID

`env.sh` 的 `lwd_ucx_env` 按下面的顺序决定本机的数据面配置：

1. `LWD_UCX_TCP_ONLY=1` → 固定 TCP（`UCX_TLS=tcp,self`，`UCX_NET_DEVICES=<本机网卡>`）；
2. `LWD_UCX_NET_DEVICES_EDGE` / `LWD_UCX_NET_DEVICES_CLOUD` 非空 → 直接用你给的值（`rc_verbs,tcp,self`）；
3. 找 RoCE 设备：`/sys/class/infiniband/*/device/net/<网卡>` 能找到本机数据网卡对应的 IB 设备（否则按已验证主机上的"同号规则"试 `rocep<网卡后缀>`），且 `ports/1/state` 为 `ACTIVE` → 走 RoCE，`UCX_NET_DEVICES=<ibdev>:1,<网卡>`；
4. 找不到 RoCE 设备 → **打印 WARNING 并退化到 TCP**。

**GID index 按主机固定**（在两台机器的 GID 表上核对过：承载本机 IP 的 RoCE v2 IPv4 GID，150 是 **10**，243 是 **1**）：

| 变量 | 默认 | 行为 |
| --- | --- | --- |
| `LWD_EDGE_UCX_IB_GID_INDEX` | `10` | 非空 → 直接用；启动时会核对它是不是"本机 IP 的 RoCE v2 IPv4"，不是就打 WARNING（仍按你给的值用） |
| `LWD_CLOUD_UCX_IB_GID_INDEX` | `1` | 同上 |
| （置空） | — | 回到自动探测：取第一个"类型 RoCE v2 IPv4 且值等于本机 IP"的 index；探测不到再回落 `LWD_UCX_IB_GID_INDEX`（5，194/195/17/231 上验证过的值） |

两端可以落在不同传输上（UCX 逐链路协商），所以一台机器没有 RoCE 不会影响另一台。

> 本包的 RoCE 设备探测与 GID 核对只在**假 sysfs 树**上验证过（见 §9），没有在 150/243 真机上跑过。
> 真机若报 `ucp_init_version failed` / 链路握手失败，先用 `LWD_UCX_TCP_ONLY=1` 排除传输问题，再用
> `LWD_UCX_NET_DEVICES_EDGE='roceXXX:1,enp131s0f0'`、`LWD_EDGE_UCX_IB_GID_INDEX=<n>` 固定设备与 GID。
> 想确认实际走的是 TCP 还是 RDMA，看启动行 `[lwd] ... RoCE data plane: ...` / `falling back to TCP`，
> 再配合 `/sys/class/infiniband/<dev>/ports/1/counters/port_{xmit,rcv}_data` 在发请求时是否增长来判断（配置 ≠ 实际）。

## 7. 相对已验证 PD 包的差异

| 项 | 已验证 PD 包（Qwen3.6‑27B） | 本包（DeepSeek‑V4‑Flash‑0731） | 原因 |
| --- | --- | --- | --- |
| 拓扑 | `lwd_cluster` + `pd.enabled: true` + 两个云实例 | `single_instance` + `pd.enabled: false` + 一个云实例 | 非 PD 边云 |
| `--kv-transfer-config` | Mooncake producer/consumer | **无** | 没有 P→D 的 KV 搬运（云端也会拒绝"前缀缓存 + KV connector"） |
| PD proxy | 有（`start_proxy.sh`） | **无** | 边端自己就是入口 |
| 云端 HTTP | 普通 API server（`--host 0.0.0.0 --port 8600/8601`） | 普通 API server，但**只绑回环** `127.0.0.1:9070` | 边端对云端没有任何 HTTP 调用（见 §2），不该对外开端口；headless 在本分支起不来（§8.9） |
| `up_buffer_size` | 显式 256 | **省略**（按模型推导，32 MiB 对齐） | 非 PD 不需要共享预算；DSV4 是已知模型，可推导 |
| 边端模型目录 | 完整目录 | 完整目录 + `--safetensors-load-strategy lazy` | 见 §8 |
| MTP | 开（`method=mtp`） | **关**（`LWD_ENABLE_MTP=0`） | 见 §8 |
| 图模式 | D 侧 `FULL_DECODE_ONLY` | 云端 `FULL_DECODE_ONLY` | 单一云端同时做 prefill/decode，只捕获 decode 步 |
| 模型相关参数 | — | `--tokenizer-mode deepseek_v4`、`--block-size 32`、`--attention-config '{"indexer_kv_dtype":"auto"}'`、`--enable-expert-parallel` | DeepSeek‑V4 的官方单机参数；`indexer_kv_dtype=auto` 在 950DT 上解析为 `fp8`、在 910B4/A3 上解析为 `int8` |
| `--quantization ascend` | 无 | **无** | 目录里的权重是 FP8（不是 ModelSlim w8a8），`--quantization` 交给自动识别，见 §11 |
| `--kv-cache-dtype` | 无（Qwen） | 云端 **`fp8`** | 950DT 上 `auto` 会让 FP8 注意力计划配上 bf16 的 SWA 缓存，图捕获时报 `ori_kv head dimension 512 → 608`，见 §8.11 |

## 8. 排障要点

1. **边端会静默等链路**：边端在 worker 初始化里逐条等 UCX 链路，单条超时 **605s**（`ucx_io.py:63` + `lwd_host_channels.py:391-419`）；
   而 `READY` 是在这之后才发给前端的，所以 `VLLM_ENGINE_READY_TIMEOUT_S` 默认 600s 会**先**把边端杀掉 —— `env.sh` 已把它抬到 1800s。
   `edge.sh` 启动前会先轮询云端 `6100/7200`（默认最多 1800s），正是为了不让云端加载权重吃掉这 605s。
2. **云端必须先起**：云端绑定监听后就不等边端，边端连不上只会一直重试直到上述超时。
3. **缺 libucp 会伪装成网络问题**：数据面按名字加载 `libucp.so.0`（`vllm/v1/lwd_comm/data_comm/ucx_ucp.py:34-41`），缺库时只会在 605s 后报
   `[LWD][handshake] host link not ready`。`lwd_require_ucx_runtime` 启动前预检，缺库直接 `exit 5`；换路径用 `LWD_UCX_LIB_DIR=<dir>`。
4. **边端不要用 `prefetch`/`eager` 读完整目录**：角色过滤是在 `get_tensor` **之前**按名字丢弃的
   （`model_loader/weight_utils.py:1001-1009`），所以完整目录不会真的把全量层权重读进内存；但 `prefetch`/`eager` 会在过滤前把整片读进页缓存/内存。
   边端因此固定 `--safetensors-load-strategy lazy`。如果仍想在边端用更小的目录，可以先拆边侧切片（上游脚本，二选一即可）：
   ```bash
   python /vllm-workspace/vllm/scripts/lwd/split_lwd_checkpoint.py \
     --src /home/weight/DeepSeek-V4-Flash-0731 --role edge --dry-run     # 先看命中数
   python /vllm-workspace/vllm/scripts/lwd/split_lwd_checkpoint.py \
     --src /home/weight/DeepSeek-V4-Flash-0731 --dst /home/weight/DeepSeek-V4-Flash-0731-edge \
     --role edge --max-shard-gb 8
   # 然后 LWD_EDGE_MODEL=/home/weight/DeepSeek-V4-Flash-0731-edge bash edge.sh
   ```
   云端不需要拆：它本来就要全部层。
5. **边端读不到 `tid2eid` 路由表**：`Missing tid2eid tables for Hash MoE layers ...`（`worker/lwd_hash/lwd_hash_tables.py:64-66`）。
   该表按 `layers.<i>.(ffn|mlp).gate.tid2eid` **全名匹配**，checkpoint 里若带 `.weight` 后缀会匹配不上；未量化（float）权重还会开严格权重校验
   （`Following weights were not initialized from checkpoint`），边端缺 `embed`/`head`/`hc_head_*` 任何一个都是硬失败。
6. **不要设 `VLLM_USE_V2_MODEL_RUNNER`**：官方 950DT 教程里有这一行，但 LWD 云端会直接拒绝
   （`worker/lwd_cloud_model/lwd_cloud_worker.py:80-81`）。`env.sh` 已显式 `unset`。
7. **`model_type` 必须是 `deepseek_v4`**：hash‑MoE 路由与边端 norm 守卫都按它判定（`worker/lwd_hash/lwd_hash_routing.py:18-20`）。
   若目录其实是 `deepseek_v41`，边端没有 norm 守卫，会因严格校验失败。`lwd_model_preflight` 启动时会打印 `model_type` 等字段。
8. **端口冲突**：`lwd_preflight` 会直接报错并打印占用者；改端口时同步改 `env.sh` 与拓扑里的 `ctrl_port`/`data_port`。
   云端 headless 时只检查 `6100/7200`，不再检查任何 HTTP 端口。
9. **云端 `--headless` 起不来（vllm 代码缺陷，不是脚本问题）**：`LWD_CLOUD_HEADLESS=1` 在本分支会卡 5 分钟后退出，
   `RuntimeError: Did not receive response from front-end process within 5 minutes`。
   - 根因：`run_headless` 直接构造 `CoreEngineProcManager(local_client=False)` 后只调 `monitor_engine_liveness()`
     （`vllm/entrypoints/cli/serve.py:250-269`），**没有**像 `launch_core_engines` 那样绑定握手 ROUTER 并调用
     `wait_for_engine_startup`（`vllm/v1/engine/utils.py:1275-1306`，这是唯一的握手应答者）；而引擎核的
     `startup_handshake` 无条件等前端回 init 消息（`vllm/v1/engine/core.py:1256-1273`）。于是 HELLO 无人应答。
   - 影响面：任何"本机没有任何 API server"的 headless 启动都会挂；已验证的包都是普通 API server 写法，所以此前没暴露。
   - 本包处理：默认 `LWD_CLOUD_HEADLESS=0`（云端起 API server 但只绑回环），headless 留作开关。
   - 建议改法（代码侧，本仓不打补丁）：让 `run_headless` 走 `launch_core_engines`，或在 headless 里自行绑定握手 socket 并调用 `wait_for_engine_startup`。
   - 验证方式：`vllm serve <model> --headless --tensor-parallel-size 1` 能越过握手进入 worker 初始化，不再 5 分钟超时。
10. **云端图捕获报 `ori_kv head dimension ... 512. It should be 608.`**：950DT（A5）上 DeepSeek‑V4 的注意力计划与 KV 缓存 dtype 必须配套：
    - `cache_dtype=fp8` → FP8 计划 `mixed_quant_sparse_flash_mla_fp8`，SWA 缓存行宽 `head_dim + 96 = 608`
      （`attention/dsa_attn_kv_plan.py:246-273`、`models/deepseek_v4/model.py:131-144`）；
    - `cache_dtype=bfloat16` → BF16 计划 `sparse_flash_mla`，行宽 512；
    - **`auto`（vLLM 默认）不成立**：缓存落到模型 dtype（bf16，512），计划却仍是 FP8，于是算子在图捕获的 warmup 里拒绝。
    本包云端因此默认 `--kv-cache-dtype fp8`（官方 950DT 配方也是它）；想走 BF16 计划就 `LWD_CLOUD_KV_CACHE_DTYPE=bfloat16`。
    边端**不要**加这个参数（它没有 KV cache，且 910B4 不支持 FP8 attention，`platform.py:511-512` 会断言失败）。
11. **日志级别**：`VLLM_LOGGING_LEVEL` / `VLLM_LWD_LOG_LEVEL` 默认 `INFO`（拉起阶段要看链路/握手进展）。
    压测时改成 `ERROR`：`VLLM_LOGGING_LEVEL=ERROR VLLM_LWD_LOG_LEVEL=ERROR bash cloud.sh`。

## 9. 本目录做过的校验

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| 脚本语法 | `bash -n` × 4 | 全部通过 |
| 拓扑合法性 | `check_topology.sh`（直接跑上游 `vllm/config/lwd/topology.py`） | PASS，`digest=2066bf66978e960b`（工作区代码更新后，与 243 上打印的一致）；边端无端口、云端 `ctrl=6100 data=7200`、`ranks` 为空、`stage_role` 为空 |
| 命令行/环境 | `bash cloud.sh --dry-run`、`bash edge.sh --dry-run` | 输出完整 argv 与 39 个环境变量；`VLLM_USE_V2_MODEL_RUNNER` 未设置、`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000`；边端 argv 的模型是 `/home/weight/...`、云端是 `/weight/...`；边端 `--safetensors-load-strategy lazy`，云端无该参数（默认 auto）；云端 argv 为 `--host 127.0.0.1 --port 9070` + `--kv-cache-dtype fp8`，`LWD_CLOUD_HEADLESS=1` 时才换成 `--headless` |
| RoCE 设备探测 | 假 sysfs 树（`rocep131s0f0` / `rocep145s0f0`，state=ACTIVE） | 正确得到 `UCX_NET_DEVICES=rocep131s0f0:1,enp131s0f0` / `rocep145s0f0:1,enp145s0f0` |
| GID 固定值 | 假 sysfs 里把本机 IP 的 RoCE v2 IPv4 GID 放在 150→index 10、243→index 1 | 默认分别得到 `UCX_IB_GID_INDEX=10` / `1`，无告警 |
| GID 值不对 | 把 150 的固定值改成 index 3（GID 表里是别的 IP） | WARNING 打印实际 type/GID 与查看路径，仍按给定值使用 |
| GID 自动探测 | 把固定值置空 | 自动找到 index 10（与固定值一致） |
| TCP 退化 | 假 sysfs 无 IB 设备 / `LWD_UCX_TCP_ONLY=1` | 两条路径都得到 `UCX_TLS=tcp,self` + `UCX_NET_DEVICES=<网卡>` 并打印 WARNING |
| 云端监听等待 | 本机起两个 TCP 监听模拟 6100/7200 | 成功路径立即放行；端口不通时 3s 后 `exit 7` 并给出提示；`LWD_SKIP_CLOUD_WAIT=1` 直接跳过 |

**没有做的**（需要真机）：NPU 上真正拉起、150/243 的 RoCE 设备名与 GID、FP8 权重在 8×96 GiB 上的显存余量、
DSV4 在非 PD LWD 下的端到端正确性（本仓现有包都是 Qwen3.6 的 PD 场景）、`tid2eid` 在 0731 权重里的实际命名。

## 10. 常用可调项（`env.sh`，都可提前 export 覆盖）

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `LWD_MAX_MODEL_LEN` | `65536` | 上下文长度；FP8 全量权重在 8×96 GiB 上占大头，显存不够先降它 |
| `LWD_MAX_NUM_SEQS` / `LWD_MAX_NUM_BATCHED_TOKENS` | `128` / `8192` | **两端必须相同** |
| `LWD_GPU_MEM_UTIL` | `0.90` | 显存利用率 |
| `LWD_ENABLE_PREFIX_CACHING` | `1` | **两端必须相同** |
| `LWD_ENABLE_EXPERT_PARALLEL` | `1` | 云端 MoE 专家并行（官方 DSV4 配方） |
| `LWD_CLOUD_KV_CACHE_DTYPE` | `fp8` | 云端 `--kv-cache-dtype`；950DT 上只能 `fp8`（默认）或 `bfloat16`，**不能是 `auto`**，见 §8.10 |
| `LWD_CLOUD_CUDAGRAPH_MODE` | `FULL_DECODE_ONLY` | 置空则云端 `--enforce-eager`（启动更快、decode 吞吐略低） |
| `LWD_CLOUD_LOAD_STRATEGY` | 空（auto） | 置 `prefetch` 更快，但云端要有装得下全量权重的内存 |
| `LWD_ENABLE_MTP` | `0` | LWD 云端只有 `method=mtp` 的适配路径，且要求 checkpoint 带 `mtp.*` 与 `num_nextn_predict_layers`；0731 官方配方用的是 `dspark`，它在 LWD 下**没有**任何适配代码，所以首轮保持 0 |
| `LWD_UCX_TCP_ONLY` | `0` | 1 = 固定 TCP |
| `LWD_UCX_NET_DEVICES_EDGE` / `_CLOUD` | 空 | 显式指定 `UCX_NET_DEVICES` |
| `LWD_EDGE_UCX_IB_GID_INDEX` / `LWD_CLOUD_UCX_IB_GID_INDEX` | `10` / `1` | 两机实测的 RoCE v2 IPv4 GID index；置空则自动探测（§6） |
| `LWD_UCX_IB_GID_INDEX` | `5` | 固定值与自动探测都拿不到时的最后回落（194/195/17/231 上验证过的值） |
| `LWD_UCX_LIB_DIR` | `$CODEBASE_DIR/ucx/lib` | libucp 所在目录 |
| `LWD_CLOUD_HCCL_EXPANSION_MODE` | `AIV` | 950DT 官方配方用 `CCU_SCHED`；首轮沿用所有已验证 LWD 包的 `AIV`，云端成为瓶颈后再切 |
| `LWD_SKIP_CLOUD_WAIT` / `LWD_CLOUD_WAIT_S` | `0` / `1800` | 边端是否/多久等待云端监听 |
| `LWD_EDGE_PORT` | `9060` | 边端 API 端口（唯一对外端口） |
| `LWD_CLOUD_HEADLESS` | `0` | 1 = 云端 `vllm serve --headless`（不起 API server）。**本分支会卡在握手**，见 §8.9 |
| `LWD_CLOUD_HOST_BIND` / `LWD_CLOUD_PORT` | `127.0.0.1` / `9070` | 云端 API server 的绑定地址/端口；`LWD_CLOUD_HEADLESS=1` 时不生效。云端 `ctrl_port`/`data_port` 在拓扑里 |
| `LWD_EDGE_DEVICES` / `LWD_CLOUD_DEVICES` | `1` / `0,1,2,3,4,5,6,7` | `ASCEND_RT_VISIBLE_DEVICES` |

> 云端起 API server 但只绑回环：边端对云端没有任何 HTTP 调用，对外开一个端口没有意义。
> `LWD_CLOUD_HEADLESS=1` 可以彻底去掉它，但本分支的 headless 起不来（§8.9），所以默认保留回环 API server。

## 11. 真机首跑记录（2026-12-09，云端 243）

第一次在 243 上拉起云端得到的事实，后续改动都以它为准：

- **权重是 FP8，不是 BF16**：日志 `Auto-detected quantization method 'fp8' from model files`，随后被 DeepSeek‑V4 的钩子改写成
  `deepseek_v4_fp8`（`vllm/models/deepseek_v4/quant_config.py:134-152`），所以会出现"user explicitly specified
  '--quantization deepseek_v4_fp8'"。脚本**不传** `--quantization`；若加载阶段报量化相关错误，按这条 WARNING 的提示改成 `--quantization fp8`。
- **拓扑 digest 是 `2066bf66978e960b`**：首跑时本工作区的 vllm 比设备旧（`LwdPdConfig` 里还没有 `edge_unembed_max_rows` /
  `edge_unembed_wait_us`），所以当时本地算出的 `f76469b2af57abfb` 与设备不同。工作区代码更新后，本地 `check_topology.sh`
  复现了同一个 `2066bf66978e960b`。digest 只要求**边、云两端一致**（运行时不比对），随 vllm 版本变化不代表配置有问题。
  （日志里的 `cloud_cards` 只是 `log_lwd_config` 的快照键，不是 `LwdConfig` 的字段。）
- **`platform.py:945` 要求 `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` 大于 HCCL 算子超时**（243 上是 1836s），`env.sh` 已默认 3000。
- **headless 起不来**（握手无人应答，§8.9），已退回"云端起 API server 但只绑回环"。
- **第二次拉起走到图捕获时挂在稀疏注意力算子**：`ori_kv head dimension ... 512. It should be 608.`
  根因是漏了 `--kv-cache-dtype fp8`（950DT 上 `auto` 会混用 FP8 计划与 bf16 SWA 缓存），已补上，§8.10 有完整证据链。
- **RoCE GID index 实测值**：150 是 `10`、243 是 `1`（承载本机 IP 的 RoCE v2 IPv4 GID），已按主机固定在 `env.sh`，见 §6。
- 边端（150）尚未拉起；RoCE 设备名/GID、`tid2eid` 表、显存余量都还没有真机结论。

## 12. 两仓代码更新后的核对（2026-12-09）

vllm `c0d6260764..81346b242c`（5 个提交）与 vllm-ascend `c744bd7a5c^..288c3e2d51`（7 个提交）逐项核过，
**本包不需要任何必改项**：拓扑、脚本参数、环境变量都不用动。

| 改动 | 对本包的影响 |
| --- | --- |
| 拓扑新增 `pd.edge_unembed_max_rows` / `pd.edge_unembed_wait_us`（默认 0；非 PD 下给 `edge_unembed_max_rows` 会被拒） | 我们不写这两个字段，默认 0，校验通过；只让 digest 变了（见 §11） |
| 边端 PD admission 独立进程、UNEMBED 跨 DP 合批 | 全部 `pd.enabled` 门控，非 PD 不会 import 相关模块、不会多进程 |
| 边端 CPU embedding / CPU upload（`lwd_cpu_upload.py`、`lwd_edge_embedding_device`） | **默认关**（`"npu"`），需要 `--additional-config` 里写 `"lwd_edge_embedding_device":"cpu"` 才开，见下 |
| host 数据面每 rank 内存预算 12 GiB → 64 GiB（`lwd_host_channels.py:201`） | 纯放宽；我们一条边云连接只占几百 MiB |
| `ucx_io.py` 发送路径重构（100 行） | `_HS_TIMEOUT_S=600.0`、`BLOCKS_PER_CHANNEL=4` 未变，边端等链路仍是 **605s** |
| 删除 `VLLM_ASCEND_LWD_EDGE_SKIP_SAMPLE` 诊断开关 | 本包没有设置它；UNEMBED 相关日志行格式变了，但本包不解析日志 |
| `vllm/entrypoints/cli/serve.py` | **未变**，`run_headless` 仍无握手应答者（§8.9），所以默认仍是回环 API server |

两点提醒：

- **两仓必须同步**：边端 worker 现在无条件读 `lwd_config.pd.edge_unembed_max_rows` 与 `lwd_batch.extra_unembed_frames`
  （`worker/lwd_edge_model/lwd_edge_worker.py:54-55`、`:212-222`），vllm 旧于这批提交会在边端 `init_device` 报 `AttributeError`。
  现在两仓都是最新，digest 也对上了。
- **可选的边端 CPU embedding**（默认关，首轮不建议开）：边端 `--additional-config` 加 `"lwd_edge_embedding_device":"cpu"`。
  门控是 edge 角色 + host 数据面 + TP=1 + `model_type=deepseek_v4`（我们都满足）；开启后边端会多占主机内存
  `vocab × hidden × 2 B`、在 `VLLM_RPC_BASE_PATH`（默认 `/tmp`）下建 ZMQ ipc、多两个线程；云端不需要改。
