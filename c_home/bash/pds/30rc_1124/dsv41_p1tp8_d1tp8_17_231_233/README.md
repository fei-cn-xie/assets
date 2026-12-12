# dsv41_p1tp8_d1tp8_17_231_233：DeepSeek‑V4.1‑Flash‑1017‑w4a8 边云式 PD 分离（17 边 / 231 Prefill / 233 Decode）

**边云式 = 有 LWD 控制面**：边端（17）负责分词、embedding、采样与对外 API；云端 prefill（231）和 decode（233）各跑 1 DP × 8 TP，
P→D 的 KV 走 MooncakeHybridConnector，边云数据面走 UCX。

```
client ──9060──▶ edge (17, NPU 0, TP=1 DP=1)
                   └──▶ PD proxy (231:8650, CPU)
                          ├── cloud 0 prefill  coord 8460  231 NPU 8-15  1 DP × 8 TP  kv_producer 31000-31007
                          └── cloud 1 decode   coord 8470  233 NPU 8-15  1 DP × 8 TP  kv_consumer 31100 起
                                   ▲  KV：MooncakeHybridConnector P→D
                   edge ──UCX host 数据面──▶ 两个 cloud（ctrl 6260 / 6270，data 7260 / 7270）
```

目录名 = `{方案}_p{P的DP}tp{P的TP}_d{D的DP}tp{D的TP}_{边端主机}_{P主机}_{D主机}`。

## 1. 拓扑

| 角色 | 主机 | 卡 | 并行 | 端口 |
| --- | --- | --- | --- | --- |
| edge | `76.76.26.17` | NPU `0` | TP=1 / DP=1 | **对外 9060**，master 29537 |
| proxy | `76.76.26.231` | — | — | 8650 |
| cloud 0 / prefill | `76.76.26.231` | NPU `8-15` | **1 DP × 8 TP** | API 8360（回环）、ctrl 6260、data 7260、coord 8460、master 29701、DP rpc 13445、KV 31000-31007 |
| cloud 1 / decode | `76.76.26.233` | NPU `8-15` | **1 DP × 8 TP** | API 8370（回环）、ctrl 6270、data 7270、coord 8470、master 29711、DP rpc 13446、KV 31100 起（只连不绑） |

- 模型：17 `/home/extra/DeepSeek-V4.1-Flash-1017-w4a8`，231、233 `/weight/DeepSeek-V4.1-Flash-1017-w4a8`（三机文件系统不共享）。
- 网卡 / UCX 设备：17 `enp189s0f0` + `rocep67s0f0:1,enp67s0f0np0`；231、233 `enp196s0f0` + `rocep162s0f0:1,enp162s0f0`。
- 每个云端是一个 `vllm serve` 进程，占 8 张卡；prefill 的 Mooncake 握手端口按 TP rank 占用 31000-31007。
- 边端不监听任何 LWD 端口；9060 是唯一需要对外开放的端口。

## 2. 文件

| 文件 | 作用 |
| --- | --- |
| `env.sh` | 全部常量、运行时环境、按角色（edge / prefill / decode）选择 IP / 网卡 / UCX 设备、启动前检查、`--dry-run` |
| `edge.sh` | 边端（17，NPU 0）；**最后启动** |
| `cloud_p.sh` | 云端 prefill（231，NPU 8-15），单个引擎进程 |
| `cloud_d.sh` | 云端 decode（233，NPU 8-15），单个引擎进程 |
| `start_proxy.sh` | `python -m vllm.v1.lwd_control.pd.proxy`（**不是**集中式用的 `load_balance_proxy_server_example.py`） |
| `pd_host_topology.yaml` | LWD 拓扑（`lwd_cluster` + `pd.enabled: true` + 两个云实例各 1 DP）；**三台主机必须用同一份** |
| `pd_proxy.json` | proxy 的投递目标：prefill dp0→8460，decode dp0→8470（即拓扑里的 `coord_port`） |
| `check_configs.py` | 静态自检（拉起**前**）：拓扑形状 / 端口 / 链路、proxy 目标、端口冲突、四个脚本解析出的命令行与环境 |
| `verify_dp.sh` | 只读自检（拉起**后**）：按主机自动判角色，查引擎 / worker 进程数、API 与 coord 端口、一次真实请求 |
| `.gitattributes` / `.gitignore` | 强制 LF 行尾；运行产生的 `logs/` 不入库 |

## 3. 启动

把整个目录拷到三台机器的**同一路径**（`/vllm-workspace` 下要有 `vllm/`、`vllm-ascend/`、`ucx/lib/`），在已加载 CANN 的容器里执行。每个服务占一个前台终端。

```bash
# 0) 可选：先过静态自检（不占 NPU）
python3 check_configs.py

# 1) 17 首次部署：创建租户密钥。后续启动复用同一个文件。
(umask 077; head -c 32 /dev/urandom > /vllm-workspace/lwd_tenant.key)

# 2) 233 · Decode
bash cloud_d.sh

# 3) 231 · Prefill，可以与 Decode 同时加载
bash cloud_p.sh

# 4) 231 另一终端 · Proxy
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

`--dry-run` 只打印将要执行的命令行与关键环境变量，不启动任何进程：`bash cloud_p.sh --dry-run`。

**日志**：`logs/{edge,proxy,prefill-rank0,decode-rank0}.log`，每份的第一行是实际执行的命令。按 Ctrl+C 停止。

**拉起后的自检**（只读，不启停进程）：

```bash
bash verify_dp.sh                  # 自动判定本机角色（17 = edge，231 = prefill，233 = decode）
bash verify_dp.sh --role decode    # 强制角色
bash verify_dp.sh --quick          # 跳过最后那次真实请求
```

## 4. 参数来源

- **模型相关参数**：vllm-ascend 的 DeepSeek-V4.1-Flash A3 1P1D 配方（`docs/source/tutorials/models/DeepSeek-V4.1-Flash.md` §5.2.2），
  按"每个云端 1 DP × 8 TP"调整。配方本身是 prefill DP4/TP4、decode DP8/TP2。
- **部署骨架**：沿用 [`../dsv4_p1tp8_d8tp1_17_231_233`](../dsv4_p1tp8_d8tp1_17_231_233)（V4 0731 的包）：主机、网卡、卡位、端口、LWD 拓扑、UCX 环境、日志行为。

相对 V4 0731 包的变化：

| 项 | V4 0731 包 | 本包 | 依据 |
| --- | --- | --- | --- |
| 模型 | V4-Flash-0731-w8a8 | V4.1-Flash-1017-w4a8 | 需求 |
| decode 并行 | 8 DP × 1 TP（8 个进程） | 1 DP × 8 TP（单进程） | 需求 |
| `--served-model-name` | `dsv4` | `dsv41` | 配方 |
| `--max-model-len` | 135000 | 1048576 | 配方 |
| `--block-size` | 32 | 128 | 配方 |
| tokenizer / tool-call / reasoning parser | `deepseek_v4` | `deepseek_v41` | 配方 |
| KV 连接器 | MooncakeConnectorV2 | MooncakeHybridConnector | 配方 |
| Engram | 无 | `--engram-config '{"cpu_offload":true}'`（两个云端） | 配方，见 §5.1 |
| prefill `--additional-config` | `enable_fused_mc2 0`、`enable_shared_expert_dp false` | `enable_fused_mc2 1`、`enable_flashcomm1 true`、`enable_shared_expert_dp true` | 配方 |
| prefill `--async-scheduling` | 有 | 无 | 配方里 prefill 不开 |
| decode 投机 | dspark 5 token | dspark 5 token，draft `enforce_eager true` | 配方 |
| `--seed` | 无 | 1024 | 配方 |
| `--kv-cache-dtype` / indexer KV dtype | 不传 / `int8` | 都不传 | 配方 |
| `VLLM_ENGINE_READY_TIMEOUT_S` | 1800 | 36000 | 配方（552B 权重） |
| 拓扑 `up_buffer_size` | 128 | 256 | 见 §5.2 |
| prefill 并发 / 显存 | 8 / 8192 / 0.94 | 16 / 8192 / 0.9 | 配方 |
| decode 并发 / 显存 | 56 / 1024 / 0.95（每 rank） | 72 / 512 / 0.95（单引擎） | 配方 |
| 边端并发 / 显存 | 448 / 8192 / 0.94 | 不变 | 沿用 0731 包 |

其余（DP 参数写法、`VLLM_USE_V2_MODEL_RUNNER=0`、HCCL / OMP / UCX 环境、`VLLM_LOGGING_LEVEL=ERROR`、边端参数）不变。

## 5. 需要注意的

1. **Engram 只开 `cpu_offload`**：配方写的是 `{"cpu_offload":true,"dp_shared_memory":true}`，但 `dp_shared_memory` 要求每机 DP > 1 或 PCP > 1
   （vllm-ascend `patch/platform/patch_engram_config.py`），本部署每机只有 1 个 rank，带着它会在配置校验阶段直接报错。Engram 表放在主机内存，需要预留主机内存。
2. **`up_buffer_size` 256 MiB**：UCX 块策略只认识 `deepseek_v4` 和 `qwen*`，`deepseek_v41` 会按显式值生效且不做校验。一帧
   `max_num_batched_tokens × hidden_size × 2` 字节必须放得下；运行时报 `submit_send` fast-fail 时，把拓扑里这个值调大（三台主机同改）。
3. **边云式 + V4.1 没有现成脚本**：代码里有 V4.1 的 LWD 适配（边端做 Engram 哈希、云端持有 Engram 表），但没有可参考的启动脚本，也没有对应测试。
4. **w4a8 未被官方配方覆盖**：配方只写了 w8a8。本包沿用 `--quantization ascend`；vllm-ascend 里有 W4A8 的 MoE 与 fused MC2 实现。
5. **不能与 0731 包同时跑**：共用 231 / 233 的卡和同一批端口。

## 6. 可调项

`env.sh` 里的常量都可以提前 export 覆盖（`LWD_EDGE_HOST`、`LWD_*_PORT_BASE`、`LWD_DEVICE_OFFSET`、`LWD_*_MODEL` 等）。改端口基数或并行度时要同步改
`pd_host_topology.yaml` / `pd_proxy.json`，`check_configs.py` 会逐项比对；两个云端脚本都只拉一个引擎，DP 必须是 1。

运行时环境变量（`UCX_*`、`HCCL_*`、`OMP_*`、`VLLM_*`）按源目录的做法无条件赋值，外部同名变量不会生效。日志级别固定为 ERROR，排障时临时改 `lwd_log_env`。

## 7. 本目录做过的校验

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| 脚本语法 | `bash -n` × 6；shellcheck 0.11（`-S style`） | 全部通过，无告警 |
| `check_configs.py` | 在本包上运行；再在副本上分别改错 decode 的 coord 端口基数、decode 的 `kv_port`、日志级别、proxy 主机、prefill 的 `--engram-config` | 本包 PASS；5 种改错都被拦下 |
| 与集中式包互比 | 用一个只记录、不执行的 `python3` 垫片实跑两包的 prefill / decode；集中式 argv 去掉 `--host`、边云式去掉 3 个 `lwd_config` 参数后逐 token 比对，环境去掉 LWD 专用变量后比对 | prefill（集中式 87 / 边云式 93 个 token）、decode（89 / 95）全部一致；环境一致 |
| 拓扑 | 用上游 `vllm/config/lwd/topology.py` 的 `LwdTopology.from_file` 加载 | 通过，`digest=57fe335e1fda09bd`；边端无端口，prefill `ctrl=6260 data=7260 coord=8460`，decode `6270/7270/8470` |
| 拉起路径 | 用垫片真实执行四个脚本（不启动 vLLM） | 四个服务各一条记录、4 份日志（日志首行是各自的命令），全部退出码 0 |
| `verify_dp.sh` | 三种角色各跑一次（没有引擎在运行） | 无运行时错误，全部报 FAIL（符合预期） |

**没有做的**（需要真机）：在 NPU 上真正拉起；Engram 表在主机内存中的实际占用；`MooncakeHybridConnector` 在边云式 V4.1 下的 KV 握手；
`up_buffer_size` 256 MiB 对这个权重的实际余量；端到端正确性。
