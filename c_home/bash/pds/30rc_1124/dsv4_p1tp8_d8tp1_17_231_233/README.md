# dsv4_p1tp8_d8tp1_17_231_233：DeepSeek‑V4‑Flash‑0731‑w8a8 边云式 PD 分离（17 边 / 231 Prefill / 233 Decode）

**边云式 = 有 LWD 控制面**：边端（17）负责分词、embedding、采样与对外 API；云端 prefill（231）跑 1 DP × 8 TP，
decode（233）跑 8 DP × 1 TP（每个 DP rank 一个独立引擎进程）；P→D 的 KV 走 MooncakeConnectorV2，边云数据面走 UCX。

```
client ──9060──▶ edge (17, NPU 0, TP=1 DP=1)
                   └──▶ PD proxy (231:8650, CPU)
                          ├── cloud 0 prefill  coord 8460       231 NPU 8-15  kv_producer 31000
                          └── cloud 1 decode   coord 8470-8477  233 NPU 8-15  kv_consumer 31100 起（每 rank +100）
                                   ▲  KV: MooncakeConnectorV2 P→D
                   edge ──UCX host 数据面──▶ 两个 cloud（ctrl 6260 / 6270-6277，data 7260 / 7270-7277）
```

目录名 = `{方案}_p{P的DP}tp{P的TP}_d{D的DP}tp{D的TP}_{边端主机}_{P主机}_{D主机}`。

## 1. 拓扑

| 角色 | 主机 | 卡 | 并行 | 端口 |
| --- | --- | --- | --- | --- |
| edge | `76.76.26.17` | NPU `0` | TP=1 / DP=1 | **对外 9060**，master 29537 |
| proxy | `76.76.26.231` | — | — | 8650 |
| cloud 0 / prefill | `76.76.26.231` | NPU `8-15` | **1 DP × 8 TP** | API 8360（回环）、ctrl 6260、data 7260、coord 8460、master 29701、DP rpc 13445、KV 31000 |
| cloud 1 / decode | `76.76.26.233` | NPU `8-15`（每 rank 1 张） | **8 DP × 1 TP** | API 8370-8377（回环）、ctrl 6270-6277、data 7270-7277、coord 8470-8477、master 29711-29718、DP rpc 13446、KV 31100 / 31200 / … / 31800 |

- 模型：17 `/home/extra/deepseek-v4-flash-0731-w8a8`，231 `/mnt1/deepseek-v4-flash-0731-w8a8`，233 `/mnt/mnt1/deepseek-v4-flash-0731-w8a8`（三机文件系统不共享）。
- 网卡 / UCX 设备：17 `enp189s0f0` + `rocep67s0f0:1,enp67s0f0np0`；231、233 `enp196s0f0` + `rocep162s0f0:1,enp162s0f0`。
- 边端不监听任何 LWD 端口；9060 是唯一需要对外开放的端口。proxy（8650）在 231 上，coord 端口在 231 / 233 上。

## 2. 文件

| 文件 | 作用 |
| --- | --- |
| `env.sh` | 全部常量、运行时环境、按角色（edge / prefill / decode）选择 IP / 网卡 / UCX 设备、启动前检查、`--dry-run` |
| `edge.sh` | 边端（17，NPU 0）；**最后启动** |
| `cloud_p.sh` | 云端 prefill（231，NPU 8-15），单个引擎进程 |
| `cloud_d.sh` | 云端 decode（233，NPU 8-15），循环拉起 8 个 rank 进程 |
| `start_proxy.sh` | `python -m vllm.v1.lwd_control.pd.proxy`（**不是**集中式用的 `load_balance_proxy_server_example.py`） |
| `pd_host_topology.yaml` | LWD 拓扑（`lwd_cluster` + `pd.enabled: true` + 两个云实例）；**三台主机必须用同一份** |
| `pd_proxy.json` | proxy 的投递目标：prefill dp0→8460，decode dp0..7→8470..8477（即拓扑里的 `coord_port`） |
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

# 2) 233 · Decode（8 个 rank 在同一个终端里）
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
  -d '{"model":"dsv4","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"max_tokens":32,"stream":true}'
```

`--dry-run` 只打印将要执行的命令行与关键环境变量，不启动任何进程：`bash cloud_p.sh --dry-run`（decode 打印 8 份，每 rank 一份）。

**日志**：`logs/{edge,proxy,prefill-rank0,decode-rank0..7}.log`，每份的第一行是实际执行的命令。按 Ctrl+C 停止。

**拉起后的自检**（只读，不启停进程）：

```bash
bash verify_dp.sh                 # 自动判定本机角色（17 = edge，231 = prefill，233 = decode）
bash verify_dp.sh --role decode   # 强制角色
bash verify_dp.sh --quick         # 跳过最后那次真实请求
```

## 4. 与源目录的对应关系

本包的全部参数取自 `private_home/vllm_script/new-lwd-pd-17-231-233-8tp8d`（下称"源目录"），只改了组织方式：

| 源目录 | 本包 |
| --- | --- |
| `start.sh {decode,prefill,proxy,edge}` | `cloud_d.sh` / `cloud_p.sh` / `start_proxy.sh` / `edge.sh` |
| `env.sh` + `common.sh`（`engine_env` / `serve` / `cloud_rank` / `run_service`） | `env.sh`（`lwd_host_env` / `lwd_runtime_env` / `lwd_run`）+ 各角色脚本里显式的完整命令 |
| `launch_online_dp.py`（为每个 DP rank 拉一个进程） | `cloud_d.sh` 里的 shell 循环 |
| `render_config.py` + `lwd_host_topology.yaml.in` + `runtime/` | 静态的 `pd_host_topology.yaml`、`pd_proxy.json` |
| `start.txt` | 本 README |

**保持不变的内容**：

- 主机、网卡、UCX 设备、NPU 卡位（云端卡 8-15，边端卡 0）。
- 三个角色各自的模型路径；全部端口及其"起始值 + DP rank"的分配规则（KV 端口为起始值 + rank × 100）。
- 每一条 `vllm serve` 参数，连顺序都一致；条件参数也沿用源目录的规则：`--kv-cache-dtype` 只在设置了 KV cache dtype 时传（默认空，不传），`--data-parallel-rank` 只在 DP > 1 时传。
- 运行时环境变量（UCX、HCCL、OMP、`VLLM_USE_V2_MODEL_RUNNER=0` 等），含各角色的差异：prefill `HCCL_BUFFSIZE=1200` + `HCCL_OP_EXPANSION_MODE=AIV`；decode `HCCL_BUFFSIZE=1800`、不设 `HCCL_OP_EXPANSION_MODE`；边端 `AIV`。
- 拓扑内容（`in_process`、up/down buffer 128/32、握手超时 3600s、租户密钥、`consumer_id: edge-17`、`enforce_mm_abi_match: false`）与 proxy 路由；拓扑里的 `pd_proxy_url` 见下方改动。
- 日志行为：实际命令作为日志首行，输出 tee 到 `logs/<角色>.log`。

**相对源目录的两处改动**：

- `VLLM_LOGGING_LEVEL=ERROR`、`VLLM_LWD_LOG_LEVEL=ERROR`（`env.sh` 的 `lwd_log_env`，四个脚本都调用）。
- proxy 从源目录的 17 改到 231：`LWD_PROXY_HOST` 与拓扑里的 `pd_proxy_url`（`76.76.26.17:8650` → `76.76.26.231:8650`），端口不变。

**引擎进程的环境**与源目录逐项一致（见 §6），为此：

- `env.sh` 里的常量都**不 export**（vLLM 不读任何 `LWD_*` 变量）；源目录里同名的 `CODEBASE_DIR`、`LWD_PYTHON`、`LWD_UCX_LIB_DIR`、`UCX_TLS` 也不 export，`UCX_TLS` 只在 `lwd_host_env` 里为三个引擎 export，与源目录 `engine_env` 的做法一致。
- 源目录导出的 `EDGE_HOST`、`TENANT_KEY_FILE`、`P_*`、`D_*`、`PROXY_*`、`LWD_DEVICE_OFFSET` 是它自己的 `render_config.py` / `launch_online_dp.py` 读的，本包不需要，所以不出现在引擎环境里。

## 5. 可调项

`env.sh` 里的常量都可以提前 export 覆盖（`LWD_EDGE_HOST`、`LWD_*_PORT_BASE`、`LWD_DEVICE_OFFSET`、`LWD_*_DP_SIZE` / `LWD_*_TP_SIZE`、`LWD_*_MODEL` 等）。改端口基数或并行度时要同步改 `pd_host_topology.yaml` / `pd_proxy.json`，`check_configs.py` 会逐项比对；`cloud_p.sh` 只拉一个引擎，`LWD_PREFILL_DP_SIZE` 必须是 1。

运行时环境变量（`UCX_*`、`HCCL_*`、`OMP_*`、`VLLM_*`）按源目录的做法无条件赋值，外部同名变量不会生效。日志级别固定为 ERROR，排障时临时改 `lwd_log_env`。

## 6. 本目录做过的校验

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| 脚本语法 | `bash -n` × 6；shellcheck 0.11（`-S style`） | 全部通过，无告警 |
| 命令行与环境 | 用一个只记录、不执行的 `python3` 垫片，分别跑源目录的 `run_edge.sh` / `run_prefill.sh` / `run_decode.sh` × 8 / `start.sh proxy` 和本包的四个脚本，逐条比对 argv 与完整环境 | 10 条引擎启动的 argv 完全一致（55 / 91 / 94×8 个 token）；proxy 的 argv 只有 `--host` 不同（`76.76.26.17` → `76.76.26.231`）；环境只多出两个日志级别，源目录自己导出的 15 个内部变量（§4）不在其中 |
| 拓扑 | 用上游 `vllm/config/lwd/topology.py` 的 `LwdTopology.from_file` 分别加载源目录 `runtime/lwd_host_topology.yaml` 与本包 `pd_host_topology.yaml` | 语义快照只差 `edges[0].coordination.pd_proxy_url`（17 → 231）；本包 `digest` 为 `1db3b8524825d73f`，源目录为 `16919264ea13c9b4`（digest 随 vllm 版本变化） |
| proxy 路由 | `pd_proxy.json` 与源目录 `runtime/pd_proxy.json` 逐字段比较 | 相同 |
| `check_configs.py` | 在本包上运行；再在副本上分别改错 decode 的 coord 端口基数、`kv_port` 算式、日志级别、proxy 主机（只改 `env.sh`） | 本包 PASS；四种改错都被拦下 |
| 拉起路径 | 用垫片真实执行四个脚本（不启动 vLLM） | decode 拉起 8 个进程、生成 8 份日志（日志首行是各自的命令），全部退出码 0 |

**没有做的**（需要真机）：在 NPU 上真正拉起；231 / 233 上 `rocep162s0f0` 是否可用；显存利用率 0.94 / 0.95 在 8 卡上的实际余量；端到端正确性。
