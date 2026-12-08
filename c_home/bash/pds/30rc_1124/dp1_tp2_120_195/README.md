# dp1_tp2_120_195：边端 120 + 云端 195 的边云 PD 拉起

目录名 = `dp{每云 DP 数}_tp{每副本 TP 数}_{边端主机}_{云主机}`：每个云实例 1 个 DP、每个云副本 TP=2，
边端 `76.76.26.120`（TP=1），云端 `76.76.26.195`。

## 1. 这是什么

在 [../sidecar](../sidecar/README.md)（194/195 上 curl 验证过的 `v30_rc` 配置）基础上**只换边端主机**：
`76.76.26.194` → `76.76.26.120`。云侧完全不动：195 上仍是 prefill（云实例 0，NPU `0,1`）与
decode（云实例 1，NPU `2,3`）两个实例，各 1 DP × TP=2，传输仍是 `sidecar`。

| 项 | 值 |
| --- | --- |
| 目标代码 | 两仓 `feat/pd-sep-lwd-v0.30.0` |
| 拓扑场景 | `lwd_cluster`（1 边 × 2 云，全互联），`pd.enabled: true` |
| 数据面 | `host`（UCX over RoCE），`deployment: sidecar` |
| 缓冲区 | `up_buffer_size: 256` / `down_buffer_size: 32`（PD 要求显式 UP 块） |

## 2. 部署拓扑

| 角色 | 机器 | NPU | 入口端口 | master | 模型路径 |
| --- | --- | --- | --- | --- | --- |
| edge（instance 0） | `76.76.26.120` | `4` | `8510` | `29527` | `/weight/Qwen3.6-27B/` |
| cloud 0 / prefill | `76.76.26.195` | `0,1` | `8600` | `29525` | `/home/weight/Qwen3.6-27B/` |
| cloud 1 / decode | `76.76.26.195` | `2,3` | `8601` | `29526` | `/home/weight/Qwen3.6-27B/` |
| PD proxy | `76.76.26.195` | — | `8102` | — | — |

- **边端用 NPU `4`**：与 `../sidecar` 相同，也是 16-120 那次部署在 120 上实际用的卡
  （那次 rank table 里 `device_id 4`，`device_ip 136.120.4.2`）。
- **模型路径逐机不同**：120 是 `/weight/Qwen3.6-27B`（与 194 相同的位置），195 是
  `/home/weight/Qwen3.6-27B/`。两台机器的文件系统不共享，脚本里按字面写死。
- 拓扑内端口（与 `../sidecar` 相同）：P `ctrl_port 6100` / `data_port 7200` / `coord_port 8100`；
  D `ctrl_port 6101` / `data_port 7201` / `coord_port 8101`；Mooncake `kv_port 14579 / 14580`。
- 边端入口 `8510`、master `29527` 与 194 那套相同：194 不在本部署里，120 上不存在端口冲突。
- 连接数：边只有原生 DP=1，连每个云 DP 一条 → 2 条连接，每条 UP/DOWN 两条 UHC1 link，
  边端启动时要等 4 条 IO。
- host 内存估算（`vllm_ascend/.../host/lwd_host_channels.py:201-216`）：`links = 2 × 连接数`，
  `need = (links/2) × 4 × (up + down)` → `2 × 4 × (256 + 32) = 2304 MiB`，远低于固定预算 12 GiB。

## 3. 与 `../sidecar` 的差异（只有边侧）

| 位置 | `../sidecar` | 本目录 |
| --- | --- | --- |
| `edges[0].dp[0].addr` | `76.76.26.194` | `76.76.26.120` |
| `edge.sh` 的 `VLLM_HOST_IP` / `MASTER_ADDR` / `--master-addr` | `76.76.26.194` | `76.76.26.120` |
| `edge.sh` 的 `UCX_NET_DEVICES` | `rocep67s0f0:1,enp67s0f0np0`（`env.sh` 默认） | `rocep131s0f0,enp131s0f0`（`edge.sh` 在 source `env.sh` **之前**导出） |
| `edge.sh` 的 `UCX_IB_GID_INDEX` | `5`（`env.sh` 默认） | `0`（同上） |
| `edge.sh` 的 `RANK_TABLE_FILE` | 不涉及 | 显式 `unset`（见 §7） |
| `env.sh` | — | 只改注释；运行时变量、UCX 调优、预检逻辑逐字不变 |
| 云侧 4 个文件 | — | 逐字不变（`cloud_p.sh` / `cloud_d.sh` / `start_proxy.sh` / `pd_proxy.json`） |
| `check_configs.py` | — | 逐字节相同（未改动） |

`ASCEND_RT_VISIBLE_DEVICES` 仍是 `4`，与 `../sidecar` 相同。边端那两项 UCX 覆盖写成 `${VAR:-...}`，
所以 `UCX_NET_DEVICES=... UCX_IB_GID_INDEX=... bash edge.sh` 仍然优先。云侧两个启动器不导出它们，
沿用 `env.sh` 里 194/195 的默认值——195 要的就是那一份。

## 4. 文件

| 文件 | 作用 |
| --- | --- |
| `pd_host_topology.yaml` | LWD 拓扑（1 边 + 2 云实例）；**两台机器必须用同一份** |
| `env.sh` | 公共环境：v30_rc 的运行时变量（HCCL/UCX/日志/libucp 路径）、`--dry-run`、libucp 预检 |
| `edge.sh` | 边端（120，NPU 4，API 8510，instance 0） |
| `cloud_p.sh` | 云 P（195，NPU 0,1），Mooncake producer |
| `cloud_d.sh` | 云 D（195，NPU 2,3），Mooncake consumer + `FULL_DECODE_ONLY` + 显式 capture sizes |
| `start_proxy.sh` | LWD PD proxy（`python3 -m vllm.v1.lwd_control.pd.proxy`，**不是**集中式那个 LB proxy） |
| `pd_proxy.json` | proxy 目标表：prefill → `8100`、decode → `8101`（与拓扑 `coord_port` 一一对应） |
| `check_configs.py` | 拓扑/proxy 自检；与 `../sidecar/check_configs.py` 逐字节相同 |

## 5. 启动

把整个目录拷到两台机器的同一路径，**两台必须用同一份 `pd_host_topology.yaml`**。

```bash
python3 check_configs.py        # 改过地址/端口后先自检（纯标准库）

# 云端 195：按顺序，各占一个终端
bash cloud_p.sh
bash cloud_d.sh
bash start_proxy.sh

# 边端 120：最后启动（只有边端会阻塞等链路，605s/条 IO，最坏 4 条）
bash edge.sh
```

curl 自测（打到边端 8510）：

```bash
curl -s http://76.76.26.120:8510/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

首轮拉起建议开日志：`VLLM_LOGGING_LEVEL=INFO VLLM_LWD_LOG_LEVEL=INFO bash edge.sh`
（默认 ERROR；LWD 链路/握手进展是 WARNING 级、KV 与 Mamba cache 统计是 INFO 级，
ERROR 下启动卡住会表现为"静默无输出"）。

## 6. 本目录做过的校验（可复现）

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| 配置合法 | `check_configs.py`（纯标准库） | **PASS**（topology / proxy / launch parity）；host 内存估算 2304 MiB/rank（预算 12288） |
| 脚本语法 | `bash -n` × 5（Git Bash） | 全通过 |
| 入口可用 | 4 个入口 `--dry-run`，与 `../sidecar` 的 dry-run 逐项 diff | 全通过；差异只有两类：边端的 `--master-addr` / `VLLM_HOST_IP` / `MASTER_ADDR`（194→120）、`UCX_NET_DEVICES` / `UCX_IB_GID_INDEX`；四个入口的拓扑/proxy 配置路径（目录名） |
| `RANK_TABLE_FILE` 兜底 | `RANK_TABLE_FILE=/tmp/old.json bash -x edge.sh --dry-run` | 打印 `[LWD][preflight] note: unsetting RANK_TABLE_FILE=...`，trace 里有 `unset RANK_TABLE_FILE`；不设该变量时无输出 |
| 云侧未改动 | `cmp` 4 个云侧文件 | 与 `../sidecar` 逐字节相同 |
| 边端改动范围 | `git diff --no-index ../sidecar/edge.sh edge.sh` | 只有 §3 表里的地址 / UCX 两项 / `RANK_TABLE_FILE` 兜底（外加注释） |
| 行尾 | 读文件统计 CR；`git ls-files --eol` | `.sh` / `.yaml` / `.json` / `.gitattributes` 均为 LF；`check_configs.py` 与 `../sidecar` 逐字节相同（工作区副本是 CRLF，入库按 `.gitattributes` 归一为 LF，与 `../sidecar` 的 blob 一致） |
| **未做** | 真机拉起 | 需要 NPU / UCX / Mooncake；权威校验是三个进程启动时打印的 `[LWD][config] ... digest=<16 hex>` 三者相同 |

## 7. 不需要 rank_table.json

`RANK_TABLE_FILE` 是 CANN-HCCL 的变量：导出后 HCCL 的进程组按表建链，而不是按进程组自己推导
（`vllm-ascend/lwd_edge_cloud_launch_analysis.md` §3.1："给出后 HCCL 按表建链，而不是按 env 推断"）。
16-120 那次需要它，是因为边和云在**同一个 HCCL world** 里：`private_home/76.76.26.16_2026-09-11_18_29_28.log`
里 `world_size=3 rank=1/2 ... backend=hccl`，120 的 1 张卡是 rank 0，16 的 2 张卡是 rank 1/2；
`ProcessGroupHCCL.cpp` 的 "using the RANK_TABLE_FILE method" warning 就是那次建链时打的。

本部署没有跨机 HCCL world，不需要这张表：

- 拓扑是 `data_plane_comm: host` + `pd.enabled: true`。`vllm/config/lwd/topology.py:434` 规定 PD 分离必须用
  host 数据面；host 数据面下"边云不共享 HCCL world，各侧是独立 torch world"
  （`vllm/AGENTS.md`、`vllm/docs/design/lwd_host_data_plane.md`）。
- 边端 TP=1、DP=1，是 120 上的单进程；云侧 P / D 各 TP=2，都在 195 本机内。
  跨机流量走 LWD host 数据面（UCX over RoCE），不经过 HCCL。
- 两仓 `feat/pd-sep-lwd-v0.30.0` 都没有代码读 `RANK_TABLE_FILE`（`git grep` 为空）；
  读它的只有 CANN / torch_npu 建 HCCL 进程组的时候。

因此 `edge.sh` 在 source `env.sh` **之前显式 `unset RANK_TABLE_FILE`**：120 上如果还残留着 16-120 那次导出的值，
HCCL 建进程组时会按那张旧表（120 + 16 三卡）走，而不是按本部署的进程组——可能表现为启动卡住或建链失败
（未在真机复现）。原先有值时会打印一行 `[LWD][preflight] note: unsetting RANK_TABLE_FILE=...`。

## 8. 上机前先确认（120 侧没有验证过的环境事实）

1. **RoCE 设备名与 gid**：`rocep131s0f0,enp131s0f0` + gid index `0` 是按 120 的实际配置写死的，
   **没有在真机上验证过**。194/195 那份带 `:1` 端口后缀（`rocep67s0f0:1,enp67s0f0np0`）而 120 这份不带；
   上机先 `ucx_info -d` 核对设备名与端口，再看 GID 表（`ibv_devinfo -v`）确认 gid `0` 是 RoCE v2 的
   IP GID。两端 gid index 不同（195 用 5、120 用 0）是各自的本地配置，但要求两侧 RoCE 模式一致、
   二层互通——握手失败先查这里。不一致时不必改脚本：
   `UCX_NET_DEVICES=... UCX_IB_GID_INDEX=... bash edge.sh`。
2. **NPU `4` 是否空闲**：16-120 那次用的就是这张卡；上机先 `npu-smi info` 确认没有残留进程。
3. **libucp 目录**：默认沿用 `/vllm-workspace/ucx/lib`（194/195 的位置）。120 上若不在这里，
   `LWD_UCX_LIB_DIR=<dir> bash edge.sh`。缺库会在启动前预检时 `exit 3`。
4. **租户密钥**：120 上要有 `/vllm-workspace/lwd_tenant.key`（拓扑里 `tenant_key_file`）。
   边侧第一次 probe 时才读，文件不存在不会导致启动失败，而是**每个请求在 probe 时报错**。
5. **代码与权重**：120 上两仓代码在 `/vllm-workspace`（`CODEBASE_DIR`，决定 `PYTHONPATH` 与默认
   libucp 目录），权重在 `/weight/Qwen3.6-27B`。
6. **sidecar 前置条件**：每机一个 transport daemon，由该机首个引擎进程拉起，依赖 `memfd_create`
   与可写的 `/tmp`（ctl socket `/tmp/lwd-host-comm-<uid>.sock`）。容器若禁 memfd，
   把拓扑里 `deployment: sidecar` 改成 `in_process`（两端同改）。
7. **网络**：120 要能连到 195 的 `8102`（proxy）、`6100/6101`（控制面）、`7200/7201`（数据面握手），
   且两机之间 RoCE 可达。

## 9. 排障要点

1. **边端启动会静默等链路**：单条 `wait_ready` 超时 `605s`，逐条串行，最坏约 40 分钟；云侧不会等边。
2. **缺 libucp 会伪装成网络问题**：最后只报 `[LWD][handshake] host link not ready`。
3. **两份拓扑必须一致**：三个进程日志里的 `[LWD][config] ... digest=<16 hex>` 要相同，
   不一致就是文件没同步（`sha256sum` 对一下）。
4. **先看云端的 listener 是否就绪**：
   `[LWD] host listener bound for cloud=0 dp_idx=0 on 76.76.26.195:7200`，
   `ss -lntp | grep -E '7200|7201'` 也应能看到。
5. **边端启动时先看有没有 `unsetting RANK_TABLE_FILE` 这行提示**：有就说明环境里残留着 16-120 那次的值
   （见 §7），脚本已替你去掉。
