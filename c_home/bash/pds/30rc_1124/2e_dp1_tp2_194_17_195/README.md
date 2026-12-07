# 2e_dp1_tp2_194_17_195：两条边 + 同机 P/D 的边云 PD 拉起（194 / 17 边，195 云）

目录名 = `{边数}e_dp{每云 DP 数}_tp{每副本 TP 数}_{边 0 主机}_{边 1 主机}_{云主机}`。

## 1. 这是什么

在 [../sidecar](../sidecar/README.md)（194/195 上 curl 验证过的 `v30_rc` 配置）基础上**只改边侧**：
1 条边 → 2 条边（194、17）。云侧完全不动：195 上仍是 prefill（云实例 0，NPU `0,1`）与
decode（云实例 1，NPU `2,3`）两个实例，各 1 DP × TP=2，传输仍是 `sidecar`。

| 项 | 值 |
| --- | --- |
| 目标代码 | 两仓 `feat/pd-sep-lwd-v0.30.0` |
| 拓扑场景 | `lwd_cluster`（2 边 × 2 云，全互联），`pd.enabled: true` |
| 数据面 | `host`（UCX/UHC1 over RoCE），`deployment: sidecar` |
| 缓冲区 | `up_buffer_size: 256` / `down_buffer_size: 32`（PD 要求显式 UP 块） |

### 为什么是"两个云实例"而不是"一朵云"

PD 要求**恰好一个 prefill 云和一个 decode 云**（`vllm/config/lwd/topology.py:444-445`），
`stage_role` 是**实例级**字段（`topology.py:272`），Proxy 也禁止 P/D 指向同一个 `cloud_id`
（`vllm/v1/lwd_control/pd/proxy.py:75-76`）。所以"2 边 + 1 个云实例 + PD"在当前分支无法表达；
单云实例对应 `cloud_share`，而 `cloud_share` 与 PD 互斥。本目录保留 PD，把两个云实例放在
**同一台机器（195）**上——这就是"2 边 1 云（机器）+ PD"在代码里唯一可落地的形态。

## 2. 部署拓扑

| 角色 | 机器 | NPU | 入口端口 | master | 模型路径 | libucp 目录 |
| --- | --- | --- | --- | --- | --- | --- |
| edge 0（instance 0） | `76.76.26.194` | `4` | `8510` | `29527` | `/weight/Qwen3.6-27B/` | `/vllm-workspace/ucx/lib` |
| edge 1（instance 1） | `76.76.26.17` | `0` | `8510` | `29527` | `/home/weight/Qwen3.6-27B/` | `/home/extra/ucx/lib` |
| cloud 0 / prefill | `76.76.26.195` | `0,1` | `8600` | `29525` | `/home/weight/Qwen3.6-27B/` | `/vllm-workspace/ucx/lib` |
| cloud 1 / decode | `76.76.26.195` | `2,3` | `8601` | `29526` | `/home/weight/Qwen3.6-27B/` | `/vllm-workspace/ucx/lib` |
| PD proxy | `76.76.26.195` | — | `8102` | — | — | — |

- **两条边的入口端口与 master 端口相同**（`8510` / `29527`）：它们在**不同主机**上，端口命名空间
  独立，不会冲突。两条边放同一台机器时必须错开，见 [../2e_dp1_tp2_194_194_195](../2e_dp1_tp2_194_194_195/README.md)。
- **模型路径逐机不同**是沿用 `v30_rc` / `../lwd_dp2_tp4_17_231` 的原始布局（194 用 `/weight/...`，
  195 与 17 用 `/home/weight/...`），不是笔误，脚本里按字面写死。
- 拓扑内端口（与 `../sidecar` 相同）：P `ctrl_port 6100` / `data_port 7200` / `coord_port 8100`；
  D `ctrl_port 6101` / `data_port 7201` / `coord_port 8101`；Mooncake `kv_port 14579 / 14580`。
- 连接数：PD 下边只有 native DP=1，每条边连每个云 DP 一条连接 → **2 边 × 2 云 DP = 4 条连接**，
  每条连接 UP/DOWN 两条 UHC1 link。所以**每个云 DP 的 listener / 控制面 / early-recv 要服务两条边**，
  每条边启动时要等 4 条 IO。
- host 内存估算（`vllm_ascend/.../host/lwd_host_channels.py:201-216`）：
  `links = 2 × 端点连接数`，`need = (links/2) × 4 × (up + down)`。边（2 个云 DP）与云 DP（2 条边）
  都是 `2 × 4 × (256 + 32) = 2304 MiB`，远低于固定预算 12 GiB。
- 两条边用**同一个租户密钥**（`/vllm-workspace/lwd_tenant.key`）：云侧 KV 池不按边分区，
  两把 key 内容相同 → 两条边的块哈希链相同 → 可互相命中对方缓存的前缀；内容不同 → 密码学隔离。
  `consumer_id` 分别为 `edge-0` / `edge-1`。

## 3. 与 `../sidecar` 的差异（只有边侧）

| 位置 | `../sidecar` | 本目录 |
| --- | --- | --- |
| `deployment.edges_num` | `1` | `2` |
| `edges` | 只有 194 | 194（id 0）+ 17（id 1），各自 `consumer_id` |
| `instance_links` | 2 对 | 4 对（全互联） |
| 边启动器 | `edge.sh` | `edge.sh`（194）+ `edge1.sh`（17） |
| 17 的 libucp | — | `edge1.sh` 在 source `env.sh` **之前** `export LWD_UCX_LIB_DIR=/home/extra/ucx/lib` |
| 云侧 4 个脚本参数 | — | 逐字不变（`cloud_p.sh` / `cloud_d.sh` / `start_proxy.sh` / `pd_proxy.json`） |
| `env.sh` | — | 只改注释；运行时变量、UCX 调优、预检逻辑逐字不变 |

17 是 a2 机型，RoCE 设备名与 194/195 相同（`rocep67s0f0:1,enp67s0f0np0`，见
[../lwd_dp2_tp4_17_231/README.md](../lwd_dp2_tp4_17_231/README.md)），所以 `env.sh` 里那一份
`UCX_NET_DEVICES` 默认值对三台机器都成立。

## 4. 文件

| 文件 | 作用 |
| --- | --- |
| `pd_host_topology.yaml` | LWD 拓扑（2 边 + 2 云实例）；**三台机器必须用同一份** |
| `env.sh` | 公共环境：v30_rc 的运行时变量（HCCL/UCX/日志/libucp 路径）、`--dry-run`、libucp 预检 |
| `edge.sh` | 边 0（194，NPU 4，API 8510，instance 0） |
| `edge1.sh` | 边 1（17，NPU 0，API 8510，instance 1） |
| `cloud_p.sh` | 云 P（195，NPU 0,1），Mooncake producer |
| `cloud_d.sh` | 云 D（195，NPU 2,3），Mooncake consumer + `FULL_DECODE_ONLY` + 显式 capture sizes |
| `start_proxy.sh` | LWD PD proxy（`python3 -m vllm.v1.lwd_control.pd.proxy`，**不是**集中式那个 LB proxy） |
| `pd_proxy.json` | proxy 目标表：prefill → `8100`、decode → `8101`（与拓扑 `coord_port` 一一对应） |
| `check_configs.py` | 拓扑/proxy 自检；**与 `../sidecar/check_configs.py` 逐字节相同**（未改动） |

## 5. 启动

把整个目录拷到三台机器的同一路径，**三台必须用同一份 `pd_host_topology.yaml`**。

```bash
python3 check_configs.py        # 改过地址/端口后先自检（纯标准库）

# 云端 195：按顺序，各占一个终端
bash cloud_p.sh
bash cloud_d.sh
bash start_proxy.sh

# 边端：最后启动（只有边端会阻塞等链路，605s/条 IO × 4 条）
#   194
bash edge.sh
#   17
bash edge1.sh
```

curl 自测（两条边各打一次）：

```bash
curl -s http://76.76.26.194:8510/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"你好"}],"max_tokens":32}'

curl -s http://76.76.26.17:8510/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

首轮拉起建议开日志：`VLLM_LOGGING_LEVEL=INFO VLLM_LWD_LOG_LEVEL=INFO bash edge1.sh`
（默认 ERROR，链路/握手进展是 WARNING 级，ERROR 下启动卡住会表现为"静默无输出"）。

## 6. 本目录做过的校验（可复现）

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| 配置合法 | `python3 check_configs.py` | **PASS**（topology / proxy / launch parity）；host 内存估算 2304 MiB/rank（预算 12288） |
| 脚本语法 | `bash -n` × 6（Git Bash） | 全通过 |
| 入口可用 | 5 个入口 `--dry-run` | 全通过；解析出的 argv 与 `../sidecar` 同构，仅边 1 的主机 / instance_id / 模型路径 / UCX 目录不同（端口与边 0 相同） |
| 四启动器 knob 一致 | 从 `--dry-run` 的 JSON 逐项比对 | `--max-model-len 65536` / `--max-num-seqs 128` / `--max-num-batched-tokens 8192` / `--gpu-memory-utilization 0.95` 四者全等；边 TP=1、云 TP=2；MTP 只在云侧 |
| 边 1 的 UCX 目录生效 | `--dry-run` 环境快照 | `LWD_UCX_LIB_DIR=/home/extra/ucx/lib`（覆盖了 `env.sh` 的 `/vllm-workspace/ucx/lib`） |
| 行尾 | 读文件统计 CR | `.sh` / `.yaml` / `.json` / `.gitattributes` 均为 LF；`check_configs.py` 与 `../sidecar` 逐字节相同 |
| **未做** | 真机拉起 | 需要 NPU / UCX / Mooncake；权威校验是四个进程启动时打印的 `[LWD][config] ... digest=<16 hex>` 四者相同 |

> `check_configs.py` 的 launch parity 只覆盖 `edge.sh` / `cloud_p.sh` / `cloud_d.sh`（它的
> `LAUNCHERS` 常量是 `../sidecar` 的原样）。**`edge1.sh` 的一致性由 `--dry-run` 比对保证**，
> 改任一启动器的 knob 后请重新比对四个脚本。

## 7. 排障要点

1. **两条边各自静默等链路**：单条 `wait_ready` 超时 605 s，4 条 IO 逐条串行，最坏约 40 分钟。
   云侧不会等边：先起云，再起边。
2. **缺 libucp 会伪装成网络问题**：最后只报 `[LWD][handshake] host link not ready`。脚本启动前会预检，
   缺库直接 `exit 3`。194/195 在 `/vllm-workspace/ucx/lib`，**17 在 `/home/extra/ucx/lib`**（`edge1.sh` 已写死）；
   换路径：`LWD_UCX_LIB_DIR=<dir> bash edge1.sh`。
3. **三份拓扑必须一致**：四个进程日志里的 `[LWD][config] ... digest=<16 hex>` 要相同，不一致就是文件没同步。
4. **租户密钥是边侧懒加载的**：`tenant_key_file` 在边侧第一次 probe 时才读（`lwd_edge_probe.py:128-136`），
   文件不存在不会导致启动失败，而是**每个请求在 probe 时报错**。两台边机都要有
   `/vllm-workspace/lwd_tenant.key`。
5. **云侧应只有一个 listener / DP**：`[LWD] host listener bound for cloud=0 dp_idx=0 on 76.76.26.195:7200`
   每个 DP 只出现一次（sidecar 模式下这行换成 "listeners owned by the transport daemon"）；
   `host memory plan links=4 ... need=2304MiB`；`ios=` 应同时包含 `e0c0/0` 与 `e1c0/0` 的 UP/DOWN。
6. **一条边挂了不影响另一条**：云侧只中止路由到该连接的请求（`lwd_cloud_engine.py:1033-1055`），
   数据面 `abort_connection` 只废该连接。**但边重启需要连云一起重启**（新 session 会被拒，无重连/自愈）。
7. **云侧没有 per-edge 配额**：prefill 窗口按 edge 分组轮转（`lwd_cloud_scheduler.py:262-280`），
   decode 行按原生队列顺序；边侧按连接做 pending-chunk 闸门（默认 10）与座位限制。
8. **sidecar 前置条件**：每机一个 transport daemon（由该机首个引擎进程拉起），依赖 `memfd_create`
   与可写 `/tmp`（ctl socket `/tmp/lwd-host-comm-<uid>.sock`）。**17 上同样要满足**；容器若禁 memfd，
   把拓扑里 `deployment: sidecar` 改成 `in_process`（三台同改）。

## 8. 已知限制（多边相关，代码事实）

- `parse_edge_id` 对未包装的请求 ID 兜底成 edge 0（`lwd_comm/lwd_id_adapter.py:15-25`）；
  正常路径由控制面按已认证 peer 包装，不要绕过控制面直接给云侧喂请求。
- 云侧 HTTP 协调不校验 tenant / consumer，`X-Edge-Cloud-Edge-Id` 是客户端声明
  （`lwd_cloud_control.py`）；跨边缓存隔离靠 HMAC 哈希链本身。
- vllm 侧没有"两条边同时打一个云引擎"的直接单测；多连接隔离的实证主要在 vllm-ascend 侧
  （`tests/ut/worker/test_lwd_cloud_early_recv.py`、`tests/ut/distributed/lwd_data_plane/test_lwd_host_channels.py`）。
- 逐层讲解见工作区 `A_Reprots/temp/云侧复用_cloud_share_代码级讲解.md`（§2.1 场景约束、§8 云侧多边、§10 PD）。
