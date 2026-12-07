# 2e_2p2d_dp1_tp2_194_18_195：2 边（194）+ 2 台云机各含 P/D（18、195）的边云 PD 拉起

目录名 = `{边数}e_{prefill 云数}p{decode 云数}d_dp{每云 DP 数}_tp{每副本 TP 数}_{边主机}_{云主机…}`。

## 1. 这是什么

[../2e_dp1_tp2_194_194_195](../2e_dp1_tp2_194_194_195/README.md)（2 条边在 194 + 195 一台云机含 P/D）
的扩展：**再加一台云机 76.76.26.18，它同样跑一个 prefill 实例和一个 decode 实例**。
于是全拓扑是 2 条边 × 4 个云实例（2 个 prefill + 2 个 decode），`lwd_cluster` 全互联（8 对 `instance_links`）。

| 项 | 值 |
| --- | --- |
| 目标代码 | 两仓 `feat/pd-sep-lwd-v0.30.0` |
| 拓扑场景 | `lwd_cluster`（2 边 × 4 云实例，全互联），`pd.enabled: true` |
| 数据面 | `host`（UCX/UHC1 over RoCE），`deployment: sidecar` |
| 缓冲区 | `up_buffer_size: 256` / `down_buffer_size: 32`（PD 要求显式 UP 块） |

### 为什么是 4 个云实例

PD 要求所有云实例的 `stage_role` 集合**恰好**是 `{prefill, decode}`
（`vllm/config/lwd/topology.py:444-445`），而 `stage_role` 是**实例级**字段（`topology.py:272`）——
一个实例不能既做 P 又做 D。所以"两台云机各含 P 和 D"只能表达成 4 个实例。

## 2. 部署拓扑

| 角色 | 实例 id | 机器 | NPU | API / master | ctrl / data / coord | Mooncake | 脚本 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| edge 0 | 0 | `76.76.26.194` | `5` | `8510` / `29527` | 不监听 | — | `edge.sh` |
| edge 1 | 1 | `76.76.26.194` | `6` | `8511` / `29528` | 不监听 | — | `edge1.sh` |
| cloud 0 / prefill | 0 | `76.76.26.18` | `0,1` | `8600` / `29525` | `6100` / `7200` / `8100` | producer `14579` | `cloud_p.sh` |
| cloud 1 / decode | 1 | `76.76.26.18` | `2,3` | `8601` / `29526` | `6101` / `7201` / `8101` | consumer `14580` | `cloud_d.sh` |
| cloud 2 / prefill | 2 | `76.76.26.195` | `0,1` | `8600` / `29525` | `6100` / `7200` / `8100` | producer `14579` | `cloud2_p.sh` |
| cloud 3 / decode | 3 | `76.76.26.195` | `2,3` | `8601` / `29526` | `6101` / `7201` / `8101` | consumer `14580` | `cloud2_d.sh` |
| PD proxy | — | `76.76.26.195` | — | `8102` | — | — | `start_proxy.sh` |

- **模型路径逐机不同**：194 的两条边 `/weight/Qwen3.6-27B/`；195 `/home/weight/Qwen3.6-27B/`；
  **18 `/home/extra/Qwen3.6-27B/`**（18 的权重在 `/home/extra` 下，不在 `/home/weight`）。
- **两台云机的端口号相同**（P `6100/7200/8100`、D `6101/7201/8101`、API `8600/8601`、master `29525/29526`）：
  端口命名空间按地址独立（`topology.py:581-591`），Proxy 用 `cloud_id` + URL 区分。
  **因此本包与 `../2e_dp1_tp2_194_194_195`、`../sidecar` 等包在 195 上端口完全重叠，不能同时跑。**
- **两条边同机**（194）：入口 `8510` / `8511`、master `29527` / `29528` 必须错开；卡位 edge 0 = NPU `5`、
  edge 1 = NPU `6`（194 上其它包用的是 NPU 4）。
- 连接数：PD 下边只有 native DP=1，每条边连**每个**云 DP 一条连接 → **2 边 × 4 云 DP = 8 条连接**，
  每条 UP/DOWN 两条 UHC1 link。**每条边启动时要等 8 条 IO**（4 个云 DP × UP/DOWN）；
  每个云 DP 的 listener / 控制面 / early-recv 要服务 2 条边。
- host 内存估算（`vllm_ascend/.../host/lwd_host_channels.py:201-216`）：边进程 4 条连接 →
  `4 × 4 × (256 + 32) = 4608 MiB`，云 DP 2 条连接 → `2304 MiB`。**194 上两个边进程合计 9216 MiB**
  （每个进程都在固定预算 12 GiB 之内，但 194 的可用内存要留够）。
- 两条边用**同一个租户密钥**（`/vllm-workspace/lwd_tenant.key`），`consumer_id` 分别为 `edge-0` / `edge-1`。

> ⚠️ **18 这台机器还有两项未确认**（仓里没有它的配置记录），脚本里按 194/195 的取值写死，不对就改：
>
> | 项 | 脚本里的默认值 | 改法 |
> | --- | --- | --- |
> | RoCE 设备名 | `rocep67s0f0:1,enp67s0f0np0`（与 194/195 相同） | `cloud_p.sh` / `cloud_d.sh` 顶部那行 `UCX_NET_DEVICES`，或 `UCX_NET_DEVICES=... bash cloud_p.sh` |
> | libucp 目录 | `/vllm-workspace/ucx/lib`（`env.sh` 默认） | `LWD_UCX_LIB_DIR=<dir> bash cloud_p.sh`（17/231 上是 `/home/extra/ucx/lib`） |
>
> 用 `ls /sys/class/infiniband` 与 `ip -br addr` 核对 18 的 IB 设备 / 数据网卡名。
> 权重路径已按 18 的实际布局写为 `/home/extra/Qwen3.6-27B/`。

## 3. P/D 配对：默认不跨机

`pd_proxy.json` 里 prefill 列表是 `[cloud 0 @18:8100, cloud 2 @195:8100]`，decode 列表是
`[cloud 1 @18:8101, cloud 3 @195:8101]`。Proxy 每个 attempt 各取一个（`proxy.py:159-162`）：

```python
p_target = self.config.prefill[self._next_p % len(self.config.prefill)]
d_target = self.config.decode[self._next_d % len(self.config.decode)]
self._next_p += 1
self._next_d += 1
```

两个游标**同步自增**，所以两个列表等长且按主机同序时，配对恒为 `(cloud 0, cloud 1)`（都在 18）
或 `(cloud 2, cloud 3)`（都在 195）——**P→D 的 Mooncake 握手永远在云机内部**，与已验证的
单机 P/D 形态一致。若把两个列表改成不等长或乱序，就会出现跨机 P→D：连接器会按 P 侧
`get_ip()`（即 `VLLM_HOST_IP`）回连，理论上可达，但**本包未验证跨机 P→D**。

## 4. 与 `../2e_dp1_tp2_194_194_195` 的差异

| 位置 | `../2e_dp1_tp2_194_194_195` | 本目录 |
| --- | --- | --- |
| `clouds_num` | `2` | `4` |
| `clouds` | P(195)、D(195) | P(18)、D(18)、P(195)、D(195) |
| `instance_links` | 4 对 | 8 对（全互联） |
| 每条边的连接 / IO | 2 条连接 / 4 条 IO | 4 条连接 / 8 条 IO |
| 边进程 host 内存 | 2304 MiB × 2 | 4608 MiB × 2 |
| 云启动器 | `cloud_p.sh` / `cloud_d.sh` | 4 个：`cloud_p.sh` / `cloud_d.sh`（18）、`cloud2_p.sh` / `cloud2_d.sh`（195） |
| `pd_proxy.json` | 1 P + 1 D 目标 | 2 P + 2 D 目标 |
| 两条边、缓冲区、sidecar、PD 块 | — | 完全相同 |

## 5. 两条边同机要注意什么

1. **拓扑允许两条边同地址**：host 模式没有 rank（`topology.py:460-480`），边也不持有任何端口
   （`topology.py:481-485`）；实例身份是 `id`，云侧按 `instance_links` 推导 `expected_edge_ids`
   白名单，并把请求 ID 命名空间化成 `e{edge_id}-{req_id}`。
2. **同机必须错开的是启动器层的东西**：入口端口、master 端口、NPU（见 `edge.sh` / `edge1.sh`）。
3. **sidecar daemon 每机一个**：同机第一个引擎进程拉起 `ucx_daemon`（ctl socket
   `/tmp/lwd-host-comm-<uid>.sock`），其余进程 attach；拉起与 attach 之间有 `flock` 串行
   （`ucx_port.py:173-235`），同时起也安全。**三台机器各有一个 daemon**：194 两个边、18 两个云、
   195 两个云。

## 6. 文件

| 文件 | 作用 |
| --- | --- |
| `pd_host_topology.yaml` | LWD 拓扑（2 边 + 4 云实例）；**三台机器必须用同一份** |
| `env.sh` | 公共环境：v30_rc 的运行时变量（HCCL/UCX/日志/libucp 路径）、`--dry-run`、libucp 预检 |
| `edge.sh` | 边 0（194，NPU 5，API 8510，master 29527，instance 0） |
| `edge1.sh` | 边 1（194，NPU 6，API 8511，master 29528，instance 1） |
| `cloud_p.sh` | 云机 18 的 prefill（实例 0，NPU 0,1），Mooncake producer |
| `cloud_d.sh` | 云机 18 的 decode（实例 1，NPU 2,3），Mooncake consumer + `FULL_DECODE_ONLY` |
| `cloud2_p.sh` | 云机 195 的 prefill（实例 2，NPU 0,1），Mooncake producer |
| `cloud2_d.sh` | 云机 195 的 decode（实例 3，NPU 2,3），Mooncake consumer + `FULL_DECODE_ONLY` |
| `start_proxy.sh` | LWD PD proxy（`python3 -m vllm.v1.lwd_control.pd.proxy`，**不是**集中式那个 LB proxy） |
| `pd_proxy.json` | proxy 目标表：2 个 prefill（`8100` @18 / @195）+ 2 个 decode（`8101` @18 / @195） |
| `check_configs.py` | 拓扑/proxy 自检；**与 `../sidecar/check_configs.py` 逐字节相同**（未改动） |

## 7. 启动

把整个目录拷到三台机器的同一路径，**三台必须用同一份 `pd_host_topology.yaml`**。

```bash
python3 check_configs.py        # 改过地址/端口后先自检（纯标准库）

# 云机 18：各占一个终端
bash cloud_p.sh
bash cloud_d.sh

# 云机 195
bash cloud2_p.sh
bash cloud2_d.sh
bash start_proxy.sh

# 边机 194：最后启动，先 edge.sh 再 edge1.sh（各自阻塞等链路，605s/条 IO × 8 条）
bash edge.sh        # 终端 1
bash edge1.sh       # 终端 2
```

curl 自测（同一台机器的两个端口；两个请求会轮流打到 18 与 195 的 P/D 对）：

```bash
curl -s http://76.76.26.194:8510/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"你好"}],"max_tokens":32}'

curl -s http://76.76.26.194:8511/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

首轮拉起建议开日志：`VLLM_LOGGING_LEVEL=INFO VLLM_LWD_LOG_LEVEL=INFO bash cloud_p.sh`
（默认 ERROR，链路/握手进展是 WARNING 级，ERROR 下启动卡住会表现为"静默无输出"）。

## 8. 本目录做过的校验（可复现）

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| 配置合法 | `python3 check_configs.py` | **PASS**（topology / proxy / launch parity）；host 内存估算 4608 MiB/rank on the edge（预算 12288） |
| 脚本语法 | `bash -n` × 8（Git Bash） | 全通过 |
| 入口可用 | 7 个入口 `--dry-run` | 全通过；6 个引擎的 `--max-model-len 65536` / `--max-num-seqs 128` / `--max-num-batched-tokens 8192` / `--gpu-memory-utilization 0.95` 全等；边 TP=1、云 TP=2；MTP 只在云侧 |
| 主机 / 卡 / 端口 | `--dry-run` 环境快照 + argv | 194: NPU `5` / `6`，`8510`/`29527`、`8511`/`29528`；18: `0,1` / `2,3`，`8600`/`29525`、`8601`/`29526`；195 同 18；instance_id `0,1,2,3` |
| 行尾 | 读文件统计 CR | `.sh` / `.yaml` / `.json` / `.gitattributes` 均为 LF；`check_configs.py` 与 `../sidecar` 逐字节相同 |
| **未做** | 真机拉起 | 需要 NPU / UCX / Mooncake；权威校验是 6 个进程启动时打印的 `[LWD][config] ... digest=<16 hex>` 全部相同 |

> `check_configs.py` 的 launch parity 只覆盖 `edge.sh` / `cloud_p.sh` / `cloud_d.sh`（它的
> `LAUNCHERS` 常量是 `../sidecar` 的原样）。**`edge1.sh` / `cloud2_p.sh` / `cloud2_d.sh` 的一致性由
> `--dry-run` 比对保证**，改任一启动器的 knob 后请重新比对全部 6 个引擎脚本。

## 9. 排障要点

1. **两条边各自静默等链路**：单条 `wait_ready` 超时 605 s，**8 条 IO** 逐条串行，最坏约 80 分钟。
   云侧不会等边：先起两台云机，再起边。
2. **同机端口冲突**：`Address already in use` 指向 `8510`/`8511`/`29527`/`29528` 时，说明另一条边
   （或别的部署）还占着。195 上本包与 `../2e_dp1_tp2_194_194_195` / `../sidecar` 端口完全重叠，
   **不能同时跑**。
3. **NPU 被占**：edge 0 用 NPU `5`、edge 1 用 NPU `6`；云机 18 / 195 的 P 用 `0,1`、D 用 `2,3`。
   `npu-smi info` 确认空闲后再起，被占时改对应脚本的 `ASCEND_RT_VISIBLE_DEVICES`。
4. **18 的 RoCE / libucp**：见 §2 末尾的表；权重路径已按 `/home/extra/Qwen3.6-27B/` 写入。
5. **缺 libucp 会伪装成网络问题**：最后只报 `[LWD][handshake] host link not ready`；脚本启动前预检，
   缺库直接 `exit 3`。
6. **三份拓扑必须一致**：6 个进程日志里的 `[LWD][config] ... digest=<16 hex>` 要相同。
7. **租户密钥是边侧懒加载的**：`tenant_key_file` 在边侧第一次 probe 时才读（`lwd_edge_probe.py:128-136`），
   文件不存在不会导致启动失败，而是**每个请求在 probe 时报错**。194 上要有 `/vllm-workspace/lwd_tenant.key`。
8. **云侧应只有一个 listener / DP**：`[LWD] host listener bound for cloud=N dp_idx=0 on <host>:7200`
   每个 DP 只出现一次（sidecar 模式下这行换成 "listeners owned by the transport daemon"）；
   `host memory plan links=4 ... need=2304MiB`（云侧）；`ios=` 应同时包含 `e0cN/0` 与 `e1cN/0` 的 UP/DOWN。
9. **sidecar daemon**：`ps -ef | grep ucx_daemon` 在 194 / 18 / 195 上各应只有一个；daemon 日志在
   `/tmp/lwd-host-comm-<uid>.sock.log`。sidecar 依赖 `memfd_create` 与可写 `/tmp`；容器若禁 memfd，
   把拓扑里 `deployment: sidecar` 改成 `in_process`（三台同改）。
10. **一条边挂了不影响另一条**：云侧只中止路由到该连接的请求（`lwd_cloud_engine.py:1033-1055`）。
    **但边重启需要连云一起重启**（新 session 会被拒，无重连/自愈）。
11. **云侧没有 per-edge 配额**：prefill 窗口按 edge 分组轮转（`lwd_cloud_scheduler.py:262-280`），
    decode 行按原生队列顺序；边侧按连接做 pending-chunk 闸门（默认 10）与座位限制。

## 10. 已知限制（多边相关，代码事实）

- `parse_edge_id` 对未包装的请求 ID 兜底成 edge 0（`lwd_comm/lwd_id_adapter.py:15-25`）；
  正常路径由控制面按已认证 peer 包装，不要绕过控制面直接给云侧喂请求。
- 云侧 HTTP 协调不校验 tenant / consumer，`X-Edge-Cloud-Edge-Id` 是客户端声明
  （`lwd_cloud_control.py`）；跨边缓存隔离靠 HMAC 哈希链本身。
- vllm 侧没有"两条边同时打一个云引擎"的直接单测；多连接隔离的实证主要在 vllm-ascend 侧
  （`tests/ut/worker/test_lwd_cloud_early_recv.py`、`tests/ut/distributed/lwd_data_plane/test_lwd_host_channels.py`）。
- 跨机 P→D 未验证（见 §3）；默认配置不会发生。
- 逐层讲解见工作区 `A_Reprots/temp/云侧复用_cloud_share_代码级讲解.md`（§2.1 场景约束、§8 云侧多边、§10 PD）。
