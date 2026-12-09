# dp1_tp2_120_195：边端 120 + 云端 195 的边云 PD 拉起

目录名 = `dp{每云 DP 数}_tp{每副本 TP 数}_{边端主机}_{云主机}`：每个云实例 1 个 DP、每个云副本 TP=2，
边端 `76.76.26.120`（TP=1），云端 `76.76.26.195`。

**2026-12-08 真机端到端验证通过**：edge 8510 → proxy 8102 → 195 P/D，chat completion 返回
Qwen3.6-27B 生成内容（16 prompt + 64 completion tokens）。数据面为**管理网 TCP**，
非 RoCE（120 侧容器内 RoCE 不可用，见 §8）。

## 1. 这是什么

在 [../sidecar](../sidecar/README.md)（194/195 上 curl 验证过的 `v30_rc` 配置）基础上**只换边端主机**：
`76.76.26.194` → `76.76.26.120`。云侧 prefill（云实例 0，NPU `0,1`）与 decode（云实例 1，NPU `2,3`）
不动，各 1 DP × TP=2，传输仍是 `sidecar` daemon。

| 项 | 值 |
| --- | --- |
| 目标代码 | 两仓 `feat/pd-sep-lwd-v0.30.0` |
| 拓扑场景 | `lwd_cluster`（1 边 × 2 云，全互联），`pd.enabled: true` |
| 数据面 | `host`：**UCX over TCP**（120 `enp125s0f1` ↔ 195 `enp189s0f0` 管理网直连），`deployment: sidecar` |
| 缓冲区 | `up_buffer_size: 256` / `down_buffer_size: 32`（PD 要求显式 UP 块） |
| 时钟 | **边云时钟差必须 < 30 s**（PD 信封防重放校验，见 §8.3） |

## 2. 部署拓扑

| 角色 | 机器 | NPU | 入口端口 | master | 模型路径 |
| --- | --- | --- | --- | --- | --- |
| edge（instance 0） | `76.76.26.120` | `4`（=`ASCEND_RT_VISIBLE_DEVICES=3`，见 §8.2） | `8510` | `29527` | `/weight/Qwen3.6-27B/` |
| cloud 0 / prefill | `76.76.26.195` | `0,1` | `8600` | `29525` | `/home/weight/Qwen3.6-27B/` |
| cloud 1 / decode | `76.76.26.195` | `2,3` | `8601` | `29526` | `/home/weight/Qwen3.6-27B/` |
| PD proxy | `76.76.26.195` | — | `8102` | — | — |

- **边端用 NPU 4**（910B4 32GB）：120 宿主机 NPU 编号 1..4，容器可见 `/dev/davinci1..4`，
  `ASCEND_RT_VISIBLE_DEVICES` 用的是**逻辑序号 0..3**（davinci4 → `3`），不是宿主机编号。详见 §8.2。
- **模型路径逐机不同**：120 是 `/weight/Qwen3.6-27B`，195 是 `/home/weight/Qwen3.6-27B/`，
  两台文件系统不共享，脚本里按字面写死。
- 拓扑内端口：P `ctrl_port 6100` / `data_port 7200` / `coord_port 8100`；
  D `ctrl_port 6101` / `data_port 7201` / `coord_port 8101`；Mooncake `kv_port 14579 / 14580`。
- 连接数：边只有原生 DP=1，连每个云 DP 一条 → 2 条连接，每条 UP/DOWN 两条 UHC1 link，
  边端启动时要等 4 条 IO。
- host 内存估算（`vllm_ascend/.../host/lwd_host_channels.py`）：`2 × 4 × (256 + 32) = 2304 MiB/rank`，
  远低于固定预算 12 GiB。

## 3. 与 `../sidecar` 的差异

| 位置 | `../sidecar`（194/195） | 本目录（120/195） | 原因 |
| --- | --- | --- | --- |
| `pd_host_topology.yaml` `edges[0].dp[0].addr` | `76.76.26.194` | `76.76.26.120` | 换边端主机 |
| `edge.sh` 的 `VLLM_HOST_IP` / `MASTER_ADDR` / `--master-addr` | `76.76.26.194` | `76.76.26.120` | 同上 |
| `edge.sh` 的 `UCX_TLS` | （不导出，`env.sh` 默认 `rc,tcp,self`） | `tcp,self` | 120 容器内无 verbs provider，rc 不可用（§8.1） |
| `edge.sh` 的 `UCX_NET_DEVICES` | （不导出，`env.sh` 默认 194 的 RoCE 对） | `enp125s0f1`（管理网） | 同上 |
| `edge.sh` 的 `ASCEND_RT_VISIBLE_DEVICES` | `4` | `3` | 逻辑序号映射（§8.2） |
| `edge.sh` 的 `RANK_TABLE_FILE` | 不涉及 | 显式 `unset`（见 §7） | 120 残留 16-120 那次的旧表 |
| `cloud_p.sh` / `cloud_d.sh` 的 `UCX_NET_DEVICES` | （不导出，`env.sh` 默认） | `rocep67s0f0:1,enp67s0f0np0,enp189s0f0` | 云端要在 RoCE 对之外**同时通告管理网卡**，边端 TCP wire 才能路由过来（§8.1） |
| `env.sh` | — | 只改注释；运行时变量逐字不变 | — |
| `start_proxy.sh` / `pd_proxy.json` / `check_configs.py` | — | 与 `../sidecar` 逐字节相同 | 未改动 |

覆盖写法均为 `${VAR:-...}`，命令行显式传值仍然优先（例：将来 120 上重试 rc_verbs 时
`UCX_TLS=rc_verbs,tcp,self UCX_NET_DEVICES=rocep131s0f0:1,enp131s0f1 UCX_IB_GID_INDEX=3 bash edge.sh`）。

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

## 5. 启动（2026-12-08 按此顺序真机验证通过）

把整个目录拷到两台机器的同一路径，**两台必须用同一份 `pd_host_topology.yaml`**。

```bash
python3 check_configs.py        # 先自检（纯标准库）

# 时钟前置条件：边云时钟差必须 < 30 s（PD 信封防重放，见 §8.3）
#   两台各自 chronyc tracking 的 Reference 都应是 76.76.26.180，System time 偏移 ~0

# 云端 195（容器 xf-prefill-v30r / xf-decode-v30r）：按顺序
bash cloud_p.sh
bash cloud_d.sh
bash start_proxy.sh

# 边端 120（容器 xf-edge-v30r）：最后启动（只有边端会阻塞等链路，605s/条 IO，最坏 4 条）
bash edge.sh
```

后台拉起 + 落日志的写法（验证时用的）：

```bash
docker exec -d xf-prefill-v30r bash -c \
  "cd /workspace/assets/c_home/bash/pds/30rc_1124/dp1_tp2_120_195 && bash cloud_p.sh > /tmp/pds_logs/cloud_p.log 2>&1"
# cloud_d.sh / start_proxy.sh / edge.sh 同理（日志 /tmp/pds_logs/{cloud_d,proxy,edge}.log）
```

首轮拉起建议开日志：`VLLM_LOGGING_LEVEL=INFO VLLM_LWD_LOG_LEVEL=INFO bash edge.sh`
（默认 ERROR；LWD 链路/握手进展是 WARNING 级，ERROR 下启动卡住会表现为"静默无输出"）。

curl 自测（打到边端 8510，端到端）：

```bash
curl -s http://76.76.26.120:8510/v1/models
curl -s http://76.76.26.120:8510/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6","messages":[{"role":"user","content":"你好，请用一句话介绍你自己"}],"max_tokens":64}'
```

**停边端的正确姿势**（`pgrep -f vllm.entrypoints` 会漏杀，见 §9.7）：容器内
`pkill -9 -f 'VLLM::EngineCor[e]'`（EngineCore 被 setproctitle 改名，见 §8.4），
再杀 APIServer（`pgrep -f vllm.entrypoints`）。

## 6. 校验记录

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| 配置合法 | `check_configs.py`（纯标准库） | **PASS**（topology / proxy / launch parity） |
| 脚本语法 | `bash -n` × 5 | 全通过 |
| 入口可用 | 4 个入口 `--dry-run` | 全通过 |
| **真机拉起** | §5 顺序，195 三个进程 + 120 边端 | **4 条 host link 握手 OK（399ms）**，edge 在两朵云注册成功 |
| **端到端** | curl 8510 chat completion | **PASS**：返回 Qwen3.6-27B 生成内容，16 prompt + 64 completion tokens |
| 三个进程配置一致 | 日志 `[LWD][config] ... digest=<16 hex>` | 三者相同 |
| 数据面吞吐 | 管理网 iperf/实测 | ~118 MB/s（1GbE 管理网，TCP） |

## 7. 不需要 rank_table.json

`RANK_TABLE_FILE` 是 CANN-HCCL 的变量：导出后 HCCL 按表建链，而不是按 env 推断。
16-120 那次需要它，是因为边和云在**同一个 HCCL world** 里（`world_size=3`）。

本部署没有跨机 HCCL world，不需要这张表：拓扑是 `data_plane_comm: host` + `pd.enabled: true`，
host 数据面下边云不共享 HCCL world（`vllm/config/lwd/topology.py:434` 规定 PD 分离必须用 host 数据面）。
两仓 `feat/pd-sep-lwd-v0.30.0` 都没有代码读 `RANK_TABLE_FILE`。

因此 `edge.sh` 在 source `env.sh` **之前显式 `unset RANK_TABLE_FILE`**：120 上若残留 16-120 那次
导出的值，HCCL 建组会按旧表走。原先有值时会打印 `[LWD][preflight] note: unsetting RANK_TABLE_FILE=...`。

## 8. 120 侧的验证过的环境事实（2026-12-08 实测）

### 8.1 数据面为什么是管理网 TCP 而不是 RoCE

- 120 的 RoCE NIC 是华为 hisdk3（PCI `19e5:0222`），容器内 rdma-core 没有认它的 verbs
  provider：`ibv_get_device_list()` 返回空 → **容器内 rc_verbs 根本起不来**。
- 120 port-0 的 RoCE fabric（136.120.3.0/24）到 195 不通（195 的 `195.32.1.2` 不可达）；
  port-1 子网（x.32.2.0/24）虽然转发，但和 195 配对需要**两侧宿主机加路由**——超出容器内改动的边界。
- 唯一可用路径是管理网：`enp125s0f1`（120，76.76.26.0/24）↔ `enp189s0f0`（195），L2 直连。
  因此 `edge.sh` 导出 `UCX_TLS=tcp,self` + `UCX_NET_DEVICES=enp125s0f1`；
  `cloud_p.sh` / `cloud_d.sh` 在 RoCE 对之外**同时通告 `enp189s0f0`**，让边端 wire 能路由到云端
  （UCX 双方都要通告对端可达的设备）。实测 ~118 MB/s，瓶颈是 1GbE 管理网，跑通验证够用。
- 将来要提速：需宿主机路由（禁止）或容器内给 `19e5:0222` 装 verbs provider
  （openEuler rdma-core 41 未测试），再按 §3 的覆盖写法重试 rc_verbs。

### 8.2 `ASCEND_RT_VISIBLE_DEVICES` 是逻辑序号，不是宿主机 NPU 编号

120 宿主机 NPU 编号 **1..4**（没有 davinci0；1/2 = 910B4-1 64GB，3/4 = 910B4 32GB），
容器可见 `/dev/davinci1..4` 共 4 张卡。`ASCEND_RT_VISIBLE_DEVICES` 的合法值是这 4 张卡的
**逻辑序号 [0, 4)**，按物理编号升序映射：

| 值 | 实际卡 | 结果 |
| --- | --- | --- |
| `0` | davinci1（910B4-1 64GB） | 落错卡（不是想要的 NPU4） |
| `3` | davinci4（910B4 32GB） | **正确**：本部署目标卡 |
| `4` | 越界 | CANN `EE2002: Expected value: [0, 4)`，EngineCore 起不来 |

这就是初版脚本 `=4` 直接 EE2002 崩、改成 `=0` 又落错卡的根因。边端是 metadata-only
（跳过 `model.layers` 权重加载），32GB 的 NPU4 足够。

### 8.3 边云时钟差必须 < 30 秒（PD 信封防重放）

PD 请求信封带 `issued_at` 时间戳，代理/云端用**各自时钟**校验
（`vllm/v1/lwd_control/pd/envelope.py` `parse_envelope`：`issued > now + 30` 即拒绝）。
120 当初 **chronyd 未启用**（配置指向内网不可达的 `pool.ntp.org`），自由漂移到比 195
（chrony 同步到实验室 NTP `76.76.26.180`）**快约 3 分钟**，导致：

边端 8510 chat → `[LWD] PD request ... failed: 400` → 代理日志 `400 Bad Request`，
复现响应体：`{"detail":"invalid PD envelope: PD envelope expired or issued in the future"}`。

修复（宿主机操作，已获授权执行）：120 的 `/etc/chrony.conf` 把 `pool pool.ntp.org iburst`
改为 `server 76.76.26.180 iburst`（与 195 一致），`systemctl enable --now chronyd`；
原配置备份在 `/etc/chrony.conf.bak-20261208`。修完 120 时钟回拨约 2 分 19 秒对齐实验室时间。

**运维要求**：拉起前确认两台 `chronyc tracking` 都指向 `76.76.26.180` 且 System time 偏移 ~0；
任何一台 NTP 挂了漂过 30 秒，PD 请求就会 400。

### 8.4 EngineCore 进程改名（停服/排障必看）

vLLM 用 setproctitle 把 EngineCore 进程改名为 `VLLM::EngineCore`——`pgrep -f vllm.entrypoints`
**匹配不到它**（大小写也不匹配 `grep vllm`）。只杀 APIServer 会留下孤儿 EngineCore 占着 NPU 显存，
下次拉起报 `Free memory on device (23.3/29.49 GiB) ... less than desired GPU memory utilization`。

正确停法（容器内）：

```bash
pkill -9 -f 'VLLM::EngineCor[e]'   # 方括号防 pkill 自匹配
pkill -9 -f 'vllm.entrypoints'     # APIServer
# 残留显存用宿主机 npu-smi info -t proc-mem -i 4 核对（应回到 ~2.9GB 基线）
```

顺带：sidecar daemon（`[lwd_host_comm]`）在父进程死后变 `<defunct>` 僵尸，无害。

## 9. 排障要点

1. **边端启动会静默等链路**：单条 `wait_ready` 超时 `605s`，逐条串行，最坏约 40 分钟；云侧不会等边。
2. **缺 libucp 会伪装成网络问题**：最后只报 `[LWD][handshake] host link not ready`。
3. **两份拓扑必须一致**：三个进程日志里的 `[LWD][config] ... digest=<16 hex>` 要相同，
   不一致就是文件没同步（`sha256sum` 对一下）。
4. **先看云端的 listener 是否就绪**：
   `[LWD] host listener bound for cloud=0 dp_idx=0 on 76.76.26.195:7200`。
5. **边端启动时先看有没有 `unsetting RANK_TABLE_FILE` 提示**：有说明环境里残留旧值（§7）。
6. **边端 chat 500 / 代理 400 `invalid PD envelope: ... expired or issued in the future`**：
   边云时钟差 > 30 秒（§8.3）。查两台 `chronyc tracking`。
7. **`Free memory on device (...) less than desired GPU memory utilization`**：
   上次的 EngineCore 没杀干净（§8.4）。`npu-smi info -t proc-mem -i 4` 看占用进程。
8. **CANN `EE2002 ... Expected value: [0, 4)`**：`ASCEND_RT_VISIBLE_DEVICES` 越界，合法值是
   逻辑序号 [0, 4)（§8.2），不是宿主机 NPU 编号。
9. **容器内 `ss` 有时看不到 8510 监听**：实测伪象；以宿主机 `curl -s http://76.76.26.120:8510/v1/models`
   为准。
