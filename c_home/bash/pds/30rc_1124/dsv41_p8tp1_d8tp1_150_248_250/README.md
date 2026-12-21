# dsv41_p8tp1_d8tp1_150_248_250：DeepSeek‑V4.1 边云式 PD 分离（A5 验证包）

> **状态：仅用于 150 + 248 + 250 真机验证，不是生产通用配置。**
> 必须使用两个代码仓的 `feat/lwd-cloud-v2` 分支。当前 V2 代码只开放本文列出的受限路径；未通过 A5 真机验证前，不承诺能启动或产生性能数据。

本包用于与集中式包 `../dsv41_p8tp1_d8tp1_248_250` 做 **DSpark-off** 性能对比：

- 边端 `76.76.26.150`：A2 / V1，负责分词、embedding、采样与对外 API **9060**。
- Prefill 云 `76.76.26.248`：950DT / V2，8 个 DP rank、TP=1、EP8，NPU `0-7`。
- Decode 云 `76.76.26.250`：950DT / V2，8 个 DP rank、TP=1、EP8，NPU `0-7`。
- P→D KV：`MooncakeHybridConnector`；边云数据面：host UCX / `in_process`。
- **所有角色关闭 speculation**。Decode 使用 `deployment.pd.decode_tail_token_id=true`，否则 V2 Engram 无法恢复 lookback。

```text
client ──9060──▶ edge (150, NPU 1)
                    └──▶ LWD PD proxy (248:8650, CPU)
                           ├── 248:8460-8467  Prefill DP8/TP1, KV 28010-28017
                           └── 250:8470-8477  Decode  DP8/TP1, KV 29010-29017
                    edge ──UCX host data plane──▶ P / D clouds
```

## 1. 与集中式配置保持一致的云端参数

| 项 | Prefill (248) | Decode (250) |
| --- | --- | --- |
| DP / TP / EP | 8 / 1 / 8 | 8 / 1 / 8 |
| Model Runner | V2 | V2 |
| `max-model-len` | 1048576 | 1048576 |
| `max-num-batched-tokens` | 4096 | 1024 |
| `max-num-seqs` | 16 | 64 |
| `gpu-memory-utilization` | 0.90 | 0.92 |
| 量化 / KV block | `deepseek_v4_fp8` / 128 | 同左 |
| Prefix caching | 开启 | 开启 |
| 图模式 | eager | `FULL_DECODE_ONLY` |
| DSpark / 其它 speculation | **关闭** | **关闭** |
| HCCL | `CCU_SCHED`、buffer 1024 | `CCU_SCHED`、buffer 1600 |
| KV connector | producer 28010-28017 | consumer 29010-29017 |

两侧都保留 Engram `cpu_offload + dp_shared_memory`、`multistream_overlap_shared_expert`、
`multistream_dsv4_dsa_overlap`、三个 `deepseek_v41` parser 和 LWD handoff。
Decode 还保留 `combine_quant_mode:4`、`scheduler_config.recompute_scheduler_enable:true`。
云端 API server 仅绑回环 `127.0.0.1:7100-7107`；客户端只访问边端 9060。

## 2. 首版硬限制

当前 `feat/lwd-cloud-v2` 代码在加载权重前拒绝以下组合：

- 任意 speculative configuration（包括 DSpark、MTP）；
- 实际图片等多模态输入；
- TP / PP / PCP / DCP 任一不是 1；
- Decode 未启用 `decode_tail_token_id`；
- 不匹配的 P/D packed-page KV 几何。

其它限制：

- FULL Engram graph producer 遇到 external UP hashes 会 **fail-fast**；Decode 的 native tail-ID 路径有专门测试，不能把这个限制理解成所有 FULL 模式都被禁止。
- Batch-sharded sampling 未开放；首版按 TP=1 验证。
- 当前只做了 **52 项 CPU/接口测试**，没有完成 A5 真实 graph/NPU 验证。
- V1 LWD 行为保持原样，不能用本包的 V2 配置去启动其它模型。

## 3. 必须满足的主机与容器条件

1. **两个代码仓都为 `feat/lwd-cloud-v2`**，三台机器放在 `/vllm-workspace/{vllm,vllm-ascend}`。
2. 三台容器使用 `--net=host --ipc=host`；Engram CPU offload 需要足够主机内存与共享内存。
3. 248/250 都必须将本机当前 RootInfo 只读挂载到容器：

   ```bash
   -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro
   ```

   **不能把 248 的文件复制到 250，也不能反向复制。** 不要手工把旧 EID 批量替换成新 EID。
   `cloud_p.sh` / `cloud_d.sh` 会用 `hccn_tool -g -dev_info` 全量比对 8 卡 EID；不匹配直接退出。
   这一步专门防止容器内陈旧 RootInfo（例如旧 `df00` 与当前 `df01`）再次触发
   `Config_Error(EI0016): ... for config addr is invalid`。
4. `/vllm-workspace/ucx/lib` 下有 `libucp.so*`。
5. 权重路径：
   - 150：`/home/weight/DeepSeek-V4.1-Flash-1214`；
   - 248/250：`/weight/DeepSeek-V4.1-Flash-1214`。
6. 150 上创建一次租户密钥：

   ```bash
   (umask 077; head -c 32 /dev/urandom > /vllm-workspace/lwd_tenant.key)
   ```

7. 网卡与 UCX 默认值（启动前请用 `ip` / `ibdev` 复核）：

   | 主机 | socket NIC | UCX devices | GID |
   | --- | --- | --- | --- |
   | 150 | `enp131s0f0` | `rocep131s0f0:1,enp131s0f0` | 自动 |
   | 248 / 250 | `enp145s0f0` | `rocep145s0f0:1,enp145s0f0` | 0 |

   248/250 的 `HCCL_IF_IP` 保持 unset，让 `enp145s0f0` 使用实际的 `51.x` 地址；不要强行绑定 `76.x`。
   `HCCL_INTRA_ROCE_ENABLE` 同样保持 unset，950DT 不支持该变量。

## 4. 内存与端口

- UP buffer `192 MiB`，DOWN buffer `32 MiB`；边端 16 条连接约需 **28 GiB** 主机内存。
- 每个云端 rank 一条连接约需 **1792 MiB**。
- 8 卡节点的 KV 基端口避开 AscendDirectTransport 的 `20000-27999` 保留段。

| 角色 | API / RPC | ctrl | data | coord | 其它 |
| --- | --- | --- | --- | --- | --- |
| Prefill 248 | 7100-7107 / 12321 | 6260-6267 | 7260-7267 | 8460-8467 | KV 28010-28017，master 29525 |
| Decode 250 | 7100-7107 / 12321 | 6270-6277 | 7270-7277 | 8470-8477 | KV 29010-29017，master 29526 |
| LWD proxy 248 | — | — | — | 8650 | CPU only |
| Edge 150 | **9060** | 不监听 | 不监听 | 不监听 | master 29527 |

## 5. 启动

把整个目录复制到三台机器的**同一路径**，并确保三份 `pd_host_topology.yaml` 完全一致。

```bash
# 三台机器分别先做静态检查（不占 NPU）
bash check_topology.sh

# 248/250：加载权重前，再分别做真实 RootInfo/EID 检查
bash check_rootinfo.sh

# 248：Prefill 云（一个前台终端，8 个 rank）
bash cloud_p.sh

# 250：Decode 云（一个前台终端，8 个 rank）
bash cloud_d.sh

# 248：等 P/D 引擎就绪后启动 LWD proxy
bash start_proxy.sh

# 150：最后启动边端；脚本会先等所有云端端口与 proxy
bash edge.sh
```

每个 rank 一个 `vllm serve` 进程。日志位于 `logs/prefill-rank0..7.log`、
`logs/decode-rank0..7.log`、`logs/edge.log` 和 `logs/proxy.log`。
任一 rank 非零退出会停止同组其它 rank。

如果暂时不想启动任何引擎，也可以只运行 `bash check_rootinfo.sh`；它只读取
`/etc/hccl_rootinfo.json` 和 `hccn_tool -g -dev_info` 的输出，不加载模型、不占用 NPU 计算资源。

## 6. 验证与性能对比

```bash
# 150：边端、proxy 和一次真实请求
bash verify_dp.sh

# 248：Prefill 的进程数、worker 数、API/coord/KV 端口
bash verify_dp.sh --role prefill

# 250：Decode 的进程数、worker 数、API/coord 端口
bash verify_dp.sh --role decode

# 不占 NPU，只解析最终命令与环境
bash edge.sh --dry-run
bash cloud_p.sh --dry-run
bash cloud_d.sh --dry-run
bash start_proxy.sh --dry-run
```

与集中式包对比时，**两边都关闭 DSpark**，并固定：

- 相同 1214 MXFP 权重、输入/输出长度、并发档位、warmup 和 seed；
- 相同流式设置、日志级别、prefix caching 和调度上限；
- 集中式包使用 `PD_ENABLE_DSPARK=0` 的对比配置；
- 分别报告 Runner、DSpark、host UCX 和 Mooncake 的路径差异，不能把结果简单归因于“边云式一定更快”。

## 7. 本机静态校验记录与真机边界

| 检查 | 结果 |
| --- | --- |
| `bash -n`（env / edge / cloud_p / cloud_d / start_proxy / verify / check_topology / check_rootinfo） | **PASS（7/7）** |
| 1 edge + 8 Prefill + 8 Decode + 1 Proxy dry-run | **PASS（18 条）** |
| 拓扑 schema、tail ID、V2/MXFP、KV、Proxy、LF 行尾 | **PASS；上游 digest `fcaa9767ce33ae3c`** |
| 集中式 `PD_ENABLE_DSPARK=0` 对比模式 | **PASS** |
| A5 真实 NPU / graph / 端到端请求 | **尚未执行** |

真机首跑顺序建议：先过 RootInfo EID 检查，再观察 16 个云端 rank 与 proxy，最后启动 edge。
如果遇到 Host root 建链错误，再单独处理服务 IP 与 socket 网卡，不要修改 UB EID 或删除 RootInfo。
