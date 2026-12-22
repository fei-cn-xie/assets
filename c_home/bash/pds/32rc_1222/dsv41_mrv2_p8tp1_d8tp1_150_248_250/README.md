# dsv41_mrv2_p8tp1_d8tp1_150_248_250：DeepSeek‑V4.1 边云式 PD 分离（边云全 MRV2）

本包对应两个代码仓的 **`feat/lwd-pd-v0.32.0-edgecloud-mrv2`** 分支：边端与云端**都跑
Model Runner V2**，P→D KV 走 **`MooncakeConnectorV2`**。

PD 握手强制边云 `runner_kind` 一致，云端为 V2 时边端不能留在 V1，因此边端也必须是 V2。

## 1. 拓扑

```text
client ──9060──▶ edge (150, NPU 1, V2)
                    └──▶ LWD PD proxy (248:8650, CPU)
                           ├── 248:8460-8467  Prefill DP8/TP1/EP8, KV 28010-28017
                           └── 250:8470-8477  Decode  DP8/TP1/EP8, KV 29010-29017
                    edge ──UCX host data plane──▶ P / D clouds
```

| 角色 | 主机 | 卡与并行 | 端口 |
| --- | --- | --- | --- |
| Edge | `76.76.26.150` | NPU `1`，TP=1 / DP=1，**V2** | 对外 **9060**，master 29527 |
| Prefill | `76.76.26.248` | NPU `0-7`，**8 DP × 1 TP / EP8**，V2 | API 7100-7107（回环）、RPC 12321、ctrl 6260-6267、data 7260-7267、coord 8460-8467、KV 28010-28017 |
| Decode | `76.76.26.250` | NPU `0-7`，**8 DP × 1 TP / EP8**，V2 | API 7100-7107（回环）、RPC 12321、ctrl 6270-6277、data 7270-7277、coord 8470-8477、KV 29010-29017 |
| LWD Proxy | `76.76.26.248` | CPU | **8650** |

- 权重：150 `/home/weight/DeepSeek-V4.1-Flash-1214`；248/250 `/weight/DeepSeek-V4.1-Flash-1214`（MXFP）。
- 量化：三个角色统一 `--quantization deepseek_v4_fp8`。
- 所有角色**不传 speculative config**；Decode 使用 `deployment.pd.decode_tail_token_id=true`。
- 网卡 / UCX：150 `enp125s0f0` + `rocep125s0f0:1,enp125s0f0`（GID 自动）。该机 `76.76.26.150`
  挂在 `enp125s0f0`，且 UCX 只把 `rocep125s0f0` 枚举为 rc_verbs 资源（`rocep131s0f0` 属于
  `135.150.x` 那张卡，没有 rc_verbs 资源）；
  248/250 `enp145s0f0` + `rocep145s0f0:1,enp145s0f0`，**GID 0**。
- 248/250 的 `HCCL_IF_IP` 保持 unset（`enp145s0f0` 实际地址是 `51.x`，不是 `76.x` 服务地址）；
  `HCCL_INTRA_ROCE_ENABLE` 全程 unset，950DT 不支持。
- 通信：三个角色都设 `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`（默认 UB）。

## 2. 关键参数

| 项 | Edge | Prefill | Decode |
| --- | --- | --- | --- |
| Model Runner | V2 | V2 | V2 |
| `max-model-len` | 1048576 | 1048576 | 1048576 |
| `max-num-batched-tokens` | 4096 | 4096 | 1024 |
| `max-num-seqs` | 16 | 16 | 64 |
| `gpu-memory-utilization` | 0.90 | 0.90 | 0.92 |
| prefix caching | 开启 | 开启 | 开启 |
| 图模式 | eager | eager | `FULL_DECODE_ONLY` |
| HCCL | `AIV` | `CCU_SCHED`、buffer 1024 | `CCU_SCHED`、buffer 1600 |
| KV connector | 无 | `MooncakeConnectorV2` producer | `MooncakeConnectorV2` consumer |

## 3. 前置条件

1. 两个代码仓都 checkout 到 `feat/lwd-pd-v0.32.0-edgecloud-mrv2`，放在 `/vllm-workspace/{vllm,vllm-ascend}`。
2. 三台容器 `--net=host --ipc=host`；`/vllm-workspace/ucx/lib` 下有 `libucp.so*`。
3. 150 上创建一次租户密钥：
   ```bash
   (umask 077; head -c 32 /dev/urandom > /vllm-workspace/lwd_tenant.key)
   ```
4. 三个角色的权重目录都有 `config.json`。
5. 248/250 容器内使用本机当前的 `/etc/hccl_rootinfo.json`（陈旧文件会导致 HCCL EID 校验失败）。
6. V2 边端不支持 `additional_config.lwd_edge_embedding_device=cpu`，保持默认。

## 4. 启动

```bash
# 三台机器先做静态检查（不占 NPU）
bash check_topology.sh

# 248：Prefill 云（前台，8 个 rank）
bash cloud_p.sh

# 250：Decode 云（前台，8 个 rank）
bash cloud_d.sh

# 248：两个云都就绪后启动 LWD proxy
bash start_proxy.sh

# 150：最后启动边端（会先等全部云端端口与 proxy）
bash edge.sh
```

任一 rank 非零退出会停止同组其它 rank。日志在 `logs/` 下，首行是实际命令。

## 5. 验证

```bash
bash verify_dp.sh                    # 按本机 IP 自动判角色
bash verify_dp.sh --role prefill     # 8 个 P API + coord
bash verify_dp.sh --role decode      # 8 个 D API + coord
bash verify_dp.sh --role proxy --quick

bash edge.sh --dry-run
bash cloud_p.sh --dry-run
bash cloud_d.sh --dry-run
bash start_proxy.sh --dry-run
```

手工请求（打边端 9060）：

```bash
curl --noproxy '*' -sS http://76.76.26.150:9060/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv41","messages":[{"role":"user","content":"用一句话介绍杭州。"}],"temperature":0,"max_completion_tokens":32}'
```

## 6. 校验记录与边界

| 检查 | 结果 |
| --- | --- |
| `bash -n`（7 个脚本）+ LF 行尾 | PASS |
| 1 edge + 8 Prefill + 8 Decode + 1 Proxy dry-run | PASS（18 条） |
| 三角色 V2、connector V2、tail ID、UB、KV 形状、proxy 目标 | PASS |
| 上游拓扑 schema | PASS，digest `6072e4771d426129` |
| A5 / A2 真机 NPU、graph、端到端请求 | **尚未执行** |

代码侧已完成并验证：vllm 的 PD V2 元数据与 DOWN 身份（13 项新测试）、vllm-ascend 的
V2 Engram tail 注册与边端共享 PD unembed。**真机首跑仍可能暴露未覆盖的路径**，
届时按首个错误日志定位，不要预先放宽校验。
