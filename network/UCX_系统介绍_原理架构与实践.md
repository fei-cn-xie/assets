# UCX 系统介绍：原理、架构与工程实践

> **面向读者**：有 C 语言基础、了解进程 / 线程 / 内存 / 套接字，但对 RDMA、MPI、GPU 通信还不熟悉的初级工程师。  
> **版本基线**：OpenUCX v1.23.0（2026-11-19 发布）。文中的参数默认值与 API 以工作区 `ucx/` 源码树（1.25.0 开发版）核对；不同版本会有差异，实际以本机 `ucx_info -c` 的输出为准。  
> **写作约定**：每个抽象概念后面都紧跟一个「例子」；涉及结构与流程的部分配 mermaid 图。

## 官方资源速览

| 资源 | 地址 | 说明 |
|---|---|---|
| 官网 | https://openucx.org/ | 项目介绍、新闻、历年 SC BoF 幻灯片 |
| 官方文档 | https://openucx.readthedocs.io/en/master/ | 用户文档：FAQ、Running、Features、Glossary |
| API 参考 | https://openucx.github.io/ucx/api/latest/html/ | 函数、结构体、错误码（Doxygen） |
| 项目主页（源码） | https://github.com/openucx/ucx | 源码、Issues、Releases |
| 设计文档与设计思想 | https://github.com/openucx/ucx/wiki/UCT-Design | 以传输层 UCT 为例；同一 Wiki 里还有 High-Level-design、Infrastructure-and-Tools 等 |
| 发布说明 | https://github.com/openucx/ucx/releases | 各版本的变更与已知问题 |
| 示例代码 | https://github.com/openucx/ucx/tree/master/examples | `ucp_hello_world.c`、`ucp_client_server.c`、`uct_hello_world.c` |
| 邮件列表 | https://elist.ornl.gov/mailman/listinfo/ucx-group | 社区问答与开发动态 |
| UCF 联盟 | https://ucfconsortium.org/ | 治理与政策 |
| 演讲 | https://ucfconsortium.org/presentations/ | 联盟成员的演讲幻灯片 |
| 博客 | https://ucfconsortium.org/blogs/ | 联盟博客 |
| SC'19 UCX 演示 | https://www.youtube.com/watch?v=H2d1CkGXJ64 | 了解 UCX 及其最新发展状况 |
| 视频 | https://www.youtube.com/watch?v=Yv9nW0Qyjys&t=2713s | UCX 相关视频 |
| 奠基论文 | https://doi.org/10.1109/HOTI.2015.7312665 | Shamis et al., "UCX: An Open Source Framework for HPC Network APIs and Beyond", HOTI 2015 |

更多论文、教程与搜索关键词见第 11 章。

## 目录

- [1. 定义与边界](#1-定义与边界)
- [2. 历史背景与设计动机](#2-历史背景与设计动机)
- [3. 核心原理（含关键公式 / 伪代码）](#3-核心原理含关键公式--伪代码)
- [4. 系统架构与数据流](#4-系统架构与数据流)
- [5. 关键参数 / 组件](#5-关键参数--组件)
- [6. 完整示例：从输入到输出逐步推演](#6-完整示例从输入到输出逐步推演)
- [7. 性能瓶颈与优化方法](#7-性能瓶颈与优化方法)
- [8. 与相近技术的对比](#8-与相近技术的对比)
- [9. UCX 在 vLLM 与 vllm-ascend 中的应用](#9-ucx-在-vllm-与-vllm-ascend-中的应用)
- [10. 生产环境常见问题](#10-生产环境常见问题)
- [11. 推荐学习资料关键词](#11-推荐学习资料关键词)
- [附录 A. 术语速查](#附录-a-术语速查)

---

## 1. 定义与边界

### 1.1 一句话定义

**UCX（Unified Communication X）** 是一套开源的高性能通信框架：它把底层网络硬件（InfiniBand / RoCE、TCP、共享内存、GPU 互连）的差异隐藏起来，向上提供一套统一的 C 语言 API，使上层程序用**同一份代码**就能在不同硬件上获得接近硬件上限的延迟与带宽。

> **例子**：下面这行调用在四种运行环境里实际走的路径完全不同，但应用代码一字不改。
>
> ```c
> ucp_tag_send_nbx(ep, buf, len, tag, &param);
> ```
>
> | 运行环境 | UCX 实际走的路径 |
> |---|---|
> | 两个进程在同一台机器 | 共享内存（`memcpy`，或 CMA / `process_vm_readv` 直接跨进程读写） |
> | 两台机器都有 InfiniBand / RoCE 网卡 | RDMA（网卡直接读写两端内存，CPU 不参与数据搬运） |
> | 只有以太网 | TCP 套接字 |
> | `buf` 是 `cudaMalloc` 出来的显存 | GPUDirect RDMA、CUDA IPC，或"显存 → 主机内存 → 网卡"的流水线 |

### 1.2 UCX 在软件栈中的位置

UCX 位于"编程模型"和"驱动 / 硬件"之间，是**运行在应用进程内的库**（`libucp.so`、`libuct.so`、`libucs.so`、`libucm.so`），没有守护进程，也不依赖外部运行时环境。

```mermaid
flowchart TB
    subgraph App["应用 / 编程模型"]
        A1["MPI 程序<br/>OpenMPI pml=ucx / MPICH ch4:ucx"]
        A2["OpenSHMEM / PGAS"]
        A3["分布式训练 / 存储 / 任务运行时"]
    end

    subgraph UCX["UCX"]
        UCP["UCP 协议层<br/>tag / stream / RMA / AMO / AM"]
        UCT["UCT 传输层<br/>short / bcopy / zcopy / RMA / 原子操作"]
        UCS["UCS 公共服务<br/>内存池 / 队列 / 配置 / 拓扑 / 日志"]
        UCM["UCM 内存层<br/>malloc / mmap 钩子"]
    end

    subgraph Drv["驱动与硬件"]
        D1["rdma-core (libibverbs)"]
        D2["Linux 内核 (socket / CMA / XPMEM)"]
        D3["CUDA / ROCm"]
        D4["硬件：NIC / GPU / 内存"]
    end

    A1 --> UCP
    A2 --> UCP
    A3 --> UCP
    UCP --> UCT
    UCS -.-> UCP
    UCS -.-> UCT
    UCM -.-> UCP
    UCT --> D1
    UCT --> D2
    UCT --> D3
    D1 --> D4
    D2 --> D4
    D3 --> D4
```

> **例子**：一个 MPI 程序调用 `MPI_Isend()` 后，OpenMPI 的 UCX 插件把它转成 `ucp_tag_send_nbx()`；UCP 根据消息大小和对端位置决定用"立即发送"还是"先握手再搬运"，再交给 UCT 的某个传输（如 `rc_mlx5`）下发到网卡。应用开发者看不到这些细节，但性能由它们决定。

### 1.3 四个缩写：UCP / UCT / UCS / UCM

| 缩写 | 全称 | 角色 | 怎么理解 | 例子 |
|---|---|---|---|---|
| **UCP** | Unified Communication Protocols | 协议层，高层 API | 面向应用和中间件：标签匹配、流、单边访问、原子操作、Active Message | `ucp_tag_send_nbx()`、`ucp_put_nbx()` |
| **UCT** | Unified Communication Transport | 传输层，底层 API | 面向硬件：把每种网卡 / 内存机制封装成统一原语（short / bcopy / zcopy、RMA、原子操作） | `uct_ep_am_bcopy()`、`uct_ep_get_zcopy()` |
| **UCS** | Unified Communication Services | 公共服务 | 通用基础设施：内存池、队列 / 哈希、锁、配置解析、日志、CPU 与 PCIe 拓扑 | `ucs_mpool`、`ucs_config_read()` |
| **UCM** | Unified Communication Memory | 内存层 | 拦截进程的内存分配与释放事件，告诉注册缓存"哪些地址还有效" | 拦截 `munmap()`，让对应的 RDMA 注册失效 |

> **例子**：UCP 像"快递公司的调度系统"（决定走哪条线路、用哪种运法），UCT 像"各种运输工具"（飞机 / 货车 / 管道），UCS 是"通用的纸箱、扫码枪、仓库管理系统"，UCM 是"贴在货物上的 RFID"——货物被搬走时能及时通知仓库。

### 1.4 边界：UCX 负责什么、不负责什么

| UCX 负责 | UCX 不负责 |
|---|---|
| 点对点消息（标签匹配、流）、单边访问（RMA）、远程原子操作、Active Message | 进程启动、rank 分配、作业调度（由 MPI 启动器 / Slurm 负责） |
| 通信域（communicator）管理、集合通信算法 | 通信域（communicator）管理、集合通信算法（由 MPI 层或 UCC 负责；UCP 的公开 API 里**没有**集合通信接口，官方 design 文档里提到的 "Collectives" 类接口截至 v1.23 仍未实现） |
| 内存注册与注册缓存、GPU 内存识别与搬运 | 对象序列化、RPC 语义、检查点等容错机制 |
| 把硬件能力抽象成统一 API | 设备驱动（依赖 rdma-core、CUDA、ROCm 等厂商驱动） |
| 在进程内完成建连之后的通信 | **带外（out-of-band）交换地址**：UCX 不会替你把本端地址发给对端，需要应用自己用 socket / MPI / 文件等方式交换 |

> **例子（不负责驱动）**：UCX 源码里没有网卡驱动，它调用 rdma-core 的 `ibv_reg_mr()` 注册内存、调用 `ibv_post_send()` 下发发送请求。  
> **例子（不负责带外交换）**：第 6 章的示例程序里，两个进程先用普通 TCP 套接字互发"worker 地址"，之后才用 UCX 通信。UCX 只提供 `ucp_worker_get_address()` 把地址序列化出来，怎么传过去是你的事。  
> **例子（不负责集合语义）**：`MPI_Allreduce` 用什么算法（递归倍增、环、Rabenseifner）由 OpenMPI / MPICH 决定；UCX 只管每个点对点消息怎么最快地送达。

### 1.5 六个关键特性

1. **运行时传输选择**：UCX 启动时探测本机可用的传输（`ucx_info -d`），再根据带宽、延迟、NUMA 距离、内存类型为每个对端挑选最优路径。  
   > **例子**：同一台机器上，同机进程走共享内存，跨机进程走 IB；显式限制可用 `UCX_TLS=rc,cuda`（只用 RC 与 CUDA）或 `UCX_TLS=^tcp`（排除 TCP）。
2. **零拷贝**：大消息由网卡（或内核的 CMA）直接写入用户缓冲区，中间没有 `memcpy`。  
   > **例子**：16 MB 的消息走 rendezvous 协议，接收端网卡通过 RDMA READ 把数据直接搬进用户 `malloc` 的缓冲区。
3. **GPU 感知**：传给 UCP 的指针可以是显存，UCX 会识别内存类型并选择 GPUDirect RDMA、CUDA IPC 或主机中转。  
   > **例子**：`ucp_tag_send_nbx(ep, d_buf, 1 << 20, tag, &param)`，其中 `d_buf` 来自 `cudaMalloc`。
4. **非阻塞 + 异步进度**：所有通信接口都是非阻塞的，立即返回；完成事件由 `ucp_worker_progress()` 收割，或由上层库的进度线程推进。  
   > **例子**：发送调用立即返回后，线程继续做矩阵乘法；网卡在后台搬运数据；之后在计算循环里顺手调用一次 `ucp_worker_progress()`，完成回调就在这次调用里被触发。
5. **多轨（multi-rail）**：大消息可以按带宽比例拆分到多块网卡并行传输。  
   > **例子**：两条 100 Gb/s 链路，100 MB 的消息默认被拆成约 50 MB + 50 MB 同时发。
6. **可扩展性**：为上万个进程设计，避免随进程数线性膨胀的数据结构，并提供按需建连的传输。  
   > **例子**：1 万个进程两两通信时，RC（可靠连接）需要 O(N²) 个队列对（QP），而 DC（动态连接）只在真正通信时建连，资源占用接近 O(N)。

### 1.6 什么时候该用 / 不该用 UCX

**适合**：

- 你在写自己的 MPI / OpenSHMEM / PGAS 实现，或自研分布式框架的通信层，需要同时支持 IB / RoCE / TCP / 共享内存 / GPU。
- 需要 RDMA 级别的延迟（微秒级）和带宽（接近线速），并且要传显存。
- 需要点对点语义（tag、流、RMA、原子操作），而不是现成的集合通信。

**不适合**：

- 只需要"能通"的 RPC：gRPC、ZeroMQ、HTTP 更省事，延迟在百微秒到毫秒级。
- 纯 GPU 集合通信（AllReduce 等）：NCCL 更直接（见第 8 章对比）。
- 规模很小、延迟不敏感：直接用 socket 即可。

> **例子**：一个 8 卡单机训练任务，只需要 AllReduce → 用 NCCL；一个跨 1000 节点的 MPI 流体仿真，要同时用到 IB、共享内存和 GPU 缓冲 → 用 MPI（MPI 底下是 UCX）。

## 2. 历史背景与设计动机

### 2.1 之前的世界：N × M 的组合爆炸

UCX 出现之前，通信中间件走两条路线（官方 `docs/doxygen/intro.md` 的总结）：

- **绑定硬件**：Intel PSM、Mellanox MXM、IBM PAMI —— 在自家网络上性能极好，但换一种网络就要重写。
- **绑定编程模型**：VMI、Cactus、ARMCI、GASNet、Open MPI —— 为某类语义（消息传递 / PGAS）而生，但每接入一种新网络都要单独适配、调优一遍。

结果是 N 个编程模型 × M 种网络的组合爆炸：每个组合都要有人写一遍"共享内存 + IB + TCP"的传输层，并各自踩一遍性能坑。

> **例子**：某研究所新上了一套 Cray Aries 互连。于是 Open MPI 要加一个 BTL，MPICH 要加一个 netmod，OpenSHMEM 实现要加一套，Charm++ 也要加一套 —— 四个团队做四遍相似的事，还很难保证都达到硬件上限。

```mermaid
flowchart LR
    subgraph Before["UCX 之前：N 个编程模型 × M 种网络"]
        P1["MPI"] --> N1["IB / RoCE"]
        P1 --> N2["共享内存"]
        P1 --> N3["TCP"]
        P2["OpenSHMEM"] --> N1
        P2 --> N2
        P2 --> N3
        P3["PGAS / 任务运行时"] --> N1
        P3 --> N2
        P3 --> N3
    end
```

```mermaid
flowchart LR
    subgraph After["UCX 之后：N + M"]
        Q1["MPI"] --> UX["UCX"]
        Q2["OpenSHMEM"] --> UX
        Q3["PGAS / 任务运行时"] --> UX
        UX --> M1["IB / RoCE"]
        UX --> M2["共享内存"]
        UX --> M3["TCP"]
        UX --> M4["GPU 互连"]
    end
```

> **例子**：有了 UCX，MPI 实现只需要写一层很薄的适配（Open MPI 的 `pml_ucx`、MPICH 的 `ch4:ucx`），把 `MPI_Isend` 翻译成 `ucp_tag_send_nbx`；新网络的支持由 UCX 的传输层一次性完成，所有上层实现同时受益。

### 2.2 UCX 的诞生

| 时间 | 事件 |
|---|---|
| 2014-11-17 | 在 SC'14（美国新奥尔良）首次公开亮相：ORNL 的 Pavel Shamis 作报告 "UCX: An Open Source Framework for HPC Network APIs and Beyond" |
| 2015-07 | ISC High Performance 2015 上正式发布合作公告：Mellanox、橡树岭国家实验室（ORNL）、IBM、田纳西大学、NVIDIA |
| 2015-07-22 | 发布 v1.0.0（首个版本） |
| 2015-11-16 | SC'15 上宣布成立 UCX 联盟（UCF Consortium），由 ORNL 牵头 |
| 2019 | 获得 R&D 100 奖 |

**三个前身代码库**（UCX 是在这三个项目的代码基础上合并、重新设计出来的）：

| 前身 | 来源 | 原本擅长的领域 |
|---|---|---|
| **MXM** | Mellanox | InfiniBand + 共享内存上的 MPI / PGAS 消息层 |
| **UCCS** | ORNL + 休斯顿大学 + 田纳西大学（基于 Open MPI 的 BTL / OPAL 层） | IB、Cray Gemini / Aries、共享内存上的 OpenSHMEM / PGAS |
| **PAMI** | IBM | BG/Q、PERCS、IB Verbs 上的 MPI、OpenSHMEM、PGAS、Charm++、X10 |

> **例子**：今天 UCX 源码里还能看到这些血统 —— 共享内存传输的目录结构（`uct/sm/mm`、`uct/sm/scopy`）、`uct/ugni`（Cray uGNI）、以及 UCP 层"tag 匹配 + rendezvous"的整体思路，都能在 UCCS / MXM / PAMI 里找到原型。

**治理与许可**：UCX 采用 **BSD-3-Clause** 许可，代码托管在 GitHub（`github.com/openucx/ucx`），由 UCF Consortium 管理；贡献者需签署贡献协议。社区渠道是 ORNL 邮件列表（`ucx-group@elist.ornl.gov`）和 GitHub Issues。

> **例子**：BSD-3 许可意味着你可以把 UCX 静态链接进商业产品而无需公开自己的源码，这也是它被 Intel MPI、NVIDIA HPC-X 等闭源 / 商业软件采用的前提之一。

### 2.3 版本演进

下表日期取自源码树 `NEWS` 文件。"协议 v2"指 1.12 引入、1.16 起默认启用的新一代协议选择框架（见 3.7 节）。

| 版本 | 发布日期 | 里程碑 |
|---|---|---|
| 1.0.0 | 2015-07-22 | 首个版本：IB（verbs / mlx5 加速）、共享内存（mmap / sysv / CMA）、Cray uGNI |
| 1.2.0 | 2017-06-15 | IB DC / UD 传输；MPI 标签匹配（软件 + 硬件卸载）；零拷贝 rendezvous 与注册缓存 |
| 1.3.0 | 2018-02-15 | Stream API；GPU 支持（CUDA + ROCm）；客户端 / 服务器建连 API；TCP 传输 |
| 1.4.0 | 2018-11 | CUDA IPC（同机 GPU 直传）；按位原子操作 |
| 1.5.0 | 2019-02-14 | 单边操作全部非阻塞化（阻塞 API 废弃）；GPU → HCA 亲和性 |
| 1.6.0 | 2019-07-17 | UCT 模块化传输架构；多轨（multi-rail）成为默认行为 |
| 1.7.0 | 2020-01-19 | UCP Active Message API |
| 1.8.0 | 2020-04-03 | 面向 CUDA 缓冲的硬件标签匹配；XPMEM rendezvous |
| 1.9.0 | 2020-09-19 | 引入 `*_nbx` 系列 API（本文示例使用的就是它） |
| 1.10.0 | 2021-03-09 | GPU 的 rendezvous 协议；AM API 加入 rendezvous 语义 |
| 1.12.0 | 2022-01-12 | **协议 v2** 登场（put / get / pipeline rendezvous）；要求 rdma-core ≥ 28.0 或 MLNX_OFED ≥ 5.0 |
| 1.13.0 | 2022-07-07 | AM rendezvous；GPU 两阶段流水线 |
| 1.14.0 | 2023-03-13 | 多轨 RMA；dmabuf 内存注册（内核 ≥ 5.12 + CUDA ≥ 11.7） |
| 1.16.0 | 2024-04-15 | **协议 v2 默认启用** |
| 1.18.0 | 2025-01-17 | 流水线协议默认使用 CUDA staging buffer；单个端点最多 64 条 lane |
| 1.20.0 | 2025-12-02 | GPU 设备 API 与 GDAKI 传输；Direct NIC（DPU）数据路径；ConnectX-9 |
| 1.22.0 | 2026-08-02 | SGL 数据类型（非连续 PUT）；容错恢复基础设施 |
| **1.23.0** | **2026-11-19** | 拓扑感知的 GPU → NIC 分配（`UCX_GPU_NIC_ASSIGNMENT_MODE`）；ConnectX-10；CUDA 13.4 |

```mermaid
flowchart LR
    V0["v1.0.0<br/>2015-07"] --> V1["v1.3.0<br/>2018-02<br/>GPU + TCP + Stream"] --> V2["v1.6.0<br/>2019-07<br/>多轨默认"] --> V3["v1.9.0<br/>2020-09<br/>nbx API"] --> V4["v1.12.0<br/>2022-01<br/>协议 v2"] --> V5["v1.16.0<br/>2024-04<br/>v2 默认"] --> V6["v1.20.0<br/>2025-12<br/>GDAKI / DPU"] --> V7["v1.23.0<br/>2026-11<br/>GPU-NIC 拓扑感知"]
```

> **例子**：如果你维护一个基于 UCX 的通信库，升级时最需要留意的是 1.12（rdma-core 版本下限提高）和 1.16（协议 v2 默认启用，行为与性能特征可能变化）。本文写作时源码树 `master` 为 1.25.0 开发版，而最新发布版是 1.23.0。

### 2.4 设计目标与原则

UCX 的官方设计文档列出了这些原则：

| 原则 | 含义 | 例子 |
|---|---|---|
| **最小内存消耗** | 避免随进程数线性膨胀（O(N)）的数据结构 | 1 万个进程时，不为每个"可能通信的对端"预分配队列；DC 传输按需建连 |
| **低延迟接口** | 至少两套 API：一套为性能、一套为功能 | UCT 的 `uct_ep_am_short()` 是纯内联快路径；UCP 的 `ucp_tag_send_nbx()` 提供完整语义 |
| **高带宽** | 最小化软件开销，支持多设备多轨 | 100 MB 消息按带宽比例拆到两块网卡并行发送 |
| **异步进度** | 非阻塞接口 + 可后台推进，支持通信与计算重叠 | 计算循环里调用 `ucp_worker_progress()`，或由上层库（如 MPI 实现）起一个进度线程 |
| **韧性** | 暴露错误处理钩子，便于上层实现容错 | `ucp_ep_params_t.err_handler` 注册端点错误回调；1.22 起增加 lane 故障恢复 |
| **混合编程模型资源共享** | 同一进程里 MPI 和 OpenSHMEM 可以共享一个 UCX context | 共享内存域与注册缓存只建一份，内存占用更低 |
| **不强迫硬件 / 不强迫语义** | API 灵活，硬件缺失的能力用软件补齐 | 硬件没有原子操作时，UCP 用软件模拟 AMO（性能低但语义正确） |

### 2.5 生态：谁在用 UCX

| 项目 | 使用方式 |
|---|---|
| **Open MPI** | `pml ucx`（点对点）、`osc ucx`（单边）、`scoll ucx`（集合）；在 IB / RoCE 上是默认 PML |
| **MPICH / MVAPICH2** | `ch4:ucx` netmod（`--with-device=ch4:ucx`） |
| **Intel MPI** | 通过 libfabric 的 UCX provider 使用 |
| **NCCL** | NVIDIA HPC-X 提供的 NCCL 插件可把节点间通信换成 UCX（`NCCL_UCX_TLS` 等） |
| **Charm++ / AMPI / Charm4py** | 用 UCX 作为 GPU 感知的通信层 |
| **Dask / RAPIDS** | 通过 UCX-Py（Python 绑定）；RAPIDS 已将 UCX-Py 迁移到 UCXX |
| **Ray** | Ray Direct Transport 使用的 NIXL 默认选择 UCX 后端 |
| **NVSHMEM** | 可选传输（`NVSHMEM_UCX_SUPPORT=1`） |
| **SparkUCX / OSSS-UCX / ADIOS2 SST** | 分别把 UCX 用于 Spark shuffle、OpenSHMEM、并行 I/O |
| **vLLM / vllm-ascend** | LWD 边云数据面直接绑定 libucp；KV 传输经 NIXL 默认用 UCX 后端（详见第 9 章） |

> **例子**：运行 `mpirun -np 2 -mca pml ucx ./app`（Open MPI）或 `mpirun -np 2 ./app`（MPICH `ch4:ucx`）时，你的 MPI 程序底下就是 UCX 在工作；设置 `UCX_LOG_LEVEL=info` 就能看到 UCX 打印的传输选择日志。

## 3. 核心原理（含关键公式 / 伪代码）

### 3.1 五类通信语义

UCP 提供五类点对点语义。选哪一类决定了 UCX 内部能用的优化手段，也决定了你的程序怎么写。

| 语义 | 做什么 | 典型 API | 例子 |
|---|---|---|---|
| **标签匹配**（tag matching） | 发送方给消息打 64 位 tag；接收方按 (tag, tag_mask) 匹配，匹配上才交付 | `ucp_tag_send_nbx()` / `ucp_tag_recv_nbx()` | MPI 的 `MPI_Send` / `MPI_Recv`：tag = (通信域 id << 32) \| 用户 tag |
| **流**（stream） | 字节流，按发送顺序交付，不要求每条 send / recv 长度一一对应 | `ucp_stream_send_nbx()` / `ucp_stream_recv_nbx()` | 把 UCX 当作"更快的 socket"：先发 100 字节、再发 50 字节，接收方一次收 150 字节 |
| **单边访问**（RMA） | 一方直接读写另一方已注册的内存，对端不需要调用任何函数 | `ucp_put_nbx()` / `ucp_get_nbx()` | 分布式哈希表：把一个桶直接 PUT 到对端内存的指定偏移 |
| **远程原子操作**（AMO） | 对远端内存做原子加、交换、比较交换等 | `ucp_atomic_op_nbx()` | 分布式计数器、分布式锁 |
| **Active Message**（AM） | 消息到达时触发接收方注册的回调，由回调决定怎么处理数据 | `ucp_am_send_nbx()` / `ucp_worker_set_am_recv_handler()` | 自定义 RPC：发一个"请帮我计算 X"的小头，对端回调里执行计算并回传结果 |

**tag 的位域约定**：UCP 的公共头文件里**没有**预定义的"发送方 / 接收方掩码"，64 个位怎么分由应用决定。`ucp_init()` 的 `ucp_params_t.tag_sender_mask` 用来声明"哪些位唯一标识发送方（endpoint）"，默认 0 表示不做限制；接收方在 `ucp_tag_recv_nbx()` 里用 `tag_mask` 指定哪些位参与匹配。

> **例子**：MPI 实现通常把高 32 位留给通信域（context id），低 32 位留给用户 tag。`MPI_Recv(..., tag=42, comm=comm_3, ...)` 被翻译成 `ucp_tag_recv_nbx(worker, buf, len, (3 << 32) | 42, UINT64_MAX, &param)`；这样不同通信域里 tag 相同的消息不会互相误匹配。第 6 章的示例为了简单，直接用 `UINT64_MAX` 做掩码。

### 3.2 三种数据搬运方式：short / bcopy / zcopy

这是 UCT 层的概念（官方 `docs/doxygen/design.md`），UCP 的所有协议都建立在它们之上。

| 方式 | 数据放在哪 | 是否需要内存注册 | 典型大小 | 优点 | 代价 |
|---|---|---|---|---|---|
| **short** | 直接嵌在发送描述符里（inline），硬件一次取走 | 否 | 几十字节 ~ 2 KB（取决于硬件 inline 上限） | 最快，一次函数调用就完成 | 长度受硬件 inline 上限限制 |
| **bcopy** | 先拷进 UCT 的"弹跳缓冲区"（bounce buffer），再交给硬件 | 否 | 几百字节 ~ 几 KB | 不需要注册；可自定义打包函数处理非连续数据 | 多一次内存拷贝；消耗内部缓冲 |
| **zcopy** | 硬件直接读用户缓冲区 / 写用户缓冲区 | 是（RDMA 传输） | 几 KB 以上 | 零拷贝，带宽最高 | 需要注册内存（见 3.4）；完成前用户缓冲区不能改 |

> **例子**：官方 FAQ 里 `UCX_PROTO_INFO=y` 的输出展示了这三者的分工：`0..2007 eager short`（2 KB 以内直接 inline）、`2008..8246 eager zero-copy copy-out`（中等消息，发送端零拷贝、接收端从内部缓冲拷出）、`17298..inf rendezvous zero-copy read from remote`（大消息，接收端 RDMA READ 直接写进用户缓冲区）。

### 3.3 Eager 与 Rendezvous：两种协议

**Eager（急切协议）**：发送方不等待接收方就绪，直接把数据连同 tag 头发过去。接收方收到后，如果已有匹配的接收请求就拷入用户缓冲区，否则暂存到 unexpected 队列。适合小消息 —— 不需要握手，一次发送就完成；代价是接收方可能要用内部缓冲区暂存数据。

**Rendezvous（会合协议）**：先握手、再搬运。发送方先发一个很小的控制消息，携带 tag、长度、数据地址和 rkey；数据本身通过 RDMA（或跨进程内存访问）直接搬到接收缓冲区；最后发一个确认消息。适合大消息 —— 零拷贝、不需要大块内部缓冲；代价是至少多一次控制消息往返。

#### 控制消息

| 消息 | 全称 | 方向 | 含义 |
|---|---|---|---|
| **RTS** | Ready To Send | 发送方 → 接收方 | "我要发 `len` 字节的 tag 消息，数据在 `addr`，rkey 是 `rkey`" |
| **RTR** | Ready To Receive | 接收方 → 发送方 | "我的接收缓冲区在 `addr`，rkey 是 `rkey`，你写进来"（put 方案） |
| **ATS** | Ack To Send | 接收方 → 发送方 | "数据我已经读完了"（get 方案），发送方可以复用缓冲区 |
| **ATP** | Ack To Put | 发送方 → 接收方 | "数据我已经写完了"（put 方案），接收方可以使用数据 |

#### 方案（`UCX_RNDV_SCHEME`）

| 方案 | 数据搬运由谁发起 | 怎么搬 | 典型场景 |
|---|---|---|---|
| `get_zcopy` | 接收方 | 接收方对发送方内存做 RDMA READ，完成后发 ATS | IB / RoCE 上的大消息（最常见） |
| `put_zcopy` | 发送方 | 发送方收到 RTR 后对接收方内存做 RDMA WRITE，完成后发 ATP | 某些硬件上 WRITE 比 READ 更快时；同机共享内存 |
| `get_ppln` / `put_ppln` | 双方 | 分段流水：把消息切成片段（主机内存默认 512 KB、显存默认 4 MB，见 `UCX_RNDV_FRAG_SIZE`），各段传输重叠 | GPU 缓冲、需要边传边处理的场景 |
| `rkey_ptr` | 接收方 | 通过 rkey 拿到对端内存的本地可解引用指针，直接 `memcpy` | 同机共享内存（XPMEM / CMA） |
| `am` | 发送方 | 数据切成片段，以 Active Message 发送 | 兜底方案 / 调试 |
| `auto`（默认） | — | 运行时按代价模型自动选择 | — |

#### Eager 的时序

```mermaid
sequenceDiagram
    autonumber
    participant R as 接收端应用
    participant RU as 接收端 UCP
    participant NIC2 as 接收端网卡
    participant NIC1 as 发送端网卡
    participant SU as 发送端 UCP
    participant S as 发送端应用

    R->>RU: ucp_tag_recv_nbx(buf, 64B, tag)
    Note over RU: 接收请求进入 expected 队列
    S->>SU: ucp_tag_send_nbx(ep, buf, 64B, tag)
    Note over SU: 查协议表：eager short / bcopy
    SU->>NIC1: uct_ep_am_short / am_bcopy（tag 头 + 数据）
    NIC1->>NIC2: 报文
    NIC2->>RU: 完成事件
    Note over RU: 下一次 ucp_worker_progress() 中：<br/>处理 AM 头 → 匹配 tag → 拷入 buf
    RU->>R: 接收回调触发
```

#### Rendezvous（get_zcopy）的时序

```mermaid
sequenceDiagram
    autonumber
    participant R as 接收端应用
    participant RU as 接收端 UCP
    participant NIC2 as 接收端网卡
    participant NIC1 as 发送端网卡
    participant SU as 发送端 UCP
    participant S as 发送端应用

    S->>SU: ucp_tag_send_nbx(ep, buf, 16MB, tag)
    Note over SU: 查协议表：rendezvous<br/>从注册缓存取 rkey
    SU->>NIC2: RTS（tag、长度、数据地址、rkey）
    NIC2->>RU: 完成事件
    Note over RU: RTS 暂存 unexpected 队列
    R->>RU: ucp_tag_recv_nbx(buf, 16MB, tag)
    Note over RU: 匹配成功，发起 RDMA READ
    RU->>NIC2: uct_ep_get_zcopy
    NIC2->>NIC1: RDMA READ 请求
    NIC1->>NIC2: 数据直接写入接收端 buf
    NIC2->>RU: 完成事件
    RU->>NIC1: ATS（Active Message）
    NIC1->>SU: 完成事件
    SU->>S: 发送回调触发
```

#### Rendezvous（put_zcopy）的时序

```mermaid
sequenceDiagram
    autonumber
    participant S as 发送端 UCP
    participant R as 接收端 UCP

    S->>R: RTS（tag、长度）
    R->>S: RTR（接收缓冲区地址、rkey）
    S->>R: RDMA WRITE（数据直接写入接收缓冲区）
    S->>R: ATP（写完了）
    Note over S: 发送请求完成
    Note over R: 收到 ATP 后接收请求完成
```

> **例子**：同一条 16 MB 的 tag 消息，在 IB 上通常走 `get_zcopy`（接收端 RDMA READ）；同机两个进程之间可能走 `put_zcopy`（经 CMA / KNEM 写入对端内存）；显存消息可能走 `get_ppln`（分段流水）。应用代码完全相同。

#### 何时切换：代价模型与阈值

把两种协议的时间写成 Hockney 模型：

$$T_{\text{eager}}(n) = \alpha_e + \beta_e \cdot n, \qquad T_{\text{rndv}}(n) = \alpha_r + \beta_r \cdot n$$

- $\alpha_e < \alpha_r$：eager 没有握手开销；rendezvous 要多发 RTS、ATS 并等一次往返。
- $\beta_e > \beta_r$：eager 要拷贝（或用内部缓冲），rendezvous 是零拷贝，大消息每字节更便宜。

两者相等的临界长度：

$$n^* = \frac{\alpha_r - \alpha_e}{\beta_e - \beta_r}$$

> **例子**：$\alpha_e = 1.5\ \mu s$，$\beta_e = 1/3\ \text{GB/s} = 0.333\ \text{ns/B}$；$\alpha_r = 3.0\ \mu s$，$\beta_r = 1/12\ \text{GB/s} = 0.083\ \text{ns/B}$。代入得 $n^* = 1500 / 0.25 = 6000$ 字节 ≈ 6 KB。也就是约 6 KB 以内 eager 更快，以上 rendezvous 更快；到 16 MB 时，rendezvous 约 1.40 ms，eager 约 5.59 ms，快 4 倍。

UCX 的协议 v2 不写死阈值，而是给每个候选协议一条分段线性的代价曲线，在每个长度区间里取最便宜的协议（见 3.7 节）。`UCX_RNDV_THRESH` 默认为 `auto`（可分别设置 `intra` / `inter`），设为具体数值则强制指定切换长度。

作为对照，协议 v1 里"自动算阈值"的真实公式如下（`ucp_ep.c` 的 `ucp_ep_config_calc_rndv_thresh`）—— 它正是把 3.8 节的 $\alpha$、$\beta$ 换成传输的延迟、软件开销、带宽和内存注册代价：

```text
diff        = 1 - UCX_RNDV_PERF_DIFF / 100
numerator   = diff * (rndv.reg_overhead * (1 + recv_reg_cost) + 2 * rts_latency + 2 * rndv.latency
                      + 2 * eager_zcopy.overhead + rndv.overhead)
              - eager_zcopy.reg_overhead - eager_zcopy.overhead
denominator = eager_zcopy.reg_growth + 1 / min(eager_zcopy.bw, bcopy_bw)
              - diff * (rndv.reg_growth * (1 + recv_reg_cost) + 1 / rndv.bw)
thresh      = max(numerator / denominator, am.max_bcopy)
```

> **例子**：分子里 `2 * rts_latency` 这一项就是"多一次控制消息往返"的代价；分母里 `1 / min(eager_zcopy.bw, bcopy_bw) - 1 / rndv.bw` 是"eager 每字节比 rendezvous 贵多少"。所以阈值会随硬件自动变化：RDMA 越快、注册越便宜，阈值越低。

发送侧的逻辑可以概括为：

```text
function ucp_tag_send_nbx(ep, buf, len, tag, param):
    key   = (op = TAG_SEND, memtype = detect(buf), datatype = CONTIG)
    proto = ep.proto_select[key]              # 首次使用时由协议选择框架算好并缓存

    if proto is eager_short or eager_bcopy:
        uct_ep_am_short / uct_ep_am_bcopy(ep.lane[proto.lane], pack_tag_hdr, {buf, len, tag})
        return NULL                           # 立即完成：数据已拷入弹跳缓冲
    elif proto is eager_zcopy:
        req = request_alloc()
        uct_ep_am_zcopy(ep.lane[proto.lane], hdr, {buf, len}, completion = req)
        return req                            # 网卡读完用户缓冲后完成
    else:                                     # rendezvous
        req = request_alloc()
        rkey = rcache_get(buf, len)           # 注册或命中缓存
        send_rts(ep.lane[AM], tag, len, addr(buf), rkey)
        return req                            # 等待对端的 ATS（get 方案）或数据写完（put 方案）
```

> **例子**：`ucp_tag_send_nbx()` 返回 `NULL` 表示"已完成，可以立刻改写发送缓冲区"；返回指针表示"还在进行中，缓冲区不能动"。64 字节的 eager 消息通常返回 `NULL`；16 MB 的 rendezvous 消息会返回请求指针 —— get 方案下要等对端的 ATS 到达，put 方案下要等自己的 RDMA WRITE 完成并发出 ATP。

### 3.4 零拷贝的前提：内存注册与注册缓存

**为什么需要注册**：RDMA 网卡做 DMA 时必须知道虚拟地址对应的物理页，而且这些页在传输期间不能被换出或移动。所以发送 / 接收前要调用驱动的 `ibv_reg_mr()`，把一段虚拟地址"钉住"（pin）并换取密钥（lkey / rkey）。注册是**毫秒级**的慢操作（要建立页表映射），而一条 16 MB 消息在 100 Gb/s 链路上传输只要约 1.3 ms —— 每条消息都注册是不可接受的。

**注册缓存（registration cache，rcache）**：UCX 以"虚拟地址区间"为键缓存已注册的内存区域。同一缓冲区第二次使用时直接命中缓存拿到 rkey，开销降到微秒级。

**UCM 的角色**：缓存最大的风险是"命中一块已经被释放 / 重新映射的内存"，那样网卡会 DMA 到错误的物理页，造成数据损坏。UCM 通过拦截 `mmap` / `munmap` / `madvise` / `brk` 等系统调用（以及用二进制打补丁 Bistro 拦截 `malloc` / `free`），在内存被解除映射时通知 rcache 注销对应的注册。

> **例子**：第一次发送 16 MB 缓冲区时 rcache 未命中，`ibv_reg_mr()` 耗时约 1 ms，比传输本身还慢；之后每次发送同一缓冲区都命中缓存。反过来，如果程序 `munmap` 了这块内存却没有通知 UCX，rcache 仍会返回旧的 rkey —— 所以 UCM 的钩子是**正确性**问题，而不是可选的优化。

**rkey（remote key）**：对端要 RDMA 访问你的内存，需要两样东西：远端地址 + rkey。UCP 中用 `ucp_mem_map()` 显式注册一块内存，用 `ucp_memh_pack()` 把它打包成字节串，通过带外通道发给对端；对端用 `ucp_ep_rkey_unpack()` 还原成 `ucp_rkey_h`，之后就能 `ucp_put_nbx()` / `ucp_get_nbx()`。

> **例子**：RMA 版"hello world"：进程 A 用 `ucp_mem_map()` 注册 4 KB 缓冲区 → `ucp_memh_pack()` 得到几十字节的 rkey blob → 通过 TCP 发给进程 B → B 用 `ucp_ep_rkey_unpack()` 还原 → B 调用 `ucp_put_nbx(ep, "hello", 5, remote_addr, rkey, &param)`。A 不需要调用任何函数，数据就出现在 A 的缓冲区里。

注册缓存的逻辑可以概括为：

```text
function rcache_get(buf, len, md):
    region = find_overlapping(buf, len)            # 按地址区间查找（区间树）
    if region 存在且覆盖 [buf, buf+len):
        region.refcount++                          # 命中：直接复用
        return region.rkey
    else:
        mr = ibv_reg_mr(md.pd, buf, len, access)   # 未命中：慢路径，毫秒级
        insert({start: buf, end: buf + len, mr})
        return mr.rkey

# UCM 钩子触发（应用调用 munmap / free 时）
on UCM event munmap(addr, len):
    for region in overlapping(addr, len):
        ibv_dereg_mr(region.mr)                    # 必须同步注销，防止 DMA 到已释放内存
        remove(region)
```

### 3.5 标签匹配是怎么做的

每个 worker 里有一个标签匹配上下文 `ucp_tag_match_t`（`src/ucp/tag/tag_match.h`），核心是两条队列：

| 队列 | 放什么 | 数据结构 |
|---|---|---|
| **expected**（预期队列） | 应用已经 post、还没收到消息的接收请求 | 通配请求放链表；精确 tag 放哈希表 |
| **unexpected**（意外队列） | 已经到达、但还没有接收请求能匹配的消息 | 全部消息的链表 + 按 tag 的哈希表 |
| `frag_hash` | 同一条消息的多个分片（按全局唯一的消息 id 聚合） | 哈希表 |

消息到达和接收请求 post 的先后顺序不定，所以两条路径都要处理：

```text
# 接收方 progress 中：收到一条带 tag 的 Active Message
function on_am_received(hdr, data):
    req = expected.find(tag 与 req.tag 满足 (tag & req.mask) == (req.tag & req.mask))
    if req != NULL:                       # 情况 A：接收请求先到
        copy(data, req.buffer)            #   直接拷入用户缓冲区
        complete(req)                     #   触发用户回调
    else:                                 # 情况 B：消息先到
        unexpected.insert(tag, data)      #   暂存（eager 存数据，rendezvous 只存 RTS 头）

# 接收方 post 接收请求时
function tag_recv(buf, len, tag, mask):
    desc = unexpected.find((desc.tag & mask) == (tag & mask))
    if desc != NULL:                      # 情况 B 的"兑现"
        copy(desc.data, buf); complete()
    else:                                 # 情况 A 的准备
        expected.insert({buf, len, tag, mask})
```

> **例子**：MPI 程序里 `MPI_Recv` 阻塞时，MPI 会在循环里调用 progress。此时对端消息到达 → 进 unexpected 队列 → 等下一次 `MPI_Recv` post 时立刻匹配成功。这解释了为什么"先发后收"和"先收后发"性能不同：后者多了一次"暂存再兑现"。

**硬件卸载**：部分网卡 / 智能网卡支持把 tag 匹配卸载到硬件（代码在 `src/ucp/tag/offload/`，端点上对应 `UCP_LANE_TYPE_TAG` 类型的 lane），接收请求直接下发给网卡，由硬件完成匹配。是否启用取决于硬件能力和配置；软件匹配在多数场景下已经足够快。

### 3.6 进度模型：没有人推，通信就不会动

UCX 的核心假设是：**必须有人调用 `ucp_worker_progress()`，通信才会前进**。一次 progress 调用会轮询 worker 上所有传输接口的完成队列、处理收到的 Active Message、推进协议状态机，并在这次调用里执行用户的完成回调。

三种驱动方式：

| 方式 | 做法 | 优点 | 缺点 |
|---|---|---|---|
| **轮询** | 在计算循环里不断调用 `ucp_worker_progress()` | 延迟最低 | 占满一个 CPU 核 |
| **阻塞等待** | `ucp_worker_arm()` → 等 `ucp_worker_get_efd()` 返回的 fd 可读 → `ucp_worker_wait()` → progress（需要 `UCP_FEATURE_WAKEUP`） | 省 CPU | 唤醒延迟高（几十微秒） |
| **上层进度线程** | 应用或上层库（如 MPI 实现）自己起一个线程，循环调用 `ucp_worker_progress()`；worker 要声明 `UCS_THREAD_MODE_MULTI`（或 `SERIALIZED`），必要时 `UCX_USE_MT_MUTEX=y` | 主线程无感知 | 有锁开销和线程调度抖动 |

> **例子**：部分旧版本 UCX 曾提供 `UCX_ASYNC_MODE` 环境变量让 UCX 自带后台进度线程；当前源码树（1.23 之后）里已经没有这个变量，后台进度要由上层库自己起线程来做。

> **例子**：MPI 的 `MPI_Wait()` 内部就是"循环 progress 直到请求完成"。如果应用进入一段长达数秒的纯计算且不调用任何 MPI / UCX 函数，rendezvous 的握手就没人处理，对端会一直等 —— 现象是"程序卡死"。解决办法：在计算循环里定期调用 progress。

```text
# 典型的等待循环
while request 未完成:
    ucp_worker_progress(worker)     # 用户回调会在这次调用里被执行
```

**注意**：用户回调是在 progress 的上下文中被调用的，回调里不要再调用 `ucp_worker_progress()`（会递归），也不要做阻塞操作。

### 3.7 传输选择、lane 与多轨

#### 第一步：过滤

候选集合 = 本端可用的传输接口 × 对端可用的传输接口，再经过三层过滤：

1. `UCX_TLS`（允许哪些传输）与 `UCX_NET_DEVICES` / `UCX_SHM_DEVICES` / `UCX_ACC_DEVICES`（允许哪些设备）；
2. 可达性：本端接口能否到达对端设备（`uct_iface_is_reachable()`）；
3. 能力：角色要求的原语该传输是否支持（例如 RMA lane 要求传输支持 PUT / GET zcopy）。

> **例子**：`UCX_TLS=rc,cuda` 会排除 TCP 和共享内存传输；`UCX_TLS=^tcp` 排除 TCP。注意 FAQ 的提醒：限制传输可能带来意外 —— 用 `rc` 时仍需要 `ud` 做建连引导；用 GPU 内存时必须带上 `cuda` / `rocm`，否则显存不会被识别。

#### 第二步：打分

每个角色（lane type）的候选按"传一条典型消息要多久"打分，分数越高越好。源码 `src/ucp/wireup/select.c` 里的两个核心公式：

```text
# 高带宽 lane（RMA_BW / rendezvous zcopy）：以 256 KB 为测试长度
score = 1 / ( 256KB / BW + latency + overhead + reg_cost(256KB) )

# 高带宽 AM lane：以"一个 MTU 大小的消息"为测试长度
size  = min(local am.max_bcopy, remote seg_size)
t     = size / BW + overhead_local + overhead_remote + latency
score = size / t
```

其中 `BW` 是"可用带宽"：本端与对端带宽取较小值，再按共享 / 独占带宽和已用路径数折算。其余角色的打分函数同理，都是"某个典型长度下传得越快分越高"：

```text
# RMA lane：以 4 KB 为测试长度
score = 1e-3 / (latency + overhead + 4096 / BW)

# AM lane：控制消息与 eager 数据，主要看延迟
score = 1e-3 / (latency + overhead_local + overhead_remote)

# AMO lane：原子操作只看延迟
score = 1e-3 / (latency + overhead)
```

> **例子**：两条候选路径，A 是 100 Gb/s IB（延迟 1.5 μs），B 是 10 Gb/s 以太网（延迟 20 μs）。对 256 KB 消息：A 的时间 ≈ 20.5 μs + 1.5 μs + 开销；B ≈ 205 μs + 20 μs。A 的分数约是 B 的 10 倍，选 A。

#### 第三步：多轨（multi-rail）

高带宽角色可以选多条 lane 并行传输，规则是：

- 带宽低于"最快 lane ÷ `UCX_MULTI_LANE_MAX_RATIO`（默认 4）"的 lane 被丢弃；
- 最多 `UCX_MAX_RNDV_RAILS`（默认 2）条用于 rendezvous，`UCX_MAX_EAGER_RAILS`（默认 1）条用于 eager，`UCX_MAX_RMA_RAILS`（默认 1）条用于 RMA；
- 每条 lane 的分片不小于 `UCX_MIN_RNDV_CHUNK_SIZE`（默认 16k）。

> **例子**：两块 100 Gb/s 网卡 + 一块 10 Gb/s 网卡。10 Gb/s 那块的带宽是最快者的 1/10，低于 1/4 的门槛，被丢弃；剩下两块平分 100 MB 消息，各 50 MB。如果只有一块 100 Gb/s 和一块 25 Gb/s（比例 1/4，恰好达标），则按 4:1 拆分，即 80 MB + 20 MB，两条链路同时结束。

#### 协议选择框架（协议 v2）

lane 选定之后，UCP 还要决定"每个长度区间用哪个协议"。框架的工作方式（`src/ucp/proto`）：

- **选择键**：操作类型（tag send、AM recv、RMA put、rendezvous 分片……）+ 数据类型类别 + 内存类型 + 设备 + 标志；
- **代价模型**：每个候选协议提供一条**分段线性**的代价曲线（最多 24 段），形如 $\text{cost}(n) = a + b \cdot n$；框架在每个长度区间取代价最小者，构成"包络"；
- **固定开销默认值**（`UCX_PROTO_OVERHEAD`）：`single:5ns, multi:10ns, rndv_offload:40ns, rndv_rtr:40ns, rndv_rts:275ns, sw:40ns, rkey_ptr:0`；
- **fallback 规则**：如果某区间里有一个协议把另一个协议列为 fallback，即使 fallback 更便宜也优先用前者（保证语义，例如需要 rkey 的协议优先）；
- **缓存与重配置**：结果缓存在端点配置里；lane 发生变化（对端不可达、故障恢复）时重新选择。

```text
function select_protocol(ep, key, len):
    if key not in ep.proto_cache:
        candidates = []
        for proto in ucp_protocols:                    # 所有已注册协议
            perf = proto.probe(ep, key)                # 分段线性代价函数（必须是输入的纯函数）
            if perf is not None:
                candidates.append((proto, perf))
        ep.proto_cache[key] = build_envelope(candidates)
    return ep.proto_cache[key].lookup(len)

function build_envelope(candidates):
    for each 长度区间 [lo, hi):
        best = argmin over candidates of cost(len)      # 每个区间取最便宜的协议
        apply fallback 规则
```

> **例子**：`rndv_rts:275ns` 这个默认值说明"发一条 RTS 控制消息"的软件开销约 275 ns，是单 lane 协议（5 ns）的 55 倍 —— 这正是 rendezvous 在小消息上不划算的量化原因，也是 3.3 节公式里 $\alpha_r > \alpha_e$ 的来源。

**怎么看结果**：`UCX_PROTO_INFO=y` 打印所有协议；`used` 只打印实际用到的；也可以给通配模式（如 `'*tag*gpu*'`）；`UCX_PROTO_INFO_DIR=<目录>` 把结果写到文件。`ucx_info -p` / `ucx_info -e` 在不运行应用的情况下打印协议矩阵。

### 3.8 性能公式汇总

**（1）Hockney 模型 —— 最常用的延迟 / 带宽分解**

$$T(n) = \alpha + \beta \cdot n$$

- $\alpha$：与长度无关的固定开销（软件栈 + 握手 + 线上延迟），单位秒；
- $\beta$：每字节的传输时间，等于渐近带宽的倒数，单位秒 / 字节；
- $n$：消息长度（字节）。

> **例子**：$\alpha = 2\ \mu s$，$\beta = 1 / (12.5\ \text{GB/s}) = 0.08\ \text{ns/B}$（100 Gb/s 链路）。8 KB 消息的传输时间 $T = 2000 + 8192 \times 0.08 = 2655\ \text{ns}$，有效带宽 $= 8192 / 2655\ \text{ns} = 3.1\ \text{GB/s}$，只有线速的 25%。**小消息永远达不到线速，因为时间都花在 $\alpha$ 上。**

**（2）LogGP 模型 —— 把固定开销拆得更细**

$$T(n) = L + o_s + o_r + (n - 1) \cdot G$$

- $L$：线上延迟（latency）；$o_s$、$o_r$：发送端 / 接收端软件开销（overhead）；$G$：每字节间隔（gap，带宽倒数）。
- 小消息：$T \approx L + o_s + o_r$，与长度无关；大消息：$T \approx n \cdot G$，由带宽决定。

> **例子**：$L = 1.5\ \mu s$，$o_s = o_r = 0.25\ \mu s$，$G = 0.08\ \text{ns/B}$。64 字节消息：$T \approx 2.0\ \mu s$；16 MB 消息：$T \approx 2\ \mu s + 16{,}777{,}216 \times 0.08\ \text{ns} = 1.34\ \text{ms}$。两者相差 670 倍。

**（3）带宽延迟积（BDP）—— 决定"在途数据量"**

$$\text{BDP} = B \times \text{RTT}$$

> **例子**：100 Gb/s（12.5 GB/s）× 10 μs RTT ≈ 125 KB。要吃满带宽，链路上必须同时有 125 KB 的数据在飞 —— 这决定了流水线分片大小、队列深度、接收缓冲区的下限。

**（4）多轨总带宽**

$$B_{\text{total}} = \sum_i B_i, \qquad p_i = \frac{B_i}{\sum_j B_j}$$

> **例子**：两块 100 Gb/s 网卡各分 50%，$B_{\text{total}} = 25\ \text{GB/s}$，每条链路同时发 50 MB，同时结束。

**（5）注册开销摊销**

$$T_{\text{per\_msg}} = \frac{T_{\text{reg}}}{N_{\text{reuse}}}$$

> **例子**：注册 16 MB 耗时 1 ms，缓冲区复用 1000 次，则每次分摊 1 μs；若每次都换新缓冲区（不复用），每次多付 1 ms，性能差三个数量级。这是"复用缓冲区"和"显式 `ucp_mem_map()`"两条优化建议的来源。

## 4. 系统架构与数据流

### 4.1 分层架构总览

```mermaid
flowchart TB
    subgraph UCP["UCP 协议层 libucp.so"]
        direction LR
        CORE["core<br/>context / worker / ep / request / rkey"]
        PROTO["proto<br/>协议选择框架"]
        WIRE["wireup<br/>握手与 lane 选择"]
        TAG["tag<br/>标签匹配"]
        RNDV["rndv<br/>会合协议"]
        RMA["rma<br/>PUT / GET / 原子"]
        AM["am<br/>Active Message"]
        STREAM["stream<br/>字节流"]
        DT["dt<br/>数据类型迭代"]
    end

    subgraph UCT["UCT 传输层 libuct.so"]
        direction LR
        T1["IB / RoCE<br/>rc_mlx5 · dc_mlx5 · ud_mlx5 · rc_verbs"]
        T2["共享内存<br/>posix · sysv · cma · knem · xpmem · self"]
        T3["TCP"]
        T4["GPU<br/>cuda_copy · cuda_ipc · gdr_copy · rocm_copy · rocm_ipc"]
        T5["其他<br/>ugni · efa · ze · gaudi"]
    end

    subgraph SVC["UCS 服务 libucs.so"]
        S1["内存池 · 队列 / 哈希 · 锁 · 配置解析 · 日志 · CPU / PCIe 拓扑 · 统计"]
    end

    subgraph MEM["UCM 内存 libucm.so"]
        M1["拦截 mmap / munmap / malloc / free，为注册缓存提供失效事件"]
    end

    subgraph DRV["驱动与硬件"]
        D1["rdma-core / libibverbs"]
        D2["Linux 内核：socket · CMA · XPMEM"]
        D3["CUDA / ROCm 运行时"]
    end

    UCP --> UCT
    UCT --> DRV
    SVC -.-> UCP
    SVC -.-> UCT
    MEM -.-> UCP
```

| 层 | 职责 | 例子 |
|---|---|---|
| **UCP** | 把多个 UCT 传输组合成一个端点：标签匹配、流、RMA、原子操作、Active Message；协议选择、分片、多轨、内存类型处理 | 一条 16 MB 的 tag 消息被拆成 4 段，走两条 lane |
| **UCT** | 把每种硬件封装成统一原语：short / bcopy / zcopy 的 Active Message、PUT / GET、原子操作；管理内存域、接口、传输端点 | `uct_ep_get_zcopy()` 最终变成一次 RDMA READ |
| **UCS** | 通用基础设施：内存池、队列、哈希、锁、配置、日志、拓扑 | `ucs_mpool` 管理请求对象，避免每次通信都 `malloc` |
| **UCM** | 拦截内存分配 / 释放事件 | 应用 `free()` 一块已注册的内存时通知注册缓存注销 |

> **例子**：一个进程里，UCS 的内存池给 UCP 提供请求对象，UCM 把 `munmap` 事件交给 UCP 的注册缓存，UCP 决定用 UCT 的哪个传输发数据 —— 四层各管一件事，这也是 UCX 能在几十种硬件组合上复用同一套协议代码的原因。

### 4.2 对象模型：从 context 到 lane

**UCP 侧**（`src/ucp/core`）：

```mermaid
flowchart TB
    CTX["ucp_context_h<br/>进程级：配置、内存域列表、注册缓存"]
    W["ucp_worker_h<br/>线程级：进度引擎、请求池、标签匹配队列"]
    ADDR["ucp_address_t<br/>worker 地址：可序列化的设备地址列表"]
    EP["ucp_ep_h<br/>到某一个对端的端点"]
    REQ["ucp_request_t<br/>一次在途操作（从内存池分配、复用）"]
    RKEY["ucp_rkey_h<br/>对端内存的访问凭证"]

    CTX -->|"1 : N"| W
    W -->|"1 : 1"| ADDR
    W -->|"1 : N"| EP
    W -->|"1 : N"| REQ
    EP -->|"1 : N"| LANES
    RKEY -.-> EP

    subgraph LANES["lane（通道）：每个角色一条或多条"]
        L0["lane 0：AM<br/>uct_ep_h → rc_mlx5"]
        L1["lane 1：RMA_BW（rendezvous zcopy）<br/>uct_ep_h → rc_mlx5"]
        L2["lane 2：RMA_BW<br/>uct_ep_h → cma"]
        L3["lane 3：AMO<br/>uct_ep_h → rc_mlx5"]
    end
```

**UCT 侧**（`docs/uml/uct.dot`）：

```mermaid
flowchart LR
    COMP["uct_component_h<br/>一类传输的插件<br/>ib / tcp / sm / cuda ..."]
    MD["uct_md_h<br/>内存域：一块设备或内存的<br/>注册 / 分配能力"]
    IFACE["uct_iface_h<br/>接口：打开设备、<br/>轮询完成队列"]
    TLEP["uct_ep_h<br/>传输端点：一条 QP /<br/>一段共享内存 / 一个 socket"]
    COMP --> MD
    MD --> IFACE
    IFACE --> TLEP
```

**UCP 与 UCT 的对应关系**：

| UCP 对象 | 粒度 | 对应的 UCT 资源 | 例子 |
|---|---|---|---|
| `ucp_context_h` | 进程（通常一个） | 一组 `uct_component_h` + `uct_md_h` | 进程内所有 worker 共享内存域和注册缓存 |
| `ucp_worker_h` | 线程（每线程一个） | 一个 `uct_worker_h` + 若干 `uct_iface_h`（每个设备一个） | 打开 `mlx5_0:1` 的 rc_mlx5、cma、tcp 三个接口 |
| `ucp_address_t` | worker | 各接口的设备地址 + 接口地址 + 能力位图 | 序列化后几百字节，通过带外通道发给对端 |
| `ucp_ep_h` | 对端 | 若干 `uct_ep_h`，每条 lane 一个 | 到 rank 7 的端点：AM lane + RNDV lane + AMO lane |
| `ucp_request_t` | 一次操作 | 内部持有 `uct_completion_t` | 一次 `ucp_tag_send_nbx()` 对应一个请求对象 |
| `ucp_rkey_h` | 对端的一块内存 | 一组 `uct_rkey_t`（每种传输一个） | 对端注册的 16 MB 缓冲区 |

**lane（通道）**：一个 UCP 端点不是一条连接，而是若干条 lane 的集合，每条 lane 是一个 UCT 端点，承担一种或多种角色。角色定义在 `src/ucp/proto/lane_type.h`：

| 角色 | 用途 |
|---|---|
| `AM` / `AM_BW` | 发送 Active Message（控制消息、eager 数据）；`AM_BW` 用于高带宽场景 |
| `RMA` / `RMA_BW` | PUT / GET |
| `RKEY_PTR` | 获取对端内存的本地可解引用指针 |
| `AMO` | 原子操作 |
| `TAG` | 硬件标签匹配卸载 |
| `CM` | 连接管理（wireup） |
| `KEEPALIVE` | 连通性检查 |
| `DEVICE` | 设备端（GPU）操作 |

> **例子**：两个同机进程之间的端点可能有 3 条 lane：lane 0 用 `posix` 共享内存发控制消息，lane 1 用 `cma` 做零拷贝，lane 2 用 `cma` 做原子操作。跨机时则是 lane 0 用 `rc_mlx5` 发控制消息、lane 1 用 `rc_mlx5` 做 RDMA READ。应用只看到一个 `ucp_ep_h`。

### 4.3 启动与建连的数据流

```mermaid
sequenceDiagram
    autonumber
    participant App as 应用
    participant Cfg as 配置
    participant Ctx as ucp_context
    participant W as ucp_worker
    participant U as UCT
    participant Peer as 对端

    App->>Cfg: ucp_config_read(NULL, NULL, &config)
    Note over Cfg: 读环境变量 UCX_* 与 {prefix}/etc/ucx/ucx.conf
    App->>Ctx: ucp_init(&params, config, &ctx)
    Ctx->>U: 探测可用传输，打开内存域 uct_md_open()
    App->>W: ucp_worker_create(ctx, &wparams, &worker)
    W->>U: 为每个设备打开接口 uct_iface_open()，建 CQ / 共享内存段
    App->>W: ucp_worker_get_address(worker, &addr, &len)
    W-->>App: 序列化后的 worker 地址
    App->>Peer: 带外交换地址（TCP socket / MPI / 文件 ...）
    App->>W: ucp_ep_create(worker, {address = peer_addr}, &ep)
    Note over W: wireup：解析对端地址 → 为每个角色选 lane → 创建 UCT 端点
    App->>W: ucp_worker_progress(worker)
    W->>U: 轮询各接口，完成剩余握手
    Note over App,Peer: 此后 ep 可用于 tag / stream / RMA / AMO
```

> **例子**：`ucp_worker_get_address()` 返回的地址不是 IP 地址，而是一段二进制 blob，里面是"我有哪些设备、每个设备的地址是什么、我支持哪些能力"。它必须原样传给对端的 `ucp_ep_create()`。新版本中该函数已标记为 deprecated，推荐改用 `ucp_worker_query()` 配合 `UCP_WORKER_ATTR_FIELD_ADDRESS`；第 6 章示例为了兼容旧版本仍使用它。

> **例子**：地址交换这一步 UCX 不管。MPI 实现通常借用已有的 OOB 通道（`MPI_Comm_dup` 后的点对点消息）；独立程序常用 TCP socket；`ucx_perftest` 则有自己的启动协议。

### 4.4 发送路径：一条消息如何穿过各层

```mermaid
flowchart TB
    A["ucp_tag_send_nbx(ep, buf, len, tag, &param)"] --> B{"协议表里有缓存？"}
    B -- 否 --> C["协议选择框架<br/>枚举候选协议，按代价模型分段选最优"]
    C --> D["缓存到端点配置"]
    B -- 是 --> D
    D --> E{"选中的协议"}
    E -- "eager short / bcopy" --> F["uct_ep_am_short / uct_ep_am_bcopy<br/>tag 头 + 数据拷入弹跳缓冲"]
    E -- "eager zcopy" --> G["uct_ep_am_zcopy<br/>注册内存，网卡直接读用户缓冲"]
    E -- "rendezvous" --> H["发 RTS 控制消息<br/>tag、长度、数据地址、rkey"]
    F --> I["驱动下发<br/>ibv_post_send / writev / memcpy"]
    G --> I
    H --> I
    I --> J["返回：NULL（已完成）或 request 指针（UCS_INPROGRESS）"]
```

> **例子**：64 字节消息走最上面一条分支：`ucp_tag_send_nbx()` 内部查协议表 → `uct_ep_am_short()` → `ibv_post_send()`（数据 inline 在 WQE 里）→ 敲一次网卡门铃（doorbell）→ 函数返回 `NULL`，整个过程几百纳秒。

**接收路径**（在 `ucp_worker_progress()` 里）：

```mermaid
flowchart TB
    A["ucp_worker_progress(worker)"] --> B["对每个 uct_iface 调用 uct_iface_progress()"]
    B --> C["驱动轮询完成队列<br/>CQE / epoll / 共享内存 FIFO"]
    C --> D{"事件类型"}
    D -- "收到 Active Message" --> E["UCP 的 AM 处理函数"]
    E --> F{"expected 队列里有匹配请求？"}
    F -- 是 --> G["数据拷入用户缓冲区<br/>完成请求 → 触发回调"]
    F -- 否 --> H["存入 unexpected 队列"]
    D -- "发送完成" --> I["释放弹跳缓冲 / 标记 zcopy 完成"]
    D -- "RDMA READ 完成" --> J["推进 rendezvous 状态机 → 发 ATS"]
    G --> K["用户回调在 progress 上下文中执行"]
    I --> K
    J --> K
```

> **例子**：`ucp_worker_progress()` 的返回值是"本次调用处理的事件数"。返回 0 不代表没有进展（可能只推进了状态机），但如果长时间为 0，通常说明没有任何通信在途。

### 4.5 建连（wireup）：端点如何从"刚创建"到"完全可用"

`ucp_ep_create()` 返回后，端点并不一定立刻可用。UCX 还要完成三件事：选 lane、创建 UCT 端点、与对端交换 UCT 层地址。代码在 `src/ucp/wireup`。

#### 两条建连路径

| 路径 | 触发方式 | 对端地址怎么来 |
|---|---|---|
| **地址式** | `ucp_ep_params_t.address` 非空 | 应用带外交换 worker 地址（第 6 章示例） |
| **连接管理器式** | `ucp_ep_params_t.sockaddr` / `conn_request`；服务端用 `ucp_listener_create()` 监听 | 通过 rdmacm 或 TCP socket 连接管理器交换 |

#### 握手状态机

```mermaid
sequenceDiagram
    autonumber
    participant A as 端点 A（发起方）
    participant PA as A 的代理端点
    participant B as 端点 B

    Note over A,B: 双方已通过带外拿到对方 worker 地址
    A->>A: ucp_ep_create → 选 lane → 创建 UCT 端点
    A->>PA: 握手期间用户请求暂存在代理端点
    A->>B: WIREUP REQUEST（携带 A 的 UCT 端点地址）
    B->>B: 找到或创建内部端点，选 lane，创建 UCT 端点
    B->>A: WIREUP REPLY（携带 B 的 UCT 端点地址）
    A->>A: 连接 UCT 端点（uct_ep_connect_to_ep）
    A->>B: WIREUP ACK
    Note over A,B: 握手完成；代理端点把暂存请求通过正式 lane 重新发出
```

- **消息类型**（`wireup.h`）：`PRE_REQUEST`、`REQUEST`、`REPLY`、`ACK`、`EP_CHECK`、`EP_REMOVED`、`REPLY_RECONFIG`，以及容错恢复用的 `LANES_ADDR_REQUEST / REPLY / ACK`。
- **代理端点（proxy ep）**：握手期间，lane 上先放一个代理端点，用户请求暂存在队列里；握手完成后通过正式 lane 重新发出，对应用透明 —— 所以应用不需要等"连接建立"再发消息。
- **同时建连**：两端同时 `ucp_ep_create()` 时，靠 worker UUID 判定谁做发起方，避免重复建端点。
- **确定性**：给定同一对本端 / 对端地址，双方必须选出相同的 lane 分配，否则会不匹配（`select.c` 的平局规则就是为此）。

> **例子**：两个进程各自 `ucp_ep_create()` 后立刻 `ucp_tag_send_nbx()`，不需要任何"等待连接就绪"的代码 —— 发送请求会先被代理端点缓存，握手一完成就自动发出。

### 4.6 内存注册的数据流

```mermaid
sequenceDiagram
    autonumber
    participant App as 应用
    participant UCM as UCM 钩子
    participant RC as 注册缓存 rcache
    participant MD as UCT 内存域
    participant Drv as rdma-core
    participant Peer as 对端

    App->>RC: 发送 / 接收需要注册 buf
    RC->>RC: 按地址区间查找
    alt 未命中
        RC->>MD: uct_md_mem_reg(md, buf, len)
        MD->>Drv: ibv_reg_mr()
        Drv-->>MD: lkey / rkey
        MD-->>RC: memh
    else 命中
        RC-->>RC: 复用已有 memh
    end
    RC-->>App: rkey
    Note over App,Peer: rendezvous：rkey 随 RTS 发给对端；RMA：ucp_memh_pack() 后带外发送
    App->>Peer: rkey + 远端地址
    Peer->>Drv: 携带 rkey 发起 RDMA READ / WRITE
    App->>UCM: munmap / free(buf)
    UCM->>RC: 内存失效事件
    RC->>MD: uct_md_mem_dereg()
    MD->>Drv: ibv_dereg_mr()
```

> **例子**：如果你的程序用自定义内存池（一次 `mmap` 一大块，再切分给各个张量），那么注册缓存只需要注册这一大块一次，之后所有张量的发送都命中缓存 —— 这就是"大块分配 + 复用"在 RDMA 程序里格外重要的原因。

### 4.7 GPU 数据流

```mermaid
flowchart TB
    A["ucp_tag_send_nbx(ep, d_buf, len, tag)"] --> B["内存类型检测<br/>uct_md_detect_memory_type() + memtype 缓存"]
    B --> C{"对端位置与硬件能力"}
    C -- "同机" --> D["cuda_ipc / rocm_ipc<br/>对端直接映射显存，GPU 内拷贝"]
    C -- "跨机且支持 GPUDirect RDMA" --> E["GPUDirect RDMA<br/>网卡直接 DMA 显存"]
    C -- "跨机但不支持 / 亲和性差" --> F["流水线 ppln<br/>D2H 拷贝 与 RDMA 与 H2D 拷贝 重叠"]
    C -- "小消息" --> G["eager：先 D2H 拷到主机缓冲再发"]
```

> **例子**：两台各带 8 块 GPU 的服务器，GPU 与网卡在同一 PCIe 交换机下时，16 MB 显存消息走 GPUDirect RDMA，网卡直接读写显存；如果 GPU 和网卡分处不同 NUMA 节点，GPUDirect 反而变慢（数据要穿过 PCIe 根复合体），UCX 会倾向于用"显存 → 主机内存 → 网卡"的流水线。1.23 版本新增的 `UCX_GPU_NIC_ASSIGNMENT_MODE` 就是为了按拓扑把 GPU 和 NIC 配对。

## 5. 关键参数 / 组件

### 5.1 怎么查参数

| 做法 | 命令 / API | 说明 |
|---|---|---|
| 列出所有参数和默认值 | `ucx_info -c` | 最完整的清单 |
| 带说明文档 | `ucx_info -c -f` | `-f` 表示"完整修饰"，包含每个参数的帮助文本 |
| 只看某类参数 | `ucx_info -c -F RNDV` | `-F <字符串>` 按名字过滤 |
| 生成配置文件模板 | `ucx_info -C -f` | 写入 `{prefix}/etc/ucx/ucx.conf`；环境变量优先于配置文件 |
| 列出设备与传输 | `ucx_info -d` | 排查环境的第一步 |
| 在代码里读 / 改 / 打印 | `ucp_config_read()` / `ucp_config_modify()` / `ucp_config_print()` | 不依赖环境变量 |

> **例子**：`UCX_TLS=rc,cuda ./app` 与在代码里 `ucp_config_modify(config, "TLS", "rc,cuda")` 等价。调试时用 `UCX_LOG_LEVEL=info` 确认参数确实生效（会打印解析到的 `UCX_*` 变量；拼错的变量名会触发 `UCX_WARN_UNUSED_ENV_VARS` 警告）。

### 5.2 最常用的参数

默认值取自源码树（`ucp_context.c`、`global_opts.c`、`ib_md.c`、`ib_iface.c`、`rc_iface.c`、`tcp_iface.c` 等）；不同版本可能变化，以 `ucx_info -c` 为准。

**选择与协议**

| 变量 | 默认值 | 作用 | 什么时候动它 |
|---|---|---|---|
| `UCX_TLS` | `all` | 允许使用的传输（别名：`sm`/`shm`、`ib`、`rc`、`rc_x`、`rc_v`、`ud`、`dc`、`tcp`、`cuda`、`rocm`、`ugni`…；`^` 开头表示排除） | 强制走某条路径、排除有问题的传输 |
| `UCX_NET_DEVICES` | `all` | 允许使用的网络设备，如 `mlx5_0:1`、`eth2` | 选离 GPU / CPU 最近的网卡 |
| `UCX_SHM_DEVICES` / `UCX_ACC_DEVICES` / `UCX_SELF_DEVICES` | `all` | 允许使用的同机 / 加速器 / 环回设备 | 细粒度限制 |
| `UCX_RNDV_THRESH` | `auto`（可分 `intra` / `inter` 设置） | eager → rendezvous 的长度阈值 | 测量后微调 |
| `UCX_RNDV_SCHEME` | `auto` | rendezvous 方案：`get_zcopy` / `put_zcopy` / `get_ppln` / `put_ppln` / `rkey_ptr` / `am` | 对比不同方案的性能 |
| `UCX_RNDV_FRAG_SIZE` | `host:512K,cuda:4M` | 流水线分片大小 | 调流水线效率 |
| `UCX_BCOPY_THRESH` / `UCX_ZCOPY_THRESH` | `auto` / `auto` | short → bcopy、拷贝 → 零拷贝的阈值 | 一般不动 |
| `UCX_MAX_RNDV_RAILS` | `2,assigned:auto` | rendezvous 最多并行几条 lane | 多网卡时增减 |
| `UCX_MAX_EAGER_RAILS` / `UCX_MAX_RMA_RAILS` | `1` / `1,assigned:auto` | eager / RMA 的并行 lane 数 | |
| `UCX_MIN_RNDV_CHUNK_SIZE` | `16k` | 多轨拆分时每条 lane 的最小分片 | |
| `UCX_MULTI_LANE_MAX_RATIO` | `4` | 多 lane 中"最慢 / 最快"带宽比的上限，超过就丢弃 | |
| `UCX_NUM_EPS` / `UCX_NUM_PPN` | `auto` / `auto` | 端点数、每节点进程数的提示 | 影响 RC / DC 的选择；MPI 通常自动设置 |
| `UCX_PROTO_ENABLE` | `y` | 启用协议 v2 | 排障时可设 `n` 对比 |
| `UCX_PROTO_INFO` / `UCX_PROTO_INFO_DIR` | `auto` / 空 | 打印协议选择表（`y` / `used` / 通配模式）；写到目录 | 理解"为什么走了这条协议" |

**RDMA / 网络**

| 变量 | 默认值 | 作用 |
|---|---|---|
| `UCX_IB_GPU_DIRECT_RDMA` | `try` | 是否让网卡直接访问显存 |
| `UCX_IB_GID_INDEX` | `auto` | RoCE 端口的 GID 索引 |
| `UCX_IB_SL` / `UCX_IB_TRAFFIC_CLASS` | `auto` / `auto` | 服务等级 / RoCEv2 的 DSCP（QoS） |
| `UCX_IB_NUM_PATHS` / `UCX_IB_ROCE_PATH_FACTOR` | `auto` / `1` | 每对端点的连接数（IB 的 LMC、RoCE 的 LAG） |
| `UCX_IB_SEG_SIZE` | `8192` | bounce buffer 段大小 |
| `UCX_IB_TX_QUEUE_LEN` / `UCX_IB_RX_QUEUE_LEN` | `256` / `4096` | QP 发送 / 接收队列长度 |
| `UCX_IB_TX_MIN_INLINE` / `UCX_IB_RX_INLINE` | `64` / `0` | 发送 / 接收 inline 字节数 |
| `UCX_IB_PCI_BW` | 空 | 网卡所在 PCIe 总线的有效带宽上限（用于打分） |
| `UCX_RC_TX_NUM_GET_BYTES` | `inf` | 同时在途的 RDMA READ 字节数上限 |
| `UCX_RC_TIMEOUT` / `UCX_RC_RETRY_COUNT` | `1.0s` / `7` | RC 超时与重试 |
| `UCX_RC_RNR_TIMEOUT` / `UCX_RC_RNR_RETRY_COUNT` | `1ms` / `7` | "接收方未就绪"超时与重试 |
| `UCX_RC_FC_ENABLE` / `UCX_RC_FC_WND_SIZE` | `y` / `512` | RC 流控 |
| `UCX_RC_MLX5_TM_ENABLE` | `n` | 硬件标签匹配卸载 |
| `UCX_UD_TIMEOUT` | `30s` | UD 对端不可达判定时间 |
| `UCX_TCP_TX_SEG_SIZE` / `UCX_TCP_RX_SEG_SIZE` | `8kb` / `64kb` | TCP 发送 / 接收缓冲段 |
| `UCX_TCP_SNDBUF` / `UCX_TCP_RCVBUF` | `auto` / `auto` | socket 缓冲区 |
| `UCX_TCP_PORT_RANGE` | `0` | 端口范围（0 = 由系统选） |

**内存、GPU、线程、调试**

| 变量 | 默认值 | 作用 |
|---|---|---|
| `UCX_MEM_EVENTS` | `yes` | UCM 内存事件总开关 |
| `UCX_MEM_MMAP_HOOK_MODE` | `bistro`（未编译 bistro 时为 `reloc`） | `mmap` 钩子方式：`none` / `reloc` / `bistro`（二进制打补丁） |
| `UCX_MEM_MALLOC_HOOKS` | `yes` | glibc malloc 钩子 |
| `UCX_RCACHE_ENABLE` | `try` | 用户态注册缓存 |
| `UCX_RCACHE_PURGE_ON_FORK` | `y` | fork 时清空注册缓存 |
| `UCX_MEMTYPE_CACHE` | `try` | 内存类型缓存；误判显存为主机内存时设 `n` |
| `UCX_CUDA_COPY_DMABUF` | `try` | 用 dmabuf 注册显存 |
| `UCX_CUDA_COPY_BW` | `10000MBs,h2d:8300MBs,d2h:11660MBs,d2d:320GBs` | 显存拷贝带宽估计（参与代价模型） |
| `UCX_CUDA_IPC_ENABLE_MNNVL` | `try` | 多节点 NVLink |
| `UCX_GPU_NIC_ASSIGNMENT_MODE` | `auto` | 按拓扑把 NIC 分配给 GPU（1.23+）：`off` / `flip` / `round_robin` / `shared` |
| `UCX_MAX_HCA_PER_GPU` | `inf` | 每块 GPU 最多在几块 HCA 上注册显存 |
| `UCX_USE_MT_MUTEX` | `n` | 多线程支持用互斥锁（默认自旋锁） |
| `UCX_LOG_LEVEL` / `UCX_LOG_FILE` | `warn` / 空 | 日志级别与输出文件 |
| `UCX_HANDLE_ERRORS` | release 版 `none`；调试版 `bt,freeze` | 出错时打印回溯 / 冻结进程 |
| `UCX_ERROR_SIGNALS` | `SIGILL,SIGSEGV,SIGBUS,SIGFPE` | 触发错误处理的信号 |

> **例子**：RoCE 集群上程序报 "unreachable"，先看 `show_gids` 确认 GID 索引，再设 `UCX_IB_GID_INDEX=<n>`；如果路由识别有误，设 `UCX_IB_ROCE_REACHABILITY_MODE=kernel` 改用内核路由。

> **例子**：显式设置了 `UCX_TLS=rc` 之后，GPU 显存不再被识别（因为 `cuda` 传输被排除了），传显存时段错误。正确写法是 `UCX_TLS=rc,cuda`。

### 5.3 传输清单

| 类别 | 传输名 | 机制 / 硬件 | 典型用途 |
|---|---|---|---|
| 共享内存 | `self` | 进程内环回 | 自己发给自己 |
| | `posix`、`sysv` | 共享内存段 + FIFO | 同机小消息 |
| | `cma` | Linux CMA（`process_vm_readv`） | 同机大消息零拷贝 |
| | `knem`、`xpmem` | 内核模块跨进程映射 | 同机大消息零拷贝（需安装驱动） |
| 网络 | `tcp` | TCP socket | 没有 RDMA 的环境 |
| IB / RoCE | `rc_mlx5`、`rc_verbs` | 可靠连接（mlx5 为加速路径） | 跨机主力，中小规模 |
| | `dc_mlx5` | 动态连接 | 大规模，节省 QP |
| | `ud_mlx5`、`ud_verbs` | 不可靠数据报 | 建连引导 |
| | `srd` | AWS EFA | 云环境 |
| | `rc_gda`、`gga_mlx5` | GPU 设备端发起（GDAKI 等） | GPU 直通（1.20+） |
| GPU | `cuda_copy`、`gdr_copy` | 显存 ↔ 主机内存拷贝 | 流水线的中转段 |
| | `cuda_ipc` | 同机显存共享 | 同机 GPU → GPU |
| | `rocm_copy`、`rocm_ipc` | AMD GPU | |
| | `ze_copy`、`ze_ipc`、`gaudi_gdr` | Intel GPU / Gaudi | |
| 其他 | `ugni_smsg`、`ugni_rdma`、`ugni_udt` | Cray Gemini / Aries | 超算 |

**已移除的传输**（升级时注意）：`rocm_gdr`（1.14 移除）、`rocm_cma`（1.6）、IB CM（1.11）、DC verbs（1.6）。硬件标签匹配不是独立传输，而是 `rc_mlx5` / `dc_mlx5` 的能力（`UCX_RC_MLX5_TM_ENABLE`）。

> **例子**：同机两个进程各持有一块 GPU 的显存，UCX 选 `cuda_ipc`（对端直接映射显存）；跨机时选 `rc_mlx5` + GPUDirect RDMA；同机 CPU 进程之间的小消息走 `posix`，大消息走 `cma`。这些都由 3.7 节的打分自动决定。

### 5.4 工具

**`ucx_info`**（不需要运行应用就能查看环境与配置）

| 选项 | 作用 |
|---|---|
| `-v` | 版本信息 |
| `-d` | 设备与传输（排查第一步）；`-t <传输名>` 只看某个传输 |
| `-b` | 构建配置 |
| `-s` | 系统信息；`-T` 打印系统拓扑；`-M` 打印内存拷贝带宽 |
| `-c` | 所有参数及默认值；`-f` 完整修饰（含说明）；`-F <串>` 过滤；`-a` 显示隐藏参数 |
| `-C` | 生成配置文件格式（默认值被注释） |
| `-u <特性>` | 假定应用需要的能力：`a` 原子、`r` RMA、`t` tag、`s` stream、`m` AM、`x` 导出内存句柄、`d` 设备操作；可加修饰 `w` wakeup、`e` 错误处理 |
| `-p` / `-w` / `-e` | UCP context / worker / endpoint 配置（需配合 `-u`）；`-e` 可配 `-P self\|intra\|inter` 指定对端位置 |
| `-n <数>` / `-N <数>` | 估计的端点数 / 每节点进程数 |
| `-m <大小>[,<类型>]` | UCP 内存分配信息（需配合 `-u`） |

> **例子**：`ucx_info -u t -e -P inter` 可以在不启动应用的情况下查看"跨节点 tag 消息"的端点协议配置；具体语法以 `ucx_info -h` 为准。

**`ucx_perftest`**（性能基线）

| 选项 | 作用 |
|---|---|
| `-t <测试>` | 测试类型：`tag_lat`、`tag_bw`、`tag_sync_lat`、`put_lat`、`put_bw`、`get_lat`、`get_bw`、`am_lat`、`am_bw`、`stream_lat`、`stream_bw` 等 |
| `-n <次数>` / `-w <次数>` | 迭代次数 / 预热次数 |
| `-s <大小>` | 消息大小（可给多个值） |
| `-c <CPU 列表>` | 绑核 |
| `-m <发送内存>[:设备][,<接收内存>[:设备]]` | 内存分配器（如 `host`、`cuda`） |
| `-D <contig\|iov\|sgl>` | 数据类型布局（UCP） |
| `-O <数>` | 最多未完成的发送数 |
| `-R <百分位>` | 延迟测试的百分位 |
| `-e <none\|peer\|failover>` | 端点错误处理模式 |
| `-E <poll\|sleep>` | 等待模式 |
| `-I` | 启用 wakeup 特性 |
| `-b <文件>` | 批量测试 |
| `-p <端口>` | 端口 |
| `-d <设备>` / `-x <传输>` / `-D <short\|bcopy\|zcopy>` | 仅 UCT 模式：设备 / 传输 / 发送方式 |

> **例子**：README 里的用法 —— 服务端 `ucx_perftest -c 0`，客户端 `ucx_perftest <服务端主机名> -t tag_lat -c 1`。注意 `-c` 是绑核，不是"客户端"；`-e` 是错误处理模式。

### 5.5 代码级组件：初始化时最关键的几个结构体

| 结构体 | 关键字段 | 作用 |
|---|---|---|
| `ucp_params_t` | `features`、`request_size`、`request_init` / `request_cleanup`、`tag_sender_mask`、`mt_workers_shared`、`estimated_num_eps` / `estimated_num_ppn`、`name` | 声明应用需要的能力；给请求对象附加用户私有数据；给出规模提示 |
| `ucp_worker_params_t` | `thread_mode`（`UCS_THREAD_MODE_SINGLE` / `SERIALIZED` / `MULTI`）、`events`、`event_fd`、`name` | 线程模型与事件通知 |
| `ucp_ep_params_t` | `address`（地址式建连）或 `sockaddr` / `conn_request`（连接管理器式）、`err_mode`（`NONE` / `PEER` / `FAILOVER`）、`err_handler`、`flags` | 定义端点怎么建、出错怎么办 |
| `ucp_request_param_t` | `op_attr_mask`（`UCP_OP_ATTR_FIELD_CALLBACK`、`USER_DATA`、`DATATYPE`、`MEMH`、`RECV_INFO`…）、`cb.send` / `cb.recv` / `cb.recv_stream` / `cb.recv_am`、`user_data`、`datatype`、`memh` | 每次操作的回调、数据类型、预注册句柄 |

**能力位（`UCP_FEATURE_*`）**：`TAG`、`RMA`、`AMO32`、`AMO64`、`WAKEUP`、`STREAM`、`AM`、`EXPORTED_MEMH`、`DEVICE`。用到的能力必须在 `ucp_init()` 里声明。

> **例子**：要在一次发送里带上预注册的内存句柄（省掉注册缓存查找），就在 `param.op_attr_mask` 里加上 `UCP_OP_ATTR_FIELD_MEMH` 并设置 `param.memh`；要用 iovec 发送，就设 `param.datatype = ucp_dt_make_iov()`。

## 6. 完整示例：从输入到输出逐步推演

### 6.1 场景

一个单文件程序，父进程是 server，子进程是 client：

1. 两个进程各自初始化 UCX（context + worker），取出自己的 worker 地址；
2. 用普通 TCP socket（`127.0.0.1:13337`）交换 worker 地址 —— 带外（OOB）交换；
3. 各自 `ucp_ep_create()` 建立到对端的端点；
4. server 先 post 接收，client 发送 64 字节消息；server 收到后回一条；
5. 关闭端点，销毁 worker 与 context。

需要 Linux 和 UCX ≥ 1.9（`nbx` API）。

### 6.2 完整代码

```c
/*
 * ucx_tag_demo.c —— UCX 标签匹配最小完整示例
 *
 * 编译：gcc -O2 -Wall -o ucx_tag_demo ucx_tag_demo.c $(pkg-config --cflags --libs ucx)
 * 运行：./ucx_tag_demo
 *      UCX_LOG_LEVEL=info UCX_PROTO_INFO=y ./ucx_tag_demo    # 观察 UCX 内部行为
 */
#include <ucp/api/ucp.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#define OOB_PORT 13337
#define TAG      ((ucp_tag_t)0x1337)
#define TAG_MASK ((ucp_tag_t)UINT64_MAX)
#define MSG_LEN  64

/* 回调通过 user_data 通知主循环"这次操作完成了" */
struct op_ctx {
    int done;
};

static void send_cb(void *request, ucs_status_t status, void *user_data)
{
    struct op_ctx *ctx = (struct op_ctx *)user_data;

    (void)request;
    if (status != UCS_OK) {
        fprintf(stderr, "send failed: %s\n", ucs_status_string(status));
    }
    ctx->done = 1;
}

static void recv_cb(void *request, ucs_status_t status,
                    const ucp_tag_recv_info_t *tag_info, void *user_data)
{
    struct op_ctx *ctx = (struct op_ctx *)user_data;

    (void)request;
    if (status != UCS_OK) {
        fprintf(stderr, "recv failed: %s\n", ucs_status_string(status));
    } else if (tag_info != NULL) {
        printf("  [recv cb] length=%zu sender_tag=0x%lx\n",
               tag_info->length, (unsigned long)tag_info->sender_tag);
    }
    ctx->done = 1;
}

/*
 * 等待一个 nbx 操作完成。三种返回值要分清：
 *   NULL               —— 立即完成（回调不会被调用）
 *   UCS_PTR_IS_ERR(p)  —— 出错，UCS_PTR_STATUS(p) 是错误码
 *   其他指针           —— 请求句柄，需要 progress 直到回调触发，最后 ucp_request_free()
 */
static ucs_status_t wait_req(ucp_worker_h worker, void *req, struct op_ctx *ctx)
{
    ucs_status_t status;

    if (req == NULL) {
        return UCS_OK;
    }
    if (UCS_PTR_IS_ERR(req)) {
        return UCS_PTR_STATUS(req);
    }
    while (!ctx->done) {
        ucp_worker_progress(worker);
    }
    status = ucp_request_check_status(req);
    ucp_request_free(req);
    return status;
}

static ucs_status_t tag_send(ucp_worker_h worker, ucp_ep_h ep, const void *buf,
                             size_t len, ucp_tag_t tag)
{
    ucp_request_param_t param;
    struct op_ctx       ctx = {0};

    memset(&param, 0, sizeof(param));
    param.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK | UCP_OP_ATTR_FIELD_USER_DATA;
    param.cb.send      = send_cb;
    param.user_data    = &ctx;

    return wait_req(worker, ucp_tag_send_nbx(ep, buf, len, tag, &param), &ctx);
}

static ucs_status_t tag_recv(ucp_worker_h worker, void *buf, size_t len,
                             ucp_tag_t tag, ucp_tag_t tag_mask)
{
    ucp_request_param_t param;
    struct op_ctx       ctx = {0};

    memset(&param, 0, sizeof(param));
    param.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK | UCP_OP_ATTR_FIELD_USER_DATA;
    param.cb.recv      = recv_cb;
    param.user_data    = &ctx;

    return wait_req(worker,
                    ucp_tag_recv_nbx(worker, buf, len, tag, tag_mask, &param),
                    &ctx);
}

static ucs_status_t init_ucx(ucp_context_h *context_p, ucp_worker_h *worker_p)
{
    ucp_config_t       *config;
    ucp_params_t        params;
    ucp_worker_params_t wparams;
    ucs_status_t        status;

    /* 读取环境变量 UCX_* 和配置文件，得到一份配置 */
    status = ucp_config_read(NULL, NULL, &config);
    if (status != UCS_OK) {
        return status;
    }

    /* 声明需要的能力：标签匹配 + 单边访问 */
    memset(&params, 0, sizeof(params));
    params.field_mask = UCP_PARAM_FIELD_FEATURES;
    params.features   = UCP_FEATURE_TAG | UCP_FEATURE_RMA;

    status = ucp_init(&params, config, context_p);
    ucp_config_release(config);
    if (status != UCS_OK) {
        return status;
    }

    /* 每个线程一个 worker；这里只有一个线程 */
    memset(&wparams, 0, sizeof(wparams));
    wparams.field_mask  = UCP_WORKER_PARAM_FIELD_THREAD_MODE;
    wparams.thread_mode = UCS_THREAD_MODE_SINGLE;

    return ucp_worker_create(*context_p, &wparams, worker_p);
}

static ucs_status_t make_ep(ucp_worker_h worker, const ucp_address_t *peer_addr,
                            ucp_ep_h *ep_p)
{
    ucp_ep_params_t ep_params;

    memset(&ep_params, 0, sizeof(ep_params));
    ep_params.field_mask = UCP_EP_PARAM_FIELD_REMOTE_ADDRESS;
    ep_params.address    = peer_addr;

    return ucp_ep_create(worker, &ep_params, ep_p);
}

static ucs_status_t close_ep(ucp_worker_h worker, ucp_ep_h ep)
{
    ucp_request_param_t param;
    ucs_status_t        status;
    void               *req;

    memset(&param, 0, sizeof(param));      /* op_attr_mask = 0：优雅关闭（先 flush） */
    req = ucp_ep_close_nbx(ep, &param);
    if (UCS_PTR_IS_ERR(req)) {
        return UCS_PTR_STATUS(req);
    }
    if (req == NULL) {
        return UCS_OK;
    }
    do {
        ucp_worker_progress(worker);
        status = ucp_request_check_status(req);
    } while (status == UCS_INPROGRESS);
    ucp_request_free(req);
    return status;
}

/* ---------------- TCP 带外（OOB）通道：只用来交换 worker 地址 ---------------- */

static int send_all(int fd, const void *buf, size_t len)
{
    const char *p = (const char *)buf;

    while (len > 0) {
        ssize_t n = send(fd, p, len, 0);
        if (n <= 0) {
            return -1;
        }
        p   += n;
        len -= (size_t)n;
    }
    return 0;
}

static int recv_all(int fd, void *buf, size_t len)
{
    char *p = (char *)buf;

    while (len > 0) {
        ssize_t n = recv(fd, p, len, 0);
        if (n <= 0) {
            return -1;
        }
        p   += n;
        len -= (size_t)n;
    }
    return 0;
}

static int oob_send_addr(int fd, const ucp_address_t *addr, size_t len)
{
    uint64_t l = (uint64_t)len;

    return send_all(fd, &l, sizeof(l)) || send_all(fd, addr, len);
}

static int oob_recv_addr(int fd, ucp_address_t **addr_p, size_t *len_p)
{
    uint64_t l = 0;
    void    *buf;

    if (recv_all(fd, &l, sizeof(l)) != 0) {
        return -1;
    }
    buf = malloc((size_t)l);
    if (buf == NULL) {
        return -1;
    }
    if (recv_all(fd, buf, (size_t)l) != 0) {
        free(buf);
        return -1;
    }
    *addr_p = (ucp_address_t *)buf;
    *len_p  = (size_t)l;
    return 0;
}

static int connect_loopback(int port)
{
    struct sockaddr_in sa;
    int                fd = socket(AF_INET, SOCK_STREAM, 0);

    if (fd < 0) {
        perror("socket");
        return -1;
    }
    memset(&sa, 0, sizeof(sa));
    sa.sin_family      = AF_INET;
    sa.sin_port        = htons(port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        perror("connect");
        close(fd);
        return -1;
    }
    return fd;
}

/* ---------------- server 与 client 共用的主流程 ---------------- */

static int run(int is_server, int fd)
{
    const char    *name = is_server ? "server" : "client";
    ucp_context_h  context    = NULL;
    ucp_worker_h   worker     = NULL;
    ucp_ep_h       ep         = NULL;
    ucp_address_t *local_addr = NULL, *peer_addr = NULL;
    size_t         local_len = 0, peer_len = 0;
    ucs_status_t   status;
    char           sbuf[MSG_LEN], rbuf[MSG_LEN], b = 0;
    int            ret = -1;

    /* 1. 初始化 context 与 worker */
    status = init_ucx(&context, &worker);
    if (status != UCS_OK) {
        fprintf(stderr, "[%s] init_ucx: %s\n", name, ucs_status_string(status));
        goto out;
    }
    /* ucp_worker_print_info(worker, stdout); */   /* 打印 worker 打开的传输与资源 */

    /* 2. 取本端 worker 地址，并通过 TCP 与对端交换 */
    status = ucp_worker_get_address(worker, &local_addr, &local_len);
    if (status != UCS_OK) {
        fprintf(stderr, "[%s] ucp_worker_get_address: %s\n", name,
                ucs_status_string(status));
        goto out;
    }
    printf("[%s] worker address: %zu bytes\n", name, local_len);

    if (is_server) {
        if (oob_send_addr(fd, local_addr, local_len) != 0 ||
            oob_recv_addr(fd, &peer_addr, &peer_len) != 0) {
            fprintf(stderr, "[%s] OOB exchange failed\n", name);
            goto out;
        }
    } else {
        if (oob_recv_addr(fd, &peer_addr, &peer_len) != 0 ||
            oob_send_addr(fd, local_addr, local_len) != 0) {
            fprintf(stderr, "[%s] OOB exchange failed\n", name);
            goto out;
        }
    }
    printf("[%s] peer address: %zu bytes\n", name, peer_len);

    /* 3. 用对端地址建立端点 */
    status = make_ep(worker, peer_addr, &ep);
    if (status != UCS_OK) {
        fprintf(stderr, "[%s] ucp_ep_create: %s\n", name, ucs_status_string(status));
        goto out;
    }

    /* 4. 一收一发：server 先收后发，client 先发后收 */
    memset(sbuf, 0, sizeof(sbuf));
    memset(rbuf, 0, sizeof(rbuf));
    snprintf(sbuf, sizeof(sbuf), "Hello from %s pid %d", name, (int)getpid());

    if (is_server) {
        status = tag_recv(worker, rbuf, sizeof(rbuf), TAG, TAG_MASK);
        if (status != UCS_OK) {
            fprintf(stderr, "[server] tag_recv: %s\n", ucs_status_string(status));
            goto out;
        }
        printf("[server] received: %s\n", rbuf);

        status = tag_send(worker, ep, sbuf, sizeof(sbuf), TAG);
        if (status != UCS_OK) {
            fprintf(stderr, "[server] tag_send: %s\n", ucs_status_string(status));
            goto out;
        }
        printf("[server] sent: %s\n", sbuf);
    } else {
        status = tag_send(worker, ep, sbuf, sizeof(sbuf), TAG);
        if (status != UCS_OK) {
            fprintf(stderr, "[client] tag_send: %s\n", ucs_status_string(status));
            goto out;
        }
        printf("[client] sent: %s\n", sbuf);

        status = tag_recv(worker, rbuf, sizeof(rbuf), TAG, TAG_MASK);
        if (status != UCS_OK) {
            fprintf(stderr, "[client] tag_recv: %s\n", ucs_status_string(status));
            goto out;
        }
        printf("[client] received: %s\n", rbuf);
    }

    /* 5. 两次 TCP barrier：双方都收发完再关端点，端点关完再退出 */
    if (is_server) {
        if (recv_all(fd, &b, 1) != 0) {
            goto out;
        }
    } else {
        if (send_all(fd, &b, 1) != 0) {
            goto out;
        }
    }

    status = close_ep(worker, ep);
    ep     = NULL;
    if (status != UCS_OK) {
        fprintf(stderr, "[%s] ucp_ep_close_nbx: %s\n", name,
                ucs_status_string(status));
        goto out;
    }

    if (is_server) {
        if (send_all(fd, &b, 1) != 0) {
            goto out;
        }
    } else {
        if (recv_all(fd, &b, 1) != 0) {
            goto out;
        }
    }
    ret = 0;

out:
    if (ep != NULL) {
        close_ep(worker, ep);
    }
    close(fd);
    free(peer_addr);                       /* 对端地址是我们自己 malloc 的副本 */
    if (worker != NULL) {
        if (local_addr != NULL) {
            ucp_worker_release_address(worker, local_addr);
        }
        ucp_worker_destroy(worker);
    }
    if (context != NULL) {
        ucp_cleanup(context);
    }
    return ret;
}

int main(void)
{
    struct sockaddr_in sa;
    int                lfd, cfd, on = 1, rc, wstatus;
    pid_t              pid;

    lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        perror("socket");
        return 1;
    }
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    memset(&sa, 0, sizeof(sa));
    sa.sin_family      = AF_INET;
    sa.sin_port        = htons(OOB_PORT);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(lfd, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        perror("bind");
        return 1;
    }
    if (listen(lfd, 1) < 0) {
        perror("listen");
        return 1;
    }

    fflush(NULL);
    pid = fork();                  /* fork 发生在任何 UCX 初始化之前 */
    if (pid < 0) {
        perror("fork");
        return 1;
    }
    if (pid == 0) {                 /* 子进程 = client */
        close(lfd);
        cfd = connect_loopback(OOB_PORT);
        _exit(cfd < 0 ? 1 : run(0, cfd));
    }

    cfd = accept(lfd, NULL, NULL);  /* 父进程 = server */
    close(lfd);
    if (cfd < 0) {
        perror("accept");
        return 1;
    }
    rc = run(1, cfd);
    waitpid(pid, &wstatus, 0);

    printf("%s\n", (rc == 0) ? "UCP TAG DEMO OK" : "UCP TAG DEMO FAILED");
    return rc;
}
```

典型输出（顺序可能交错）：

```text
[server] worker address: 123 bytes
[client] worker address: 123 bytes
[server] peer address: 123 bytes
[client] peer address: 123 bytes
[client] sent: Hello from client pid 4242
[server] received: Hello from client pid 4242
  [recv cb] length=64 sender_tag=0x1337
[server] sent: Hello from server pid 4241
[client] received: Hello from server pid 4241
UCP TAG DEMO OK
```

### 6.3 逐步推演：每一步内部发生了什么

```mermaid
sequenceDiagram
    autonumber
    participant C as client 应用
    participant CU as client UCX
    participant S as server 应用
    participant SU as server UCX

    Note over C,S: fork 之前，谁都没有初始化 UCX
    C->>CU: ucp_config_read → ucp_init → ucp_worker_create
    S->>SU: ucp_config_read → ucp_init → ucp_worker_create
    C->>CU: ucp_worker_get_address
    S->>SU: ucp_worker_get_address
    C->>S: TCP 带外：交换 worker 地址
    C->>CU: ucp_ep_create(peer_addr)
    S->>SU: ucp_ep_create(peer_addr)
    S->>SU: ucp_tag_recv_nbx(64B, tag=0x1337)
    C->>CU: ucp_tag_send_nbx(64B, tag=0x1337)
    CU->>SU: eager：tag 头 + 64 字节数据
    SU->>S: recv_cb 触发，打印 "Hello from client"
    S->>SU: ucp_tag_send_nbx(64B, tag=0x1337)
    SU->>CU: eager：tag 头 + 64 字节数据
    CU->>C: recv_cb 触发，打印 "Hello from server"
    C->>S: TCP barrier
    C->>CU: ucp_ep_close_nbx
    S->>SU: ucp_ep_close_nbx
    C->>S: TCP barrier
    Note over C,S: ucp_worker_destroy → ucp_cleanup
```

| 步骤 | 应用代码 | UCX 内部 | 要点 |
|---|---|---|---|
| 1 | `ucp_config_read(NULL, NULL, &config)` | 解析环境变量 `UCX_*`、读 `{prefix}/etc/ucx/ucx.conf`、与默认值合并 | 之后可用 `ucp_config_print()` 打印、`ucp_config_modify()` 在代码里改 |
| 2 | `ucp_init(&params, config, &ctx)` | 按 `features` 决定需要的能力；探测本机传输；打开内存域；建立注册缓存 | **必须**声明 `UCP_FEATURE_TAG`；调试版会检查并报 "feature flags ... were not set for ucp_init()"，release 版不做检查 |
| 3 | `ucp_worker_create()` | 为每个设备打开 UCT 接口（`uct_iface_open`），建完成队列 / 共享内存段，初始化请求池与标签匹配队列 | 一个 worker 只能被一个线程使用（`UCS_THREAD_MODE_SINGLE`） |
| 4 | `ucp_worker_get_address()` | 把各接口的设备地址、能力位图、版本信息序列化 | 是一段二进制 blob，不是 IP 地址；该函数已 deprecated，新代码用 `ucp_worker_query()` |
| 5 | TCP 收发地址 | UCX 不参与 | 带外通道由应用负责 |
| 6 | `ucp_ep_create()` | wireup：解析对端地址 → 为每个角色选 lane → 创建 UCT 端点（QP / 共享内存映射 / socket） | 剩余握手在后续 progress 中完成 |
| 7 | server `ucp_tag_recv_nbx()` | 接收请求进入 expected 队列；返回请求指针（`UCS_INPROGRESS`） | `tag_mask = UINT64_MAX` 表示 64 位全匹配 |
| 8 | client `ucp_tag_send_nbx()` | 查协议表 → 64 字节选中 eager short / bcopy → `uct_ep_am_short/bcopy()` → 驱动下发 | 通常立即完成，返回 `NULL`，`send_cb` **不会**被调用 |
| 9 | 双方 `ucp_worker_progress()` | server 的接口收到 AM → 标签匹配 → 数据拷入 `rbuf` → 触发 `recv_cb` | 回调在 progress 上下文里执行 |
| 10 | server `ucp_tag_send_nbx()` | 同第 8 步 | |
| 11 | client `ucp_tag_recv_nbx()` + progress | 同第 9 步 | |
| 12 | `ucp_ep_close_nbx()` | flush 所有在途操作，拆除 lane，释放 QP / 共享内存映射 | 需要 progress 直到请求完成 |
| 13 | `ucp_worker_destroy()` → `ucp_cleanup()` | 关闭接口、注销内存、释放内存域 | 顺序不能反；`ucp_config_release()` 已在 `ucp_init()` 之后调用 |

### 6.4 观察 UCX 的内部行为

```bash
UCX_LOG_LEVEL=info UCX_PROTO_INFO=y ./ucx_tag_demo
```

- `UCX_LOG_LEVEL=info` 会打印 UCX 版本、解析到的 `UCX_*` 环境变量，以及每个端点的传输选择，形如 `ep_cfg[0]: tag(self/memory0 posix/memory tcp/eth0)` —— 括号里是这条端点用到的"传输 / 设备"。
- `UCX_PROTO_INFO=y` 会打印协议选择表：每个消息长度区间选了哪个协议、走哪条 lane。官方 FAQ 给出的 IB 机器上的例子：

```text
| mpi ep_cfg[3] | tagged message by ucp_tag_send*() from host memory           |
|       0..2007 | eager short                               | rc_mlx5/mlx5_0:1 |
|    2008..8246 | eager zero-copy copy-out                  | rc_mlx5/mlx5_0:1 |
|   8247..17297 | eager zero-copy copy-out                  | rc_mlx5/mlx5_0:1 |
| 17298..inf    | (?) rendezvous zero-copy read from remote | rc_mlx5/mlx5_0:1 |
```

读法：0–2007 字节直接 inline 发送；2008–17297 字节用 eager 零拷贝（发送端不拷贝，接收端从内部缓冲拷出）；17298 字节以上用 rendezvous，由接收端 RDMA READ。

### 6.5 变体：把消息放大到 16 MB

把 `MSG_LEN` 改成 `16 << 20`（并把 `sbuf` / `rbuf` 改成 `malloc` 的缓冲区），代码一行都不用改，但内部路径完全变了：

1. client 的 `ucp_tag_send_nbx()` 选中 rendezvous：先从注册缓存取 `sbuf` 的 rkey（首次会触发 `ibv_reg_mr()`），发 RTS，返回请求指针（不再是 `NULL`）。
2. server 收到 RTS；因为接收请求已经 post，直接匹配并发起 RDMA READ（`get_zcopy`）或回复 RTR 让对端 WRITE（`put_zcopy`）。
3. 数据直接落到 server 的 `rbuf`；server 发 ATS；client 的 `send_cb` 触发，发送完成。
4. `UCX_PROTO_INFO=y` 的输出里会出现 `rendezvous zero-copy read from remote` 之类的条目。

> **例子**：在这个变体里，如果 client 在 `send_cb` 触发之前就 `free(sbuf)` 或改写它，数据会错乱 —— 因为网卡正在直接读这块内存。这就是 `ucp_tag_send_nbx()` 文档里那句 "The user should not modify any part of the buffer ... until the operation completes" 的含义。

### 6.6 新手最容易犯的错

| 错误 | 后果 | 正确做法 |
|---|---|---|
| `ucp_init()` 没声明 `UCP_FEATURE_TAG` | 调试版报错；release 版行为未定义 | 按用到的 API 声明 `UCP_FEATURE_*` |
| 不调用 `ucp_worker_progress()` | 收发永远不完成 | 在等待循环和计算循环里调用 |
| 发送完成前修改 / 释放缓冲区 | 数据错乱（尤其 zcopy / rendezvous） | 等回调或 `ucp_request_check_status()` 返回 `UCS_OK` |
| 忘记 `ucp_request_free()` | 请求池耗尽、内存泄漏 | 每个非 NULL 请求都要释放 |
| 把错误指针当请求用 | 段错误 | 先 `UCS_PTR_IS_ERR()` 判断 |
| 在回调里调用 `ucp_worker_progress()` | 递归 / 未定义行为 | 回调里只置标志，不做阻塞操作 |
| 在 UCX 初始化之后 `fork()` | 子进程继承注册缓存与共享内存状态，可能卡死 | fork 之前不初始化，或子进程重新初始化 |

## 7. 性能瓶颈与优化方法

### 7.1 先建立基线

调优之前先知道"应该有多快"。经验参考值（量级，具体以实测为准）：

| 路径 | 小消息延迟量级 | 大消息带宽 |
|---|---|---|
| 同机共享内存 | 亚微秒 ~ 1 μs | 内存拷贝速度（10 GB/s 量级以上） |
| InfiniBand / RoCE | 1 ~ 3 μs | 线速的 85% ~ 95% |
| TCP | 10 ~ 30 μs | 受内核与交换机限制，通常远低于线速 |

用 `ucx_perftest` 测基线（`-c` 是绑核）：

```bash
# 服务端
ucx_perftest -c 0
# 客户端：延迟
ucx_perftest <server> -t tag_lat -c 1
# 客户端：带宽（可给多个消息大小）
ucx_perftest <server> -t tag_bw -c 1 -s 1k,4k,64k,1m,16m
```

> **例子**：100 Gb/s 链路的理论带宽是 12.5 GB/s。如果 `tag_bw` 在 16 MB 时只有 6 GB/s，先别急着调 UCX —— 用 `UCX_PROTO_INFO=y` 看走的是哪条 lane、哪个协议，再判断是协议问题、注册问题还是拓扑问题。

### 7.2 常见瓶颈清单

| 症状 | 常见根因 | 优化手段 |
|---|---|---|
| **小消息延迟高** | 走了 TCP 或共享内存而非 RDMA；没绑核、跨 NUMA；progress 不及时；回调里做重活 | `UCX_TLS=rc_x`（或 `rc`）；`taskset` / `-c` 绑核；轮询式 progress；回调只置标志 |
| **大消息带宽上不去** | 注册缓存未命中（每次换新缓冲区）；只用了一条 lane；网卡与 CPU / GPU 不亲和；PCIe 瓶颈 | 复用缓冲区；`ucp_mem_map()` 预注册并用 `UCP_OP_ATTR_FIELD_MEMH`；`UCX_MAX_RNDV_RAILS`；`UCX_NET_DEVICES` 选近端网卡；必要时 `UCX_IB_PCI_BW` 修正打分 |
| **GPU 传输慢** | 没走 GPUDirect（缺 peer-mem / dmabuf）；GPU 与 NIC 不亲和；退化成主机中转 | `ucx_info -d \| grep cuda` 确认；`UCX_IB_GPU_DIRECT_RDMA=y`；`UCX_GPU_NIC_ASSIGNMENT_MODE`（1.23+）；调 `UCX_RNDV_FRAG_SIZE` 优化流水线 |
| **偶发卡顿 / 尾延迟高** | 接收队列满导致 RNR 重传；bounce buffer 耗尽；流控窗口太小；RoCE 丢包 | `UCX_IB_RX_QUEUE_LEN`、`UCX_RC_FC_WND_SIZE`、`UCX_RC_RNR_RETRY_COUNT`；`UCX_RC_TX_NUM_GET_BYTES` 限流；网络侧配 PFC / ECN |
| **多线程扩展性差** | 多线程共用一个 worker；自旋锁竞争 | 每线程一个 worker；`UCX_USE_MT_MUTEX=y`；context 的 `mt_workers_shared` 按实际情况设置 |
| **大规模建连慢 / 内存暴涨** | RC 的 QP 数量是 O(N²)；注册内存过多；每个 worker 都打开所有设备 | `UCX_TLS=dc`；`UCX_NUM_EPS` / `UCX_NUM_PPN` 给出规模提示；减少 worker 数 |
| **TCP 路径慢** | 段大小、socket 缓冲区、端口范围 | `UCX_TCP_TX_SEG_SIZE` / `UCX_TCP_RX_SEG_SIZE`、`UCX_TCP_SNDBUF` / `UCX_TCP_RCVBUF`；条件允许就换 RDMA |

### 7.3 优化方法（按性价比排序）

1. **选对传输和设备**（收益最大）  
   `UCX_TLS` 决定协议族，`UCX_NET_DEVICES` 决定用哪块网卡。先用 `ucx_info -d` 看有什么，再决定排除什么。  
   > **例子**：一台机器有 4 块网卡但只有 2 块接了交换机，`UCX_NET_DEVICES=mlx5_0:1,mlx5_1:1` 避免 UCX 把未连接的网卡也纳入打分。

2. **绑核与 NUMA 亲和**  
   通信线程固定在网卡所在的 NUMA 节点上。  
   > **例子**：`numactl -N 0 --physcpubind=0-7 ./app` 配合 `UCX_NET_DEVICES=mlx5_0:1`（假设 mlx5_0 挂在 NUMA 0）。

3. **复用缓冲区 + 预注册**  
   内存注册是毫秒级操作，复用缓冲区让注册缓存命中；对反复使用的缓冲区用 `ucp_mem_map()` 显式注册。  
   > **例子**：训练循环里每步都 `malloc` 新张量 → 每步触发一次 `ibv_reg_mr()`；改成预分配一块大缓冲并 `ucp_mem_map()` 一次，rendezvous 的固定开销从毫秒降到微秒。

4. **及时、轻量的 progress**  
   进度调用要进计算循环，回调要短。  
   > **例子**：每处理完一个 batch 调用一次 `ucp_worker_progress()`，而不是只在通信函数里调用。

5. **减少消息数、重叠通信与计算**  
   消息有固定开销 $\alpha$，把 1000 条 4 KB 消息合并成 1 条 4 MB 消息通常更快；同时让传输与计算重叠。  
   > **例子**：梯度同步时先发一半参数、再算另一半，而不是全部算完再发。

6. **微调协议阈值（先测量）**  
   `UCX_RNDV_THRESH`、`UCX_ZCOPY_THRESH`、`UCX_RNDV_FRAG_SIZE`、`UCX_RNDV_SCHEME`。  
   > **例子**：如果应用的消息集中在 4 KB ~ 16 KB，`UCX_RNDV_THRESH=8k` 与 `auto` 可能差 20%，但这个结论只对这台机器、这组消息大小成立。

7. **线程模型**  
   每线程一个 worker；只有确实需要共享时才用多线程 worker。  
   > **例子**：8 个计算线程各建一个 worker，比 8 个线程抢一个 worker 的吞吐高得多。

### 7.4 诊断流程

```mermaid
flowchart TB
    S["性能不达标 / 卡住"] --> Q1{"ucx_info -d<br/>能看到预期的传输和设备吗？"}
    Q1 -- 否 --> F1["检查驱动、权限、容器设备映射<br/>UCX_TLS / UCX_NET_DEVICES 是否写错"]
    Q1 -- 是 --> Q2{"ucx_perftest 裸测<br/>达到硬件基线吗？"}
    Q2 -- 否 --> F2["传输层问题：UCX_LOG_LEVEL=info<br/>看实际选的传输；检查链路速率、RoCE 配置"]
    Q2 -- 是 --> Q3{"UCX_PROTO_INFO=y<br/>协议选择符合预期吗？"}
    Q3 -- 否 --> F3["调整阈值 / 传输组合"]
    Q3 -- 是 --> Q4{"应用层：缓冲区复用了吗？<br/>progress 及时吗？回调轻量吗？"}
    Q4 -- 否 --> F4["改代码：复用缓冲、预注册、<br/>循环内 progress、精简回调"]
    Q4 -- 是 --> F5["检查拓扑：绑核、NUMA、GPU-NIC 亲和<br/>用 ucx_perftest -c 绑核对比"]
```

> **例子**：某应用带宽只有基线的 40%。按流程走：`ucx_info -d` 正常 → `ucx_perftest` 正常 → `UCX_PROTO_INFO=y` 显示大消息走了 rendezvous → 检查发现应用每步都换新缓冲区，注册缓存每次未命中。改为复用缓冲区后恢复到基线的 90%。

## 8. 与相近技术的对比

### 8.1 一张表看清定位

| 技术 | 定位 | 核心语义 | 集合通信 | GPU 支持 | 与 UCX 的关系 | 例子 |
|---|---|---|---|---|---|---|
| **MPI**（Open MPI / MPICH） | 编程模型 + 通信库 | 消息传递、单边、集合、I/O | 有（算法丰富） | 通过底层传输 | UCX 可作为 MPI 的点对点传输层 | `mpirun -mca pml ucx ./app` |
| **libfabric**（OFI） | 通信框架（provider 模型） | tagged / msg / RMA / 原子 / 集合（取决于 provider） | 部分 provider 支持 | 部分 provider 支持 | 同层竞争者；也可互相集成 | MPICH 默认 `ch4:ofi`；Intel MPI 通过 libfabric 的 UCX provider 使用 UCX |
| **NCCL** | GPU 集合通信库 | AllReduce / AllGather / ReduceScatter / Broadcast 等 | 有（核心能力） | 深度优化（NVLink / P2P） | 互补；HPC-X 插件可用 UCX 做节点间通信 | `torch.distributed` 的 `nccl` 后端 |
| **Gloo** | 面向深度学习的集合通信库 | 集合操作为主 | 有 | 有（GPUDirect） | 无直接关系 | PyTorch 的 `gloo` 后端 |
| **NVSHMEM / OpenSHMEM** | PGAS 编程模型 | 对称内存上的单边操作、设备端发起 | 部分 | 强（设备端 API） | NVSHMEM 可选用 UCX 作传输 | `NVSHMEM_UCX_SUPPORT=1` |
| **libibverbs** | RDMA 驱动级 API | QP / CQ / MR / RDMA 原语 | 无 | 需自行处理 | UCX 的底层依赖之一 | `ibv_post_send()` |
| **UCC** | 集合通信库（UCF 项目） | 集合操作 | 有 | 有 | 建立在 UCX / libfabric 之上 | PyTorch 的 `ucc` 进程组 |

### 8.2 UCX 与 libfabric：最常被拿来比较的一对

两者都位于"编程模型"和"驱动"之间，都依赖 rdma-core，但设计哲学不同：

- **libfabric 是 provider 模型**：它定义一套 fabric 接口（端点类型、tagged / msg / RMA / 原子等能力），由各个 provider（verbs、psm3、efa、opx 等）实现。语义是否可用、性能如何，取决于 provider。
- **UCX 是"传输 + 协议"两层**：UCT 负责把硬件能力抽象成统一原语，UCP 在上面实现标签匹配、rendezvous、分片、多轨、内存类型处理 —— 这些是**框架自带**的，不依赖硬件是否提供。

> **例子**：一个 MPI 实现用 libfabric 时，tag 匹配和 rendezvous 逻辑要自己写（或者依赖 provider 提供 `FI_TAGGED`）；用 UCX 时这些已经在 UCP 里了，只需把 `MPI_Isend` 翻译成 `ucp_tag_send_nbx`。这就是 MPICH 同时提供 `ch4:ofi` 和 `ch4:ucx` 两种 netmod、Open MPI 同时提供 `mtl ofi` 和 `pml ucx` 的原因。

### 8.3 UCX 与 NCCL：不是替代关系

NCCL 是**集合通信库**，核心是把 AllReduce 这类集合操作在 NVLink / PCIe / 网络上做到极致；UCX 是**点对点框架**，不做集合算法。

> **例子**：一个 64 卡训练任务，节点内 8 卡用 NVLink 跑 NCCL；节点间可以通过 HPC-X 的 NCCL 插件把网络传输换成 UCX，从而复用 UCX 的多轨、GPUDirect 和协议选择。反过来，如果你的应用需要的是"把张量从 rank 3 发到 rank 7"这种点对点操作，NCCL 并不提供，而 UCX 正是为此而生。

### 8.4 UCX 与 libibverbs：抽象层级的差别

libibverbs 是驱动级 API：你要自己创建 QP、交换 QP 号、注册 MR、轮询 CQ、处理重传和 RNR。UCX 在它之上提供了协议、注册缓存、多轨，以及 verbs 没有的 TCP / 共享内存 / GPU 传输。

> **例子**：用 verbs 写"两个进程交换一条 16 MB 消息"，你需要手写 rendezvous：先发控制消息交换地址和 rkey，再发 RDMA READ 的 WQE，再轮询 CQ，再发完成通知。用 UCX 只需要一次 `ucp_tag_send_nbx()`。

### 8.5 怎么选

```mermaid
flowchart TB
    A["我要做的通信"] --> B{"主要是集合通信吗？"}
    B -- "是，且是 GPU 训练" --> C["NCCL<br/>节点间可叠加 UCX 插件"]
    B -- "是，且是通用 HPC" --> D["MPI 或 UCC<br/>底层用 UCX"]
    B -- 否 --> E{"需要 RDMA / GPU 感知 / 多网卡吗？"}
    E -- 是 --> F["UCX"]
    E -- 否 --> G{"只是普通 RPC？"}
    G -- 是 --> H["gRPC / ZeroMQ / socket"]
    G -- 否 --> I["libfabric 或 UCX 均可"]
```

> **例子**：自研分布式框架的通信层，要同时跑在 IB 集群、以太网集群和带 GPU 的机器上 → 选 UCX；只跑在 AWS EFA 上 → libfabric 更直接；只做单机多卡训练 → NCCL。

## 9. UCX 在 vLLM 与 vllm-ascend 中的应用

> 本章以工作区里的 vllm（分支 `feat/pd-sep-lwd-v0.30.0`）和 vllm-ascend 为例，说明 UCX 在一个真实推理系统里用在哪、为什么用、怎么用。事实来源是两仓源码、`vllm/docs/design/lwd_host_data_plane.md` 与 `lwd_pd_host.md`、`assets` 下的部署脚本，以及 `assets/vllm-ascend/smc_ucx分支-边云数据面传输层改造解析.md`（该文分析的是更早的 smc/ucx 分支，本章称它为"上一代"）。

### 9.1 背景：LWD 边云协同推理

**LWD（Layerwise Disaggregated）** 把一次推理拆到两类进程里：

- **边端（LwdEdge）**：薄壳，只做 embedding、unembed 和视觉塔；
- **云端（LwdCloud）**：全部 transformer 层和采样。

两端之间只有两条线：

| 平面 | 传什么 | 走什么 |
|---|---|---|
| 控制面 | 调度元数据（请求通知、hint、注册） | ZMQ ROUTER/DEALER，`vllm/v1/lwd_control` |
| 数据面 | 张量。UP（边→云）：一个 prefill batch 的 prompt embeddings，可带 mrope 位置 aux 帧；DOWN（云→边）：一个云端 step 的 final hidden states、top-k 和 accepted counts | `data_plane_comm: device` 时是 HCCL P2P；`host` 时是 UCX |

> **例子**：边端 host `76.76.26.194`、云端 host `76.76.26.195`，UP 块 256 MiB、DOWN 块 32 MiB。边端算完 embedding 后把 hidden states 经 UCX 发给云端，云端 prefill 完把结果经 UCX 发回，边端出 token。

### 9.2 为什么要换掉 HCCL：三个痛点

上一代的分析文档记录了改造前的形态：跨机张量直接用 HCCL —— 用 `dist.new_group` 把边卡和云卡组成一个跨机通信域，UP 通道用 `dist.isend` / `dist.irecv` 传 hidden states。三个痛点：

1. **绑定太死**：发一个张量必须先建跨机 HCCL 通信域，建域要 warmup、要求全量集合通信参与，链路与 HCCL 深度耦合，没有更换传输方案的接口。
2. **共享"户口"导致单点故障**：边云共用一套 rank 编号和 rendezvous，任意一侧重启，另一侧会卡死在 `init_process_group` 的 store barrier。
3. **拉远场景性能受限**：真实边云可能跨 500 公里、RTT 数毫秒，HCCL 不是为这类链路设计的。

> **例子**：痛点 2 的现象是"重启云端后，边端进程卡在启动阶段"。改成 host 数据面后，边云是两个独立的 torch world，没有跨世界的 barrier（见 9.4）。

### 9.3 为什么主攻 UCX：好处与代价

上一代分支先做了"可插拔数据面"，四种传输族可以切换：

| 传输族 | 本质 | 适合场景 |
|---|---|---|
| `smc` | Linux AF_SMC 套接字（SMC-R），让 TCP 语义的程序自动走 RoCE | 同城 / 低 RTT（上一代默认） |
| `tcp` | 普通 TCP | 排障对照、兜底 |
| `verbs` | 直接调 libibverbs 的 RC SEND，自管 QP、块池、WQE | 拉远高 RTT |
| `ucx` | 调 UCX 的 UCP tag 收发，seqno 编码进 tag，大帧自动走 rendezvous | 上一代的"当前主攻"；当前分支的唯一实现 |

**SMC 为什么不适合拉远**：SMC-R 受 RMBE 逐块确认窗口限制，实测 500 km / 5 ms RTT 下上限约 0.8 Gbps；同一链路上 verbs 的 `ib_send_bw` 约 9.4 Gbps。

**UCX 带来的好处**（都能在源码或设计文档里找到对应）：

1. **一套 API 适配多种网卡**：`UCX_TLS` 决定走 `rc_verbs`（hns）、`rc_mlx5`（mlx5）还是 `tcp` 兜底；裸 verbs 则要把 QP、重传、注册全写一遍。
2. **tag 匹配适合"多通道复用一条链路"**：LWD 把 seqno 直接当 UCP tag，接收侧预挂 wildcard 接收，一条 UCP 端点上跑多个通道。HCCL P2P 没有 tag，所以 device 数据面要自己维护 seqno 重排序缓冲。
3. **eager / rendezvous 自动切换**：小帧 inline，大帧零拷贝（RDMA READ / WRITE），不用自己写两套路径。
4. **注册缓存**：块池里的块第一次用时由 UCX rcache 注册并缓存，之后复用不再注册；长生命周期的块池正好吃到这个缓存。
5. **链路自愈能力**：keepalive（需 `UCP_ERR_HANDLING_MODE_PEER`）、断链自动重连、对端重启检测（session 指纹）都由核心库提供。
6. **去掉帧头和软件 CRC**：长度由 UCP 完成事件给出，tag 是 API 参数；RoCE 的 FCS/ICRC 加 RC 重传已经端到端覆盖，软件 CRC 只能诊断库自己的 staging 拷贝。
7. **设备无关**：传输核心不 import torch，GPU / CPU 边侧可以复用同一套核心，NPU 侧只做 D2H / H2D 与装配。

**代价与局限**：

- 上一代分支里 UCX 形态**不支持 NDR**（NPU 设备内存直连），启动时直接报错并提示改用 verbs。
- 依赖外部 libucp（目标 UCX 1.22）：缺库时引擎会在 605 秒握手超时后才失败，所以部署脚本加了启动预检。
- 当前分支**没有对端重启恢复**：`on_peer_restart` 未接、seqno 不重置，对端重启意味着整套部署重启。
- 当前分支文档里**没有 UCX 相对 SMC / verbs 的性能对比数字**。上面的 0.8 / 9.4 Gbps 是 SMC-R 与 verbs 的对比，不能算作 UCX 的收益。

> **例子**：好处 4 的体现 —— `LwdUcxBlock` 就是一段 `bytearray`，源码注释写明"UCP rcache 在首次使用时注册并缓存"；块池在链路建立时一次性分配、跨链路复用，不会反复注册。

> **例子**：好处 5 的体现 —— 端点以 `UCP_ERR_HANDLING_MODE_PEER` 创建，因为 UCX 只在这个模式下检查心跳。代码注释里的真机观察是：NONE 模式下云端重启后，旧端点会在在途 send 上挂约 60 秒。

### 9.4 网络拓扑：使用前后的变化

变化分三层。

**第一层：数据面从"共享 HCCL world"变成"两个独立 world + host RoCE"**

| 方面 | `device`（默认，改造前） | `host`（改造后） |
|---|---|---|
| 数据路径 | 一个 HCCL world 内的 P2P | UCX / UHC1 over RoCE |
| rank 模型 | 拓扑给出的全局 rank | 没有 rank，端点由身份推导 |
| 建组 | `initialize_model_parallel` 从拓扑建组 | 跳过，各实例建原生 TP/DP 组 |
| 云侧监听 | 隐含在 HCCL world 里 | 每个 cloud DP 一个 `data_port` |
| 尺寸约束 | HCCL P2P 要求两端 buffer 匹配 | 块大小来自拓扑，握手时逐链路校验 |
| 无设备机器 | 只能 NPU | 边 / 云 host 进程可以没有 NPU |

**第二层：host 数据面内部，从"四族可插拔 + 帧协议"变成"单一 UCX + UHC1"**

| 方面 | 上一代（smc/ucx 分支） | 当前分支 |
|---|---|---|
| 传输 | `smc` / `tcp` / `verbs` / `ucx` 可切换 | 只有 UCX |
| 端口 | smc/tcp 用 `port_base`、`port_base+1`；verbs/ucx 用 `port_base+2`、`port_base+3` 做数据面，另开小 TCP 握手 | 一个 `data_port`：先 TCP 握手，再在同一对进程间走 UCP |
| 帧格式 | LWD2：magic + seqno + 长度 + aux 长度 + CRC（36 字节头） | UHC1：无帧头、无软件 CRC，seqno 就是 UCP tag |
| 配置 | 环境变量 `VLLM_ASCEND_LWD_*` | 只有拓扑 YAML |

**第三层：进程拓扑，in_process 与 sidecar**

```mermaid
flowchart TB
    subgraph H1["一台主机"]
        direction TB
        subgraph IP["in_process（默认）"]
            E1["engine 进程<br/>内含 LwdUcxChannel 与 LwdUcxListener"]
        end
        subgraph SC["sidecar"]
            E2["engine 进程"] <-->|"ctl unix socket + memfd 共享内存<br/>SPSC 命令环 / 完成环 + pipe 唤醒"| D["ucx_daemon 进程<br/>持有全部 channel 与 listener"]
        end
    end
```

> **例子**：两种模式在线路上都是 UHC1，对端分辨不出来；但一条链路两端必须用同一种模式，混用会在启动时直接报错。sidecar 的好处是 listener 和所有 UCX 资源集中在一个进程里；代价是需要 `memfd_create` 和可写的 `/tmp`，并且多一跳共享内存。

**当前部署的实际拓扑**（`assets/c_home/bash/pds/30rc_1124/` 下各目录）：

| 项 | 值 |
|---|---|
| 边端 host | `76.76.26.194`、`76.76.26.120`、`17` |
| 云端 host | `76.76.26.195`（P + D）、`18`、`231` |
| 边端网卡 | `rocep67s0f0:1`（IB 设备）+ `enp67s0f0np0`（对应 netdev）；120 用 `rocep131s0f0` |
| GID 索引 | 195 用 5，120 用 0（各自的本地配置） |
| 端口 | 控制面 6100 / 6101；UCX `data_port` 7200 / 7201；PD 协调 8100 / 8101；Mooncake KV 14579 / 14580 |
| 块大小 | UP 256 MiB、DOWN 32 MiB |
| 链路数 | 每条 DP 连接 2 条 UHC1 链路（UP、DOWN）；1 边 × 2 云时边端有 4 个 IO |

```mermaid
flowchart LR
    subgraph E["边端 76.76.26.194（独立 torch world，TP=1）"]
        EU["endpoint rank<br/>dp_rank=0, tp_rank=0"]
    end
    subgraph C["云端 76.76.26.195（独立 torch world，可 TP>1）"]
        CL["LwdUcxListener<br/>data_port 7200"]
        CU["endpoint rank<br/>dp_rank=0, tp_rank=0"]
    end
    EU -- "UP：connect + send（seqno = tag）" --> CL
    CL --> CU
    CU -- "DOWN：共享 listener" --> CL
    CL -- "recv" --> EU
```

> **例子**：边端从不监听（拓扑里没有 `data_port`），两条链路都由边端主动连出；云端每个 DP 只建一个 listener，用握手 token 把进来的连接路由到对应 channel。所以多边共享一个云 DP、一边连多云，都是同一套结构。

### 9.5 整体架构

```mermaid
flowchart TB
    subgraph APP["LWD 引擎层"]
        EW["边端 worker<br/>embedding → UP 发送"]
        CW["云端 worker<br/>prefill → DOWN 发送"]
    end

    subgraph NPU["NPU 装配层 vllm_ascend/distributed/lwd_data_plane/host"]
        Q["LwdHostTransferQueue<br/>只换执行层，顺序由 wire tag 保证"]
        IO["LwdNpuUcxChannelIo<br/>D2H / H2D、发送线程、future 绑定"]
        BP["ucx_block_policy<br/>块大小推导与 12 GiB 预算"]
        CH["lwd_host_channels<br/>listener、token、角色、warmup"]
    end

    subgraph CORE["设备无关传输核心 vllm/v1/lwd_comm/data_comm（不 import torch）"]
        PORT["ucx_port<br/>embedded / daemon 双模式"]
        CHAN["ucx_channel<br/>UHC1：握手、tag 收发、重连"]
        LINK["ucx_link<br/>UCP 端点生命周期、keepalive"]
        POOL["ucx_pool<br/>预注册块池"]
        UCP["ucx_ucp<br/>libucp ctypes 绑定"]
        DAEMON["ucx_daemon + ucx_shm<br/>sidecar 守护进程与共享内存环"]
    end

    LIB["libucp.so.0（UCX 1.22）"]
    NIC["RoCE 网卡（rc_verbs / rc_mlx5 / tcp 兜底）"]

    EW --> Q
    CW --> Q
    Q --> IO
    BP --> CH
    CH --> PORT
    IO --> PORT
    PORT --> CHAN
    CHAN --> LINK
    CHAN --> POOL
    LINK --> UCP
    UCP --> LIB
    LIB --> NIC
    PORT -.-> DAEMON
```

| 层 | 位置 | 职责 | 关键点 |
|---|---|---|---|
| 引擎 | `vllm/v1/lwd_control/**` | 决定"什么时候发哪一帧" | 只发调度元数据，张量一律走数据面 |
| NPU 装配 | `vllm_ascend/.../lwd_data_plane/host/` | D2H / H2D、每请求 pinned 缓冲、解扰、`LwdTransferFuture` | 只通过 `LwdUcxTransportPort` 接口面对传输，embedded 与 daemon 可互换 |
| 传输核心 | `vllm/v1/lwd_comm/data_comm/` | UHC1 协议、tag 收发、块池、握手、重连 | 不依赖 torch / NPU |
| 绑定 | `ucx_ucp.py` | `ctypes.CDLL("libucp.so.0")`，绑定二十多个 UCP 函数 | 只用 `memh_pack` 系列、`_nbx` 系列、`ucp_worker_query` |

核心实际调用的 UCP 接口：`ucp_config_read` / `modify` / `release`、`ucp_init_version`、`ucp_worker_create` / `query` / `progress` / `destroy`、`ucp_ep_create` / `close_nbx`、`ucp_tag_send_nbx`、`ucp_tag_recv_nbx`、`ucp_request_free` / `cancel`。RMA 一组（`ucp_mem_map`、`ucp_memh_pack`、`ucp_ep_rkey_unpack`、`ucp_put_nbx` 等）只在 put 大帧路径开启时用，LWD 里关闭。

绑定层的注释称，`ucp_mem_pack` / `ucp_mem_destroy` 和 `_nb` 系列（含 `ucp_worker_get_address`）在 1.22 之前已被上游移除，所以只用新接口。按工作区的 UCX 源码树（1.25.0 开发版）核对：`ucp_mem_pack` / `ucp_mem_destroy` 确实已不存在，但 `ucp_tag_send_nb` 和 `ucp_worker_get_address` 仍有定义（`tag_send.c`、`ucp_worker.c`）。两者不一致，以实际链接的 libucp 为准。

**tag 与接收**：

- tag = seqno；无 seqno 的帧用 `1 << 60`；范围 `[0, 2^61)`，高位留给 put 路径的 doorbell / ACK。
- 接收侧在块池上预挂 masked 接收（put 关闭时 mask = 0，即通配）；同一个 tag 可以预挂多次，每次到达消耗一个。
- 先于预投到达的帧按 tag 停进 early 存储（FIFO，上限 4096），预投时再兑现。
- 接收侧仍经内部块中转一次：`recv` 交付 bytes，`recv_into` 拷进调用方缓冲。

> **例子**：这就是第 3.5 节讲的 expected / unexpected 两条队列，vLLM 把它做成了"队列式预挂 + early 停放"。

### 9.6 时序

**启动与握手**

```mermaid
sequenceDiagram
    autonumber
    participant C as 云端 endpoint 进程
    participant L as LwdUcxListener（data_port）
    participant E as 边端 endpoint 进程

    Note over C: 云端先启动，不等待边端
    C->>L: 绑定 data_port，注册各 channel 的 token，开始 accept
    E->>E: ucp_worker_query 取自己的 worker address
    E->>L: TCP 连接 + UHC1 握手头（magic, max_msg, session, token, n_slots, put_thresh）+ worker address
    L->>L: 按 token 路由到对应 channel，校验块大小
    L->>E: 云端自己的握手头 + worker address，关闭 TCP
    E->>E: ucp_ep_create(peer_addr)，wireup
    Note over E: wait_ready（握手超时 600 s + 5 s）
    Note over E,C: 数据面就绪；控制面 ZMQ 握手独立进行
```

要点：

- 控制面握手（ZMQ 的 `LwdLinkHello` / `LwdLinkAccept`）与数据面建链**相互独立**；数据面端点不通过控制面交换，两端读同一份拓扑。
- 握手 token = `blake2b-8("edge_id:cloud_id:dp_idx:channel:1")`，身份不对的连接会被 listener 的 token 路由拒绝。
- 预热不对称：云端先起、只报 listener bound，异步接纳边端；只有边端对每条本地链路 `wait_ready`。
- 启动期 fail-fast：拓扑校验、缺 `data_port`、帧大于块、内存预算超限、握手超时。

**一次请求（P/D 分离场景）**

```mermaid
sequenceDiagram
    autonumber
    participant F as 边端 frontend
    participant E as 边端 engine
    participant X as PD Proxy
    participant P as 云端 P
    participant D as 云端 D

    F->>E: 原始请求
    E->>X: 不可变信封（不含原始 prompt）
    X->>P: 注册，指定 target_dp
    P->>P: 预留并 pin 前缀快照 H
    P->>E: BIND（connection, H, P_end, I, R）
    E->>P: 认领同一快照，UP 上传 H 至 P_end 区间
    P-->>X: Mooncake 导出元数据
    X->>D: 注册同一信封 + handoff + target_dp
    D->>E: BIND（标识 P 的绑定 / 导出）
    par 导入 KV
        P-->>D: Mooncake 传输 KV cache
    and 上传 tail
        E->>D: 独立 tail（R 至 N 区间）
    end
    D->>D: 接纳 tail 与已有 decode
    D->>E: 物理帧 + 已提交 token 区间 + digest
    E->>F: 校验后的 token IDs
```

其中走 UCX 的是三段：边 → P 的 `[H, P_end)`、边 → D 的 tail、D → 边的 DOWN 帧；P → D 的 KV cache 走 Mooncake。

**一帧 UP 帧在传输层的时序**

```mermaid
sequenceDiagram
    autonumber
    participant ES as 边端发送线程
    participant POOL as 发送块池
    participant CH as LwdUcxChannel
    participant IO as 云端 IO 线程
    participant NPU as 云端 NPU

    ES->>POOL: acquire_staging()
    ES->>POOL: 一次 D2H 拷贝写入块
    ES->>CH: send(tag = seqno, addr, len)
    CH->>CH: ucp_tag_send_nbx（eager 或 rendezvous 由 UCX 选）
    CH->>IO: 预挂的接收完成（IO 线程回调）
    IO->>NPU: 异步 H2D → 解扰 → 记录 NPU event
    IO->>POOL: 归还接收块
    Note over ES,CH: 发送完成回调 → 归还发送块；池深度 = 在途上限 = 反压
```

> **例子**：rendezvous 下 UCX 会持有源缓冲直到对端落地，所以 vLLM 给 `send` 传了 `ref=stg` 保活，发送完成回调里才 `release_staging`。这与第 6.5 节"发送完成前不能动缓冲区"是同一条规则。

### 9.7 关键配置与部署要点

**拓扑 YAML（唯一配置来源，没有环境变量覆盖）**

| 字段 | 默认 | 含义 |
|---|---|---|
| `deployment.data_plane_comm` | `device` | `host` 选用 UCX / UHC1 |
| `deployment.data_plane_host.up_buffer_size` | 省略则按模型推导，32 MiB 向上对齐、128 MiB 下限 | UP 块大小（MiB）；PD 场景必须显式给出（示例用 256） |
| `…down_buffer_size` | `32` | DOWN 块大小（MiB） |
| `…deployment` | `in_process` | `in_process` / `sidecar`，两端必须一致 |
| `dp[].data_port` | — | 仅云端需要；边端不能有 |
| `qos.data_plane.traffic_class` / `sl` | 不设则用 UCX 默认（RoCEv2 为 106 / 0） | 注入 UCT 的 `IB_TRAFFIC_CLASS` / `IB_SL`，并设置握手 socket 的 `IP_TOS` |
| `qos.ctrl_plane.dscp` | 不设 | 控制面 ZMQ socket 的 TOS |

**部署脚本里实测的 UCX 调优**（`assets/c_home/profiling/launch/sidecar/env.sh`）

| 变量 | 值 | 说明 |
|---|---|---|
| `UCX_TLS` | `rc_verbs,tcp,self` | RoCE 走 `rc_verbs`，`tcp` 用于握手 / 引导，`self` 用于同机 |
| `UCX_NET_DEVICES` | `rocep67s0f0:1,enp67s0f0np0` | IB 设备 + 对应 netdev |
| `UCX_IB_GID_INDEX` | `5`（120 上为 `0`） | RoCE 的 GID 索引 |
| `UCX_IB_MTU` | `1024` | 链路 MTU |
| `UCX_RNDV_THRESH` | `512` | 512 字节以上就走 rendezvous |
| `UCX_RNDV_SCHEME` | `put_zcopy` | 发送端 RDMA WRITE 推送 |
| `UCX_PROTO_ENABLE` | `n` | 关闭协议 v2，用 v1 协议 + 显式阈值 |
| `UCX_IB_NUM_PATHS`、`UCX_MAX_RNDV_LANES` | `unset` | 关闭多路径 / 多 lane |
| `UCX_KEEPALIVE_INTERVAL` | 建议 `5` | 代码注释建议值，配合 `PEER` 错误模式 |
| `LWD_UCX_LIB_DIR` | `$CODEBASE_DIR/ucx/lib` | 前插到 `LD_LIBRARY_PATH`（仅脚本使用，Python 代码不读） |

> **例子**：这组参数是第 7.3 节"微调协议阈值（先测量）"的真实案例：关闭协议 v2、把 rendezvous 阈值压到 512 字节并固定 `put_zcopy`，等于让几乎所有帧都走"发送端 RDMA WRITE 直写对端"的零拷贝路径；`unset` 多路径 / 多 lane 则是放弃多轨，换取行为确定。

**前置条件与自检**

- 两端 UCX 版本一致（目标 1.22.0），`libucp.so.0` 可加载。脚本用 `lwd_require_ucx_runtime` 预检，缺库直接退出（exit 3）；否则引擎会在 605 秒握手超时后才失败，报错还具有误导性。
- sidecar 模式需要 Linux `memfd_create` 和可写的 `/tmp`。
- 两端必须用同一份拓扑文件（启动时校验 digest）。
- 每 rank 主机内存预算 12 GiB：`连接数 × 4 × (up + down)` 超出即启动失败。1 边 × 2 云时边端为 `2 × 4 × (256 + 32) = 2304 MiB`。

### 9.8 NIXL：间接使用 UCX

除 host 数据面外，vLLM 的 KV 传输、KV offload、EC 传输走 NIXL，而 NIXL 的默认后端是 UCX：

| 位置 | 默认 |
|---|---|
| `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py` | NixlConnector 的 `backends` 默认 `["UCX"]` |
| `vllm/v1/kv_offload/tiering/p2p/data/nixl.py` | 默认 `["UCX"]` |
| `vllm/v1/kv_offload/tiering/kvcr/manager.py` | `local_dram_backend` / `remote_fw_dram_backend` 默认 `"UCX"` |
| `vllm/distributed/ec_transfer/ec_connector/cpu/data/nixl.py` | `register_memory(..., backends=["UCX"])` |
| `vllm/tools/install_nixl_from_source_ubuntu.py` | 从源码编译 UCX 并打进 NIXL wheel |

> **例子**：TP/PP/DP 的集合通信不用 UCX（NVIDIA 上是 NCCL，昇腾上是 HCCL）。在 `assets` 的昇腾 P/D 部署里，KV cache 走 Mooncake，hidden states 走 UCX。

### 9.9 本章用到的 UCX 知识点对照

| UCX 概念 | 在 vLLM 里的体现 |
|---|---|
| 标签匹配（3.1、3.5） | seqno 就是 UCP tag；预挂 wildcard 接收；early 停放 |
| eager / rendezvous（3.3） | 小帧 inline，大帧零拷贝；`UCX_RNDV_SCHEME=put_zcopy` 固定为发送端推送 |
| 内存注册与注册缓存（3.4） | 块池的块首次使用时由 rcache 注册并缓存 |
| wireup 与握手（4.5） | `data_port` 上 TCP 交换 UHC1 握手头和 worker address，随后 `ucp_ep_create` |
| 进度模型（3.6） | 一个库 IO 线程驱动完成回调；用户回调不能阻塞 |
| 错误处理（10.4） | 端点以 `UCP_ERR_HANDLING_MODE_PEER` 创建以启用 keepalive；断链变成 channel error，请求失败而不是挂死 |
| 多轨（3.7） | 部署里显式 `unset`，不用 |
| QoS（5.2） | `qos.data_plane` 注入 `IB_TRAFFIC_CLASS` / `IB_SL` |

## 10. 生产环境常见问题

### 10.1 环境与部署

| 症状 | 常见根因 | 排查 | 处理 |
|---|---|---|---|
| 容器里没有共享内存传输 | 缺少 ptrace 权限 / `/dev/shm` 太小 | `ucx_info -d` 看 sm 相关传输是否出现 | `docker run --cap-add CAP_SYS_PTRACE --shm-size=8g`；多容器共享内存加 `--ipc host` |
| 容器里 RDMA 不可用 | 没映射设备 / memlock 太小 | `ucx_info -d` 看 ib 传输；`ulimit -l` | `--device=/dev/infiniband/rdma_cm --device=/dev/infiniband/uverbsX`；`ulimit -l` 至少 128 MB，工作集大时更高 |
| RoCE 报 unreachable / 连不上 | GID 索引选错；路由识别错误 | `show_gids`；`UCX_LOG_LEVEL=debug` | 设置 `UCX_IB_GID_INDEX`；必要时 `UCX_IB_ROCE_REACHABILITY_MODE=kernel`（用内核路由）或 `all`（跳过检查） |
| 环境变量不生效 | 拼写错误 / 被配置文件覆盖 | `UCX_LOG_LEVEL=info` 会打印解析到的 `UCX_*` 变量 | 修正拼写；注意环境变量优先于 `{prefix}/etc/ucx/ucx.conf` |
| 静态链接失败 | 传输模块需要单独列出 | `pkg-config --list-all \| grep ucx` | `pkg-config --cflags --libs --static ucx-ib ucx-cma ucx` |

### 10.2 GPU

| 症状 | 常见根因 | 排查 | 处理 |
|---|---|---|---|
| 传显存时段错误 | UCX 没识别出显存，当主机内存访问了 | `ucx_info -d \| grep cuda`（或 rocm） | 显式设置 `UCX_TLS=rc,cuda`（或 `dc,rocm`）；确认 CUDA / ROCm 库路径正确 |
| 偶发段错误 | 内存类型缓存误判 | 加上 `UCX_MEMTYPE_CACHE=n` 是否消失 | 关闭缓存（有性能代价），并上报 bug |
| "provided PTX was compiled with an unsupported toolchain" | 应用里的 CUDA 二进制比已安装的 CUDA 新 | `nvidia-smi`；检查 CUDA 版本 | 升级 CUDA，或用合适的 `-arch` 重新编译 |
| GPUDirect 不生效 | 缺少 peer memory 驱动或 dmabuf 支持 | `UCX_LOG_LEVEL=debug` 看注册方式 | UCX ≥ 1.14 + 内核 ≥ 5.12 + CUDA ≥ 11.7（`-m=kernel-open`）可走 dmabuf；否则加载 nvidia-peermem |
| GPU 传输反而比主机内存慢 | GPU 与 NIC 不在同一 NUMA / PCIe 交换机 | `nvidia-smi topo -m` | 用 `UCX_NET_DEVICES` 选近端网卡；1.23+ 用 `UCX_GPU_NIC_ASSIGNMENT_MODE` |

### 10.3 挂死与数据问题

| 症状 | 常见根因 | 排查 | 处理 |
|---|---|---|---|
| 程序卡住不动 | 长时间不调用 progress，rendezvous 握手无人处理 | `gdb` 看线程栈是否停在计算循环 | 在计算循环里定期调用 `ucp_worker_progress()`；或由上层库起进度线程 |
| 卡在 `pthread_rwlock_rdlock`（`ucs_rcache_get` 内） | glibc 2.25–2.29 的已知 bug | `ldd --version` | 换用发行版自带的 glibc，或升级到 2.29 以上 |
| Open MPI 下数据损坏 | `btl/uct` 组件与 UCM 的 malloc hook 冲突 | 是否同时启用了 btl/uct 和 pml/ucx | 编译时 `--enable-mca-no-build=btl-uct`，或运行时 `-mca btl ^uct` |
| 使用 UCX 1.8.0 时 TCP + 共享内存数据损坏 | 1.8.0 的已知 bug | `ucx_info -v` | 升级到 1.9.0 以上 |
| `fork()` 后子进程异常 | 子进程继承了注册缓存与共享内存状态 | 是否在 UCX 初始化之后 fork | 在 fork 之前不要初始化 UCX；子进程里重新 `ucp_init()` |

### 10.4 资源与规模

| 症状 | 常见根因 | 排查 | 处理 |
|---|---|---|---|
| `ibv_reg_mr` 失败 / ENOMEM | memlock 上限；注册内存过多 | `ulimit -l`；统计注册量 | 提高 `ulimit -l`；复用缓冲区；及时 `ucp_mem_unmap()` |
| 大规模下建连慢、内存暴涨 | RC 传输的 QP 数量是 O(N²) | `UCX_LOG_LEVEL=info` 看选中的传输 | 用 DC（`UCX_TLS=dc`）；用 `estimated_num_eps` / `UCX_NUM_EPS` 告诉 UCX 规模 |
| 端点报 `UCS_ERR_ENDPOINT_TIMEOUT` / `UCS_ERR_CONNECTION_RESET` | 对端崩溃、网络中断、链路故障 | 查对端日志；`ibstat` 看端口状态 | 注册 `ucp_ep_params_t.err_handler` 做重连；1.22+ 起用容错恢复特性 |
| 性能突然抖动 | 端口降速、RoCE 丢包（缺 PFC / ECN）、慢节点 | 交换机计数；`UCX_LOG_LEVEL=debug` | 修网络配置；`UCX_IB_AR_ENABLE=try` 启用自适应路由；`UCX_IB_SL` / `UCX_IB_TRAFFIC_CLASS` 做 QoS |

> **例子**：某集群上 MPI 程序偶发卡死，排查发现是应用在每个时间步里做了 2 秒纯计算且不调用任何 MPI 函数；rendezvous 的 RTS 到达后没人处理。解决：在计算循环里每几百微秒调用一次 `MPI_Testall()`（它会触发 UCX progress），或让 MPI 实现启用进度线程。

## 11. 推荐学习资料关键词

### 11.1 官方资源

| 资源 | 地址 | 用途 |
|---|---|---|
| 用户文档（Sphinx） | https://openucx.readthedocs.io/en/master/ | FAQ、Running、Features、Glossary |
| API 参考（Doxygen） | https://openucx.github.io/ucx/api/latest/html/ | 查函数签名、参数、错误码 |
| 源码仓库 | https://github.com/openucx/ucx | `examples/`、`src/tools/perf`、`src/tools/info`、`test/gtest` |
| 发布说明 | https://github.com/openucx/ucx/releases | 版本差异、已知问题 |
| 项目官网 | http://www.openucx.org/ | 历年 SC BoF 与教程幻灯片 |
| 邮件列表 | https://elist.ornl.gov/mailman/listinfo/ucx-group | 提问、跟踪开发动态 |

### 11.2 论文与教程

- Pavel Shamis 等，**"UCX: An Open Source Framework for HPC Network APIs and Beyond"**，IEEE 23rd Annual Symposium on High-Performance Interconnects（HOTI 2015），pp. 40–43，DOI 10.1109/HOTI.2015.7312665。UCX 的奠基论文，引用 UCX 时应引这一篇。
- Jaemin Choi 等，**"Accelerating Communication for Parallel Programming Models on GPU Systems"**，arXiv:2102.12416。UCX 在 GPU 上的应用（Charm++ / AMPI）。
- Howard Pritchard，**"UCX in a nutshell and comparison to libfabric"**，LA-UR-15-27176（OSTI 1215802）。理解 UCX 与 libfabric 的定位差异。
- **HOTI 2017 教程** "Designing and Developing Performance Portable Network Codes"（PDF 在 openucx.org）。
- **Hot Interconnects 2022 UCX Tutorial**：https://github.com/ssbandjl/ucx-tutorial-hot-interconnects

### 11.3 搜索关键词

**入门**：`UCX UCP UCT UCS UCM 区别`、`ucp_tag_send_nbx example`、`ucx_info -d 输出解读`、`ucx_perftest 使用`、`OpenMPI pml ucx`、`MPICH ch4:ucx`

**原理**：`UCX rendezvous RTS ATS RTR`、`UCX eager bcopy zcopy threshold`、`UCX registration cache rcache`、`UCX UCM memory hooks bistro`、`UCX wireup lane selection`、`UCX protocol v2 cost model`、`UCX multi-rail`、`UCX tag matching unexpected queue`

**硬件基础（前置知识）**：`InfiniBand RC DC UD QP 区别`、`RDMA READ WRITE rkey lkey`、`RoCE GID index`、`GPUDirect RDMA`、`CUDA IPC`、`CMA process_vm_readv`、`XPMEM`

**GPU 专题**：`UCX cuda_ipc`、`dmabuf memory registration`、`UCX pipeline rendezvous CUDA`、`UCX_GPU_NIC_ASSIGNMENT_MODE`

**源码定位**：`src/ucp/proto`（协议选择）、`src/ucp/wireup`（建连与 lane）、`src/ucp/rndv`（会合协议）、`src/ucp/tag`（标签匹配）、`src/uct/ib/mlx5`（Mellanox 加速路径）、`test/gtest/ucp`（单元测试）

### 11.4 三步动手路线

1. **看环境**：编译安装 UCX，运行 `ucx_info -d`（有哪些传输和设备）、`ucx_info -c`（所有参数及默认值）、`ucx_info -v`（版本与构建配置）。目标是能解释每一行输出。
2. **跑示例**：编译 `examples/ucp_hello_world.c`，分别加上 `UCX_LOG_LEVEL=info` 和 `UCX_PROTO_INFO=y` 运行；再把消息改成 16 MB，观察协议从 eager 切到 rendezvous。
3. **测性能**：用 `ucx_perftest` 测 `tag_lat` 和 `tag_bw`，画出"消息大小 → 延迟 / 带宽"曲线；改变 `UCX_TLS`、绑核（`-c`）、消息大小，找出拐点，并与 3.8 节的公式对照。

> **例子**：完成第 3 步后你会亲眼看到：消息小于约 8 KB 时带宽远低于线速（固定开销主导），超过之后逐渐逼近线速 —— 这正是 $T(n) = \alpha + \beta n$ 的形状。

---

## 附录 A. 术语速查

| 术语 | 全称 / 含义 | 一句话 |
|---|---|---|
| AM | Active Message | 消息到达时触发接收方回调 |
| AMO | Atomic Memory Operation | 远程原子操作 |
| ATS | Ack To Send | rendezvous 中接收方收到数据后发给发送方的确认 |
| bcopy | Buffered Copy | 先拷入弹跳缓冲区再发送 |
| BTL / PML | Byte Transfer Layer / Point-to-Point Messaging Layer | Open MPI 的传输层 / 点对点消息层 |
| CM | Connection Manager | 连接管理（rdmacm、socket CM） |
| CMA | Cross Memory Attach | Linux 内核的跨进程内存访问（`process_vm_readv`） |
| CQ / CQE | Completion Queue / Entry | 完成队列 / 队列项 |
| DC | Dynamically Connected | Mellanox / NVIDIA 的动态连接传输，资源随通信按需建立 |
| EP | Endpoint | 端点 |
| GDR | GPUDirect RDMA | 网卡直接读写显存 |
| HWTM | Hardware Tag Matching | 硬件标签匹配 |
| iface | Interface | UCT 接口：一个打开的设备 |
| IPC | Inter-Process Communication | 进程间通信（CUDA IPC 指 GPU 显存共享） |
| KNEM / XPMEM | 跨进程零拷贝内核模块 | 同机大消息零拷贝 |
| lane | 通道 | UCP 端点里承担某个角色的 UCT 端点 |
| MD | Memory Domain | 内存域：一块设备或内存的注册 / 分配能力 |
| memh | Memory Handle | 已注册内存的句柄 |
| QP | Queue Pair | 队列对：IB / RoCE 的收发队列 |
| rcache | Registration Cache | 内存注册缓存 |
| RDMA | Remote Direct Memory Access | 远程直接内存访问 |
| rkey / lkey | Remote / Local Key | 远端 / 本地访问密钥 |
| RMA | Remote Memory Access | 单边访问（PUT / GET） |
| RNDV | Rendezvous | 会合协议：大消息先握手再传输 |
| RoCE | RDMA over Converged Ethernet | 以太网上的 RDMA |
| RTS / RTR | Ready To Send / Ready To Receive | rendezvous 的控制消息 |
| SRQ | Shared Receive Queue | 共享接收队列 |
| TL / TLS | Transport Layer / Transport Layers | 传输层 / 传输层集合（`UCX_TLS`） |
| UD | Unreliable Datagram | 不可靠数据报传输，常用于建连引导 |
| zcopy | Zero Copy | 零拷贝 |
