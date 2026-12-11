# MTP 原理与实现 · 读图指南

配套文件：`MTP原理与实现.drawio`（15 页）。
主题：**MTP 是什么、vLLM 源码里怎么实现、怎么配 / 怎么用 / 怎么验**——从 MTP 层的张量流，
到权重加载、配置决策链、代码架构、一次 step 的时序、起草与验证的逻辑、KV 账本、V1/V2 两条路径、
指标，再到启动配置、使用与验证。
锚点按本仓当前检出写（`vllm` 81346b242c）；行号会随上游漂移，翻不到就按函数名搜。

---

## 1. 十五页清单

| 页 | 讲什么 | 一句话结论 |
| --- | --- | --- |
| ① | MTP 是什么 | 训练期是多 token 预测辅助头；推理期拿它当 drafter：先猜 K 个，主模型一次前向验证 |
| ② | MTP 层内部结构 | enorm/hnorm + eh_proj + 一层同构 decoder layer；出 logits 与回灌用**两份不同**的隐状态 |
| ③ | 权重映射与共享 | checkpoint 里第 N 层往后是 MTP；改名字进 `.mtp_block`；embedding 只留一份，lm_head 运行期换成 target 的对象 |
| ④ | 配置决策链 | `method=mtp` + K 就够；K 与 `n_predict` 必须「不超过或整除」，否则启动即报错 |
| ⑤ | 代码架构 | 五类组件、四样数据；MTP 是穿过调度器 / 执行器 / 模型 / 采样器的一条旁路 |
| ⑥ | 一次 step 的时序 | 调度 → 准备输入 → 一次前向 → 拒绝采样 → 记账 → 起草（草案在 step 的后半段才生成） |
| ⑦ | 起草器逻辑 | 首步「左移一位」批量前向 + K−1 次单行前向；V1 里同一层跑 K 次 |
| ⑧ | 验证（拒绝采样） | 贪心比 argmax、随机比 p_t ÷ p_d，被拒从残差补位；输出定长 `[B, K+1]` + -1 |
| ⑨ | KV 账本 | 被拒的 KV 不擦、不释放，只退计数；代价是每请求 K 个 lookahead 槽 |
| ⑩ | V1 与 V2 | 机制完全一样；V2 多出「逐层多模块」与「自适应验证」，本仓默认走 V2 |
| ⑪ | 指标与调参 | 平均接受长度 = 1 + 接受数 / 草案数；加 K 之前先看逐位置接受率 |
| ⑫ | 启动配置 | 一行 JSON（method + K），本仓再加 `enforce_eager: true`；昇腾 K+1 ≤ 16、图桶按 K+1 对齐、PD 两侧 K 要协调 |
| ⑬ | 使用 | 请求侧无感；top_p / 惩罚只作用于 target 与 bonus；grammar、异步调度、并发与图桶会被 MTP 改写 |
| ⑭ | 验证 | 三层：有没有 metrics 日志（在跑）→ 接受长度（值不值）→ 强制全拒 + 开/关对比（结果没变） |
| ⑮ | 速查 | 文件索引、十个易错点、六道自测题、与其它图册的接口 |

四条路径：

- **只想懂概念**：① → ② → ⑧ → ⑪
- **要读实现**：② → ③ → ④ → ⑤ → ⑥ → ⑦ → ⑨
- **要落地（配 / 用 / 验）**：⑫ → ⑬ → ⑭
- **要改代码 / 排障**：⑮ → ⑩ → ⑦ → ⑧ → ⑪ → ⑭

---

## 2. 一页纸答案

**是什么**：MTP = 模型自带的「多 token 预测」头。推理时它是 drafter：吃主模型的隐状态，
自回归地猜 K 个 token（`K = num_speculative_tokens`）；主模型把这 K 个草案拼进输入，
一次前向算出 K 行验证 logits + 1 行 bonus，逐位比对后「接受多少推进多少」。

**为什么快**：解码每步的开销大头是把全部权重搬一遍，与 query 数几乎无关；
把 1+K 个位置塞进同一次前向，权重只搬一遍。产出上限是 K+1 个 token（K 个接受 + 1 个 bonus）。

**为什么无损**：接受与否由 target 自己的概率决定——贪心比 argmax，随机按 `p_target / p_draft` 接受，
被拒位置从残差 `max(p_t − p_d, 0)` 补采；输出分布严格等于 target 分布（论文 arXiv:2211.17192）。

**K 为什么不能大**：逐位接受率天然衰减，验证成本随 K 线性上升；checkpoint 里有几层 MTP 还要满足
「K ≤ n_predict 或整除」。常用 1~3。

**V1 与 V2**：V1（`gpu_model_runner` + `EagleProposer`）与 V2（`gpu/model_runner` + `MTPSpeculator` /
`MultiModuleMTPSpeculator`）机制相同。V2 多出逐层多模块与在线接受率估计 / 自适应验证；
`use_v2_model_runner` 在本仓默认 True，遇到不支持的特性才回退 V1。

---

## 3. 与《vLLM的MTP与投机解码》怎么分工

| | 本册（MTP原理与实现） | 那套（vLLM的MTP与投机解码） |
| --- | --- | --- |
| 视角 | vllm 仓源码，V1 与 V2 两条路径 | 概念 + 昇腾 / LWD 落地 |
| 图型 | 架构图、泳道时序、流程图、槽位图 | 十步清单、验证规则、系统约束、部署实测 |
| 建议 | 先读那套 ①②⑤ 建立直觉，再进本册 ②③④⑤⑥ | 想知道「为什么划算」「昇腾上怎么配」看那套 |

两套的结论不冲突：那套的 ⑧⑨（昇腾 / LWD 的部署实测）在本册不重复，本册的 ⑩（V1/V2）与
⑫⑬⑭（启动 / 使用 / 验证，偏 vllm 通用）在那套没有。

---

## 4. 配色（本套专用）

色值全部来自 `tools/dg.py` 的调色板，但语义与「生命周期」那套不同，所以图例是本套自己的
（`tools/mtpsrc/common.py` 的 `legend()`）：

| 填色 | 含义 |
| --- | --- |
| 蓝 | 调度 / 控制面（Scheduler、EngineCore） |
| 橙 | Target 验证侧（主模型、拒绝采样） |
| 绿 | MTP 起草侧（draft 模型、proposer / speculator） |
| 黄 | 数据 / KV / 张量 / 缓冲区 |
| 沙 | 中立 / 通用 / 说明 |
| 红 | 拒绝 / 硬限制 / 坑 |
| 冷灰 | 请求 / 输入输出 |

线条：紫 = 调度控制流，黄 = 张量 / KV 数据流，灰 = 普通调用，虚线 = 异步 / 回边 / 可选。

---

## 5. 启动参数与必背日志

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

完整字段表、本仓真实配方与昇腾 / PD 的硬约束见 ⑫ 页；请求侧怎么用见 ⑬ 页；怎么验证见 ⑭ 页。

| 日志 | 含义 |
| --- | --- |
| `SpecDecoding metrics: Mean acceptance length: …` | 主指标一行（含逐位置接受率） |
| `Detected MTP model. Sharing target model embedding weights with the draft model.` | MTP 复用了 embedding |
| `Shared target model lm_head with MTP shared_head.head.` | 每一层的 head 换成了 target 的 lm_head |
| `Enabling num_speculative_tokens > 1 will run multiple times of forward on same MTP layer` | K>1 的官方告警 |
| `Model Runner V2 does not yet support …; using the V1 model runner instead.` | 实际跑的是 V1 |

---

## 6. 自查与重生成

```bash
cd assets/vllm-ascend/drawio/tools
python mtpsrc/build.py                       # 重建 ../MTP原理与实现.drawio
python checkdrawio.py ../MTP原理与实现.drawio
python render_check.py ../MTP原理与实现.drawio -o /tmp/r --scale 0.8
python color_audit.py ../MTP原理与实现.drawio
python verify_all.py                         # 13 套一起跑
```

页面源码在 `tools/mtpsrc/`：`common.py`（度量、盒子、表格、代码块、图例）与 `s1.py … s15.py`。

---

## 7. 图的来历与边界

- **走读方式**：四份并行只读走读（模型与配置 / 起草器 / 调度·执行·验证·指标 / V2），要求每条结论带
  `文件:行号`；主代理逐条复核了图上引用的行号。少数只在「对照」里出现的文件给了文件级锚点。
- **只能算「通用知识 / 经验」的部分**：① 「>2.5 可以加 K、<1.3 不如关掉」是经验阈值，不是仓内常量；
  ② 「1+K 个位置几乎免费」的定量论断（仓内有 memory-bound 的定性与 1+K 的结构证据）；
  ③ 拒绝采样无损的数学证明（仓内只有论文引用与实现）。
- **泳道是背景底板，不是 draw.io 容器**（与其它 12 套一致）：内容盒子叠在泳道底板上，
  在 draw.io 里拖动底板时内容不会跟着走。drawio-skill 的 `validate.py` 会因此报 overlap 警告
  （128 条，全部在 ②⑤⑥ 三页），属预期；仓内三道校验全绿。
- **目视检查用的是 `render_check.py` 的反解渲染**：本机 draw.io 桌面版的命令行导出在当前沙箱里不出图，
  所以没有用 draw.io 自己的 PNG。文字高度按 msyh 字体量并留了 5% 宽度余量，避免浏览器字体更宽时多折一行。
- **⑫⑬⑭ 三页的出处**：vllm 仓的 `docs/features/speculative_decoding/` 与 `tests/v1/e2e/spec_decode/`、
  assets 的部署脚本、vllm-ascend 的 docs。代码块里的注释一律用英文——等宽字体没有中文字形，
  在 `render_check.py` 的渲染里会变成方框。
