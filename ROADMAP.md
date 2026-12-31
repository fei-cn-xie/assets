# 一周冲刺：西门子 Agentic AI Engineer

> 2026-12-30（周三）→ 2026-01-05（周二）。假设每天 8–10 小时；每天只有 4 小时就走每天的"最小路径"。

## 0. 一周目标（可验收）

- **讲得清**：tool calling 机制、MCP 架构与协议、上下文管理、工作流编排、多 Agent 交接、评测与回归、权限与安全，每个都能 5 分钟内口头讲明白。
- **跑得通**：自己写的 MCP server（带权限与测试）、一个用主流框架写的单 Agent、一套评测与回归。
- **有证据**：仓库里有代码、测试通过记录、评测数字、README。
- **诚实边界**：一周做不到精通。目标是"讲得清 + 跑得通 + 有证据"，面试不靠背概念。

时间分配建议：每天 60% 动手、25% 读源码、15% 复述（出声讲一遍）。

## 1. JD → 证据映射

| JD 要求 | 哪天 | 证据 |
|---|---|---|
| 1.1 基于主流 Agent Framework 开发 Agent 应用 | D2–D3 | `labs/agent_loop`（裸写循环）、`labs/rd_agent`（LangGraph） |
| 1.2 任务执行、上下文管理、工具调用、工作流编排 | D2–D3 | 同上 |
| 1.3 单 Agent 与基础多 Agent（分工、交接、汇总） | D3 | `labs/rd_agent/multi.py` |
| 1.4 Agent 与 Tools 的单测、集成、自动化回归 | D1、D5 | `labs/*/tests`、`evals/` |
| 1.5 验证任务执行、工具调用、工作流的可靠性 | D5 | `evals/report.md` |
| 2.1 可复用 Skills 与 Tools | D1、D4 | `labs/mcp_tools`、`skills/*/SKILL.md` |
| 2.2 MCP Server / Client，连接外部 API、数据源、研发工具 | D1 | `labs/mcp_tools` |
| 2.3 接口设计、参数校验、异常处理、权限与安全、功能测试 | D1 | `policy.py`、`errors.py`、`tests/` |
| 3 研发场景集成（需求分析、代码开发、测试、代码审查） | D4 | `labs/rd_agent`（代码审查场景） |
| 4 先进 AI 技术导入并沉淀为组件、规范、经验 | D6–D7 | 项目 README 与复盘 |
| 6.1 模型微调与部署（加分） | 机动 | 可选 |
| 6.2 Coding / Testing / Code Review Agent（加分） | D4 | 同"3" |

## 2. 复用的开源项目

调研于 2026-12-30，仓库活跃度与版本经子任务用 GitHub API 和项目公告核对。

### 2.1 直接用（装、跑、读）

| 项目 | 许可 | 用在哪 | 怎么复用 | 版本（2026-12） |
|---|---|---|---|---|
| [LangGraph](https://github.com/langchain-ai/langgraph) | MIT | D2–D3 主框架 | `pip install langgraph`；读 StateGraph、checkpointer、`libs/prebuilt`；用 fake model 做确定性测试 | 1.3.6 |
| [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) | MIT | D1 | 已装 2.4.1；读 `mcp_types/version.py`、`_types.py` | 2.4.1 |
| [MCP Inspector](https://github.com/modelcontextprotocol/inspector) | MIT → Apache-2.0 | D1、D5 | `npx @modelcontextprotocol/inspector --cli` 做冒烟与功能测试 | 2.21.0 |
| [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) | MIT | D3–D4 | 读约 100 行的 Agent 循环 `agents/default.py` 和 `models/test_models.py` | 3.1.0 |
| [PR-Agent](https://github.com/The-PR-Agent/pr-agent) | MIT | D4 | 读 `pr_agent/agent/pr_agent.py` 与 agent_skills、compression_strategy、dynamic_context 文档 | 0.51.0 |
| [Agent Skills 规范](https://github.com/agentskills/agentskills) | Apache-2.0 | D4 | 照规范写一个 `SKILL.md`；SDK 2.4 自带 skills 扩展 | spec v1.0 |
| [promptfoo](https://github.com/promptfoo/promptfoo) 或 [DeepEval](https://github.com/confident-ai/deepeval) | MIT / Apache-2.0 | D5 | 工具与 Agent 输出的回归评测；看 `examples/eval-tool-use/` | 0.128.0 / 4.3.7 |
| [Langfuse](https://github.com/langfuse/langfuse) 或 [Opik](https://github.com/comet-ml/opik)、[OpenLLMetry](https://github.com/traceloop/openllmetry) | MIT 核心 / Apache-2.0 | D5 | 自托管 trace；读 [OTel GenAI 语义约定](https://github.com/open-telemetry/semantic-conventions-genai) | — |
| [vcrpy](https://github.com/kevin1024/vcrpy) + [pytest-recording](https://github.com/kiwicom/pytest-recording) | MIT | D5 | 录制回放 LLM 调用，测试确定性、零成本 | 10.0.0 / 0.15.0 |
| [Semgrep](https://github.com/semgrep/semgrep)、[reviewdog](https://github.com/reviewdog/reviewdog)、[conftest](https://github.com/open-policy-agent/conftest) | LGPL-2.1 / MIT / Apache-2.0 | D4–D5 | 作为 Agent 产物的确定性验证器 | — |

### 2.2 只读架构参考（不跑）

- [ToolHive](https://github.com/stacklok/toolhive)、[IBM mcp-context-forge](https://github.com/IBM/mcp-context-forge)：容器化运行 MCP server、网关鉴权，对应"权限与安全约束"。
- GitLab AI Gateway（GitLab EE，非 OSI）：AI-Native 研发平台的网关与编排参考。
- [OpenHands](https://github.com/OpenHands/OpenHands)、[Codex CLI](https://github.com/openai/codex)、[Gemini CLI](https://github.com/google-gemini/gemini-cli)：看大厂怎么做工具审批与沙箱。

### 2.3 明确不用（避免踩坑）

| 项目 | 原因 |
|---|---|
| AutoGen | 仓库已归档；微软的继任者是 [Agent Framework](https://github.com/microsoft/agent-framework)（1.0 于 2026-04 GA） |
| Flowise | 已归档，2026-08 停止维护 |
| Docker mcp-gateway / mcp-registry | 已归档 |
| langchain-mcp-adapters | 已归档；改用 `langchain.mcp`（`pip install "langchain[mcp]"`） |
| OpenAI Evals | API 与面板 2026-11-30 关停；用 promptfoo |
| Aider、Roo Code、qodo-cover、SWE-agent | 停更、归档或维护模式；用 mini-swe-agent |
| Dify、Phoenix | 许可不是 OSI（自定义 / ELv2），自托管要注意 |
| SWE-bench Verified | OpenAI 已因数据污染停用；只看 harness 思路 |

## 3. 每日计划

### Day 1（12-30，今天）Tools 与 MCP —— 已完成

- [x] 读 SDK 2.4.1 的 API 与协议版本表
- [x] 写 MCP server：4 个工具、路径沙箱、错误语义、annotations
- [x] 三层测试：纯函数、进程内协议（legacy 与 modern）、stdio 端到端
- [x] 笔记：[tool calling](notes/day1-tool-calling.md)、[MCP](notes/day1-mcp.md)
- [ ] 用 Inspector CLI 跑一次冒烟（`npx @modelcontextprotocol/inspector --cli .venv\Scripts\python.exe -m mcp_tools.server`）

### Day 2（12-31）Agent 循环与框架

- [ ] 核心：不用框架，裸写 tool-calling 循环（工具 schema、并行调用、结构化输出、步数上限、错误回填）；没有 API key 时先用脚本化的假模型把机制跑通
- [ ] 核心：用 LangGraph 重写同一个 Agent（StateGraph、条件边、checkpointer、human-in-the-loop）
- [ ] 核心：用 fake model 写确定性测试；工具单测
- [ ] 可选：读 mini-swe-agent 的循环

### Day 3（01-01）上下文、编排、多 Agent

- [ ] 核心：上下文管理（工具结果裁剪、摘要压缩、按需检索、token 计量）
- [ ] 核心：planner → executor → verifier 工作流，失败回退，人工确认点
- [ ] 可选：多 Agent（supervisor / handoff），任务分工、交接协议、结果汇总；记下"什么时候不该用多 Agent"
- [ ] 可选：读 PR-Agent 的压缩与动态上下文策略

### Day 4（01-02）AI-Native 研发场景与 Skills

- [ ] 核心：把 Day 1 的 MCP 工具接进 Day 2–3 的 Agent，做代码审查场景：读 diff → 提问题 → 用 Semgrep / pytest 验证 → 输出结构化结论
- [ ] 核心：按 Agent Skills 规范写一个 `SKILL.md`
- [ ] 可选：读 PR-Agent 的 `pr_agent.py` 与 skills 文档

### Day 5（01-03）质量：评测、回归、可观测

- [ ] 核心：黄金任务集 20 条；指标（任务成功率、工具调用正确率、步数、成本、延迟）
- [ ] 核心：mock 或录制 LLM 的回归测试；工具 schema 契约快照；CI 门禁
- [ ] 核心：prompt injection 与权限拒绝路径的测试
- [ ] 可选：trace（OTel GenAI + Langfuse / Opik）

### Day 6（01-04）作品收口、简历、面试稿

- [ ] 核心：把 Day 1–5 串成一个项目：README、架构图、评测表、演示脚本
- [ ] 核心：简历改写（把 infra 经历翻译成 JD 语言）加项目描述
- [ ] 核心：面试问答稿（按 JD 分类，30 问）

### Day 7（01-05）模拟面试与查漏

- [ ] 核心：两轮模拟（技术 + 项目深挖），复盘卡壳点
- [ ] 核心：准备反问（平台成熟度、评测体系、岗位侧重、办公模式）

## 4. 每日复盘模板

- 今天能讲清的 3 件事：
- 还不清楚的 1 件事：
- 明天第一件事：
- 今天新增的面试可讲点：

## 5. 风险与取舍

- **LLM 访问**：当前环境没有 API key，也没有 Ollama。Day 2 起需要一个 DeepSeek 或 OpenAI 兼容的 key（设成环境变量），或本地 Ollama。没有 key 之前先用假模型把机制跑通。
- **时间**：每天不到 8 小时就砍掉多 Agent、trace 和加分项 6.1。
- **范围**：宁可一个场景做透（可验证、可回归），不要五个 demo。
- **Windows 环境**：这台机器不允许建符号链接；DSH 沙箱里 pytest 的 `tmp_path` 不可用（它用 0700 权限建目录），实验的夹具已改为在工程目录内建工作区。
