# Day 1 · Function / Tool Calling 机制

> 目标：5 分钟内能对着白板讲清"模型是怎么调工具的"，并能说出每一步该由谁负责。

## 一句话

模型不执行任何东西。它只根据你给的工具清单，输出"要调用哪个工具、参数是什么"的结构化请求；校验、权限、执行都在你的 runtime 里；结果再作为 tool 消息回填给模型。

## 一次调用的消息流

1. 请求 = system prompt + 对话历史 + `tools`（每个工具的 name / description / JSON Schema）
2. 模型返回 assistant 消息，可能带 `tool_calls`：`{id, name, arguments}`，arguments 是 JSON 字符串
3. runtime 按 name 找到工具，用 schema 校验 arguments，做权限检查，执行，拿到结果
4. runtime 追加一条 tool 消息（`tool_call_id` 对应），再次请求模型
5. 循环，直到模型不再返回 tool_calls，或达到步数 / 成本上限

第 3 步的四个动作（校验、权限、执行、回填）就是 Agent 工程的主体。框架替你做的是循环和消息拼装，不是这四件事。

## 设计要点

**工具描述就是给模型看的 API 文档。**

- 说清"做什么、返回什么"，不写实现细节，也不写模型能从结果里自己看出来的规则。
- 参数规则写在参数上（默认值、范围、是否必填），不要在描述里重复。
- 用 schema 约束挡住错参：`enum`、`minimum` / `maximum`、`pattern`、禁止额外字段。

**tool_choice 与结构化输出。**

- `auto`（模型自己决定）、`none`（禁止调工具）、`required`（必须调）、指定某个工具。
- 只要结构化结果、不需要工具时，用 Structured Output（按 JSON Schema 约束响应），比"让模型输出 JSON 文本"可靠。

**并行调用。** 模型可以一次给出多个 tool_calls，runtime 并行执行。有顺序依赖的工具要么在描述里说明，要么在 runtime 里串行化。

**错误处理：区分"可恢复"和"不可恢复"。**

- 可恢复（参数错、文件不存在、临时超时）：把错误作为 tool 结果回填，让模型自己改。
- 不可恢复（权限拒绝、预算耗尽、工具不存在）：明确告诉模型不要绕过，或直接终止。
- 重试要幂等；语义错误重试没有意义，瞬时错误才退避重试。

**上下文预算。** 工具结果会进上下文，所以输出必须有界：截断、标明省略了多少、给出如何取更多。大结果落盘或进对象存储，只返回引用。工具太多也会挤占上下文并降低选择质量，按场景分组、按需加载。

**安全。**

- 工具输出是不可信输入（可能含 prompt injection），不能当指令执行。
- 权限在 runtime 强制，最小权限；工具自己声明的"只读"只是提示。
- 破坏性操作要人工确认；参数校验防注入（路径穿越、命令注入、把 `--help` 之类的选项当参数传进去）。

## 常见追问

- **模型给的 arguments 一定合法吗？** 不一定：可能缺字段、类型错、编造参数。必须 schema 校验，失败就回填错误让它改，并限制重试次数。
- **怎么防止模型乱删文件？** 权限在 runtime：路径沙箱、只读工具、破坏性操作人工确认、审计日志；不依赖提示词。
- **工具调用和 MCP 是什么关系？** tool calling 是模型与 runtime 之间的机制；MCP 是 runtime 与外部工具服务器之间的协议。见 [day1-mcp.md](day1-mcp.md)。

## 今天实验里的对应

| 概念 | 代码 |
|---|---|
| schema、描述、annotations | [server.py](../labs/mcp_tools/src/mcp_tools/server.py) |
| 参数校验、有界输出、截断标记 | [tools.py](../labs/mcp_tools/src/mcp_tools/tools.py) |
| 权限边界 | [policy.py](../labs/mcp_tools/src/mcp_tools/policy.py) |
| 可恢复错误与崩溃的区别 | [errors.py](../labs/mcp_tools/src/mcp_tools/errors.py) |
| 错误路径与权限拒绝的测试 | [tests](../labs/mcp_tools/tests) |

