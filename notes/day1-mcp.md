# Day 1 · MCP（Model Context Protocol）

> 依据：本机安装的官方 Python SDK 2.4.1 的源码与类型定义（`mcp`、`mcp_types`），以及规范 2026-07-28 的公告。版本会变，协议版本以 SDK 里的 `mcp_types/version.py` 为准。

## 是什么

一个开放协议，让 Agent 宿主以统一方式发现并调用外部能力。可以类比"AI 工具的 USB-C"。

- 三方：**Host**（承载 Agent 的应用）为每个 Server 建一个 **Client**，**Server** 提供能力。
- 协议层是 JSON-RPC 2.0；传输是 stdio（本地子进程，换行分隔的 JSON）或 Streamable HTTP（远程）。
- 三类原语：**tools**（模型可调用）、**resources**（应用可读的数据）、**prompts**（用户可选的提示模板）。

## 生命周期与版本

握手时代（2024-11-05、2025-03-26、2025-06-18、2025-11-25）：

```
client → initialize {protocolVersion, capabilities, clientInfo}
server → {protocolVersion, capabilities, serverInfo, instructions}
client → notifications/initialized
之后才能 tools/list、tools/call、resources/read、prompts/get
```

modern（2026-07-28）：无状态的 per-request 信封，客户端用 `server/discover` 探测，不再需要 initialize 握手。SDK 客户端的 `mode` 取值：`legacy`（强制握手）、`auto`（先 discover，失败回退握手）、或直接钉一个版本。

兼容点：

- 2026-07-28 之前，`inputSchema` 只定义 `type` / `properties` / `required`，structured output 必须是 object；之后可用完整 JSON Schema 2020-12。
- roots、logging 在 SDK 里已标 deprecated；据规范公告，HTTP+SSE、sampling 也已弃用。
- modern 连接上，工具列表变更通知要客户端通过 `subscriptions/listen` 订阅；工具 schema 变了而客户端没重新 list，调用会被 `HEADER_MISMATCH` 拒绝，客户端应重新 list 后重发一次。

## 真实报文（实验里的握手时代会话）

线上是 camelCase（`isError`、`structuredContent`、`inputSchema`），Python 属性是 snake_case。

```
→ initialize      {"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{...}}
← result          {"protocolVersion":"2025-11-25",
                   "capabilities":{"tools":{"listChanged":false},"resources":{...},"prompts":{...}},
                   "serverInfo":{"name":"rd-tools","version":"0.1.0"},
                   "instructions":"Read-only access to one workspace directory, ..."}
→ notifications/initialized
→ tools/list
← ["read_file","list_dir","search_text","run_tests"]
→ tools/call      {"name":"read_file","arguments":{"path":"README.md","max_lines":5}}
← result          {"content":[{"type":"text","text":"{...}"}],"isError":false,
                   "structuredContent":{"path":"README.md","start_line":1,"end_line":1,
                                        "total_lines":1,"truncated":false,"content":"1 | # demo"}}
→ tools/call      {"name":"read_file","arguments":{"path":".env"}}
← result          {"content":[{"type":"text",
                     "text":"Error executing tool read_file: [path_denied] '.env' is on the deny list and cannot be accessed"}],
                   "isError":true}
```

## Server 侧（SDK 2.4.1 实测）

- `MCPServer`（2.x 里 FastMCP 改名而来，`from mcp.server.mcpserver import MCPServer`）。
- `@server.tool()` 从类型注解和 `Field` 约束生成 JSON Schema；返回 Pydantic 模型就同时有 `outputSchema` 和 `structuredContent`。
- 错误语义：
  - 抛 `ToolError`（你预料到的失败）：`isError: true`，消息进 `content`，模型能读到并自纠；server 只记 INFO 日志。
  - 抛其他异常（崩溃）：模型只看到 `Error executing tool <name>`，traceback 只在 server 日志。
  - 规范建议工具自身的错误放结果里（`isError`），找不到工具等才用协议级错误；SDK 的 `MCPServer` 实测对未知工具也返回 `isError` 结果。
- `ToolAnnotations`（readOnly / destructive / idempotent / openWorld）只是提示。SDK 文档原话：客户端不应根据不可信 server 的 annotations 做工具使用决策。所以权限必须在 server 内强制。

## stdio 注意事项

- stdout 只走协议，日志走 stderr；一次 `print` 就会破坏会话。
- 子进程用 `stdin=DEVNULL`：继承 stdin 会偷走协议流。
- 子进程不继承含密钥的环境变量。
- 本地 stdio server 继承宿主进程的全部权限，所以路径沙箱、deny list、大小上限必须在 server 里做。

## 怎么测

| 层 | 测什么 | 怎么测 |
|---|---|---|
| 纯函数 | 参数校验、边界、权限拒绝 | 直接调用，毫秒级 |
| 协议契约 | 工具清单、schema、annotations、isError 语义 | 进程内 `Client(server)`，`mode` 取 `auto` 和 `legacy` 各跑一遍 |
| 端到端 | 进程启动、stdio 帧、握手 | 子进程加 SDK 客户端；或不起 SDK 的裸 JSON-RPC |
| 冒烟 | 交互式点一遍 | `npx @modelcontextprotocol/inspector --cli ...` |

## 面试可讲点

- **MCP 和普通 function calling 的区别**：function calling 是模型与 runtime 的机制；MCP 标准化了 runtime 与工具服务器之间的发现、调用、传输、鉴权、版本协商，并让同一个 server 能被不同 host 复用。
- **为什么需要网关**：多 server 场景下的统一鉴权、审计、限流、工具白名单（参考 ToolHive、IBM mcp-context-forge 的做法）。
- **怎么保证工具安全**：server 内强制权限、输出有界、工具输出当作不可信输入、破坏性操作人工确认。
- **怎么测试**：三层测试加 Inspector，schema 契约快照能挡住破坏性变更。

## 今天实验里的对应

实验在 [labs/mcp_tools](../labs/mcp_tools)：[server.py](../labs/mcp_tools/src/mcp_tools/server.py) 是 MCP 适配层，[client_demo.py](../labs/mcp_tools/src/mcp_tools/client_demo.py) 是 SDK 客户端，[wire_demo.py](../labs/mcp_tools/src/mcp_tools/wire_demo.py) 是上面的裸报文，[tests](../labs/mcp_tools/tests) 是三层测试。

