# Excalidraw 画布（MCP）

把社区的 mcp-excalidraw-server 接到 DSH 的 `desktop` 配置，让每个会话的 Agent 都能用 Excalidraw 画图。

## 装了什么

`cordis.patch.yml` 只插入一行 `@deepseek-ai/dsh-mcp-client`：

- 启动方式：`npx -y mcp-excalidraw-server@2.2.0`（标准输入输出）
- 工具名：`mcp__excalidraw__*`
- 画布：`http://127.0.0.1:3000`，MCP 服务启动时自动拉起
- 导出目录：`C:\Users\Huawei_Test1\workspace\projects`

## 用法

- 直接对 Agent 说「画一张 xxx 图」，它会用这些工具在画布上画、截图自查、再导出。
- 想看 Agent 画的过程：打开 `http://127.0.0.1:3000`，或在 DSH 侧栏浏览器里打开。转换 Mermaid 需要先在浏览器里打开这个页面。
- 想改配置：编辑 `cordis.patch.yml`，然后在「插件」页把这一行关掉再打开，或重启 DSH。

## 已知限制

- 画布内容只在内存里，所有会话共用一张；画布服务进程重启后清空，导出成 `.excalidraw` 文件才算保存。
- 每次 DSH 启动都会通过 npx 运行这个第三方 npm 包（版本锁定为 2.2.0）。
- MCP 的文件工具只能在导出目录内读写；其他位置用命令行 `npx -y mcp-excalidraw-server export --out <路径>`。

## 停用或移除

在 DSH 的「插件」页停用或移除 `@local/excalidraw-mcp`。配置以 `link:` 方式引用本目录，移除插件前不要删掉它。
