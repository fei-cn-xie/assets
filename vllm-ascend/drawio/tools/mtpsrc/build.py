"""MTP 原理与实现：MTP 是什么、vLLM 里怎么实现（结合本仓 vllm 源码）。

    cd assets/vllm-ascend/drawio/tools
    python mtpsrc/build.py            # 写回 ../MTP原理与实现.drawio
    python mtpsrc/build.py out.drawio # 写到别处（试排版用）

十五页：
  ① 概念  ② MTP 层结构  ③ 权重映射与共享  ④ 配置决策链
  ⑤ 代码架构  ⑥ 一次 step 的时序  ⑦ 起草器逻辑  ⑧ 验证（拒绝采样）
  ⑨ KV 账本  ⑩ V1 / V2 两条路径  ⑪ 指标与调参
  ⑫ 启动配置  ⑬ 使用  ⑭ 验证（怎么确认生效且没改结果）  ⑮ 速查与自测
"""
from __future__ import annotations

import importlib
import io
import os
import sys

try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
DRAWIO_DIR = os.path.dirname(TOOLS)
for p in (TOOLS, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import dg                      # noqa: E402
import format as fmt           # noqa: E402

PAGES = [f"s{i}" for i in range(1, 16)]
DEFAULT_OUT = os.path.join(DRAWIO_DIR, "MTP原理与实现.drawio")


def main() -> int:
    doc = dg.Doc()
    for name in PAGES:
        mod = importlib.import_module(name)
        importlib.reload(mod)
        mod.build(doc)
    out = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT

    text = fmt.normalized(doc.xml())

    problems = 0
    for p in doc.pages:
        issues = dg.validate(p)
        print(f"[{p.name}] cells={len(p.cells)} layout_issues={len(issues)}")
        for i in issues[:20]:
            print("   -", i)
        problems += len(issues)

    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {out} ({len(doc.pages)} pages, {problems} layout issues)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
