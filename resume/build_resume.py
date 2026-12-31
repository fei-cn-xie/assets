# -*- coding: utf-8 -*-
"""生成简历（Markdown + Word）。

用法：改完 CONTENT 里的【】占位后，用带 python-docx 的 Python 重新运行本文件。
所有【】内容在 Word 里显示为红色，投递前请确认没有红色残留。
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

OUT_DIR = Path(__file__).resolve().parent
FILE_STEM = "XieFei_Agentic_AI_Engineer_resume"

ACCENT = RGBColor(0x00, 0x79, 0x99)   # 青绿色标题
TEXT = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x59, 0x59, 0x59)
TODO = RGBColor(0xC0, 0x00, 0x00)     # 占位项

BODY_EA, BODY_ASCII = "等线", "Calibri"
HEAD_EA, HEAD_ASCII = "微软雅黑", "Segoe UI"

CONTENT = r"""
# 谢飞
【138-0000-0000】 | fei.cn.xie@gmail.com | 现居北京 | 【可常驻成都，待确认】
求职意向：Agentic AI Engineer（成都）
技术博客：https://fei-cn-xie.github.io/

## 个人优势
- 3 年以上软件开发经验：3 年 Java 后端与规则引擎开发（IBM 咨询），【X】年 AI Agent 与 AI 基础设施方向。
- 【X】年 AI Coding Agent 实战：负责 CodeAgent（类似 Copilot 的代码助手）的设计与开发并持续维护，覆盖 Agent 编排、工具层与 MCP、上下文管理、自动化回归测试。
- 工程基本功扎实：接口与协议设计、参数校验、异常降级、安全约束、自动化回归测试。这些正是 Agent 工具层可靠性的核心；规则引擎的经历让我习惯把业务能力抽象成可配置、可调用的单元。
- 从模型服务侧理解 function calling、tool-call parser、chat template 的运行机制，擅长定位 LLM 应用的线上问题。
- 持续写作技术博客（45 篇），内容涵盖 Java 后端、Kubernetes、RAG 开发与提示词工程。

## 工作经历
**德科【公司全称待确认】**（华为 OD 项目） | AI Infra 开发工程师 | 【入职时间待补】 - 至今 | 北京
- 负责 CodeAgent（AI Coding Agent）的设计与开发，并持续维护与迭代。【待补：起止时间、团队规模、你的角色】
- 近期负责边云协同推理（LWD）方向核心开发，在 vLLM 与 vLLM-Ascend 两个仓库持续提交代码（百余次提交），覆盖调度器、worker、跨节点通信与 KV 传输。
- 与算法、部署团队协作，把边云 PD 分离从单模型原型推进到支持多模态、多 DP 的可部署状态，并输出运行手册与全链路技术文档。

**IBM 咨询** | Java 开发工程师 | 2022.07 - 2025.07 | 北京
- 参与银行【业务系统名称】规则引擎的设计与开发：用 Java 实现规则的解析、编排与执行，把业务规则从代码中抽离为可配置项，支持业务人员自行调整规则。
- 负责规则服务的接口设计、参数校验与异常处理，保障【规则数量 / 日均调用量】规模下的稳定运行。
- 编写单元测试与自动化回归测试，参与需求评审并与业务方确认规则口径。
- 【待补：一条量化业绩，如交付周期缩短比例、缺陷率下降等】

## 项目经历
**项目一：CodeAgent（AI Coding Agent，类似 Copilot）** | 【主导 / 核心开发】 | 【起止时间】
面向路由器产品部门开发人员的代码助手，覆盖行内补全、对话式改代码与多步任务自动执行；目前【X】人使用，补全采纳率【X%】。
- Agent 编排：设计任务执行循环（规划 → 工具调用 → 观察 → 迭代），支持读代码、改代码、跑测试、修错的多步任务自动完成；拆分 Planner / Coder / Reviewer 多 Agent 协作，定义交接协议与结果汇总。
- 工具层：设计统一接口契约的工具集（文件读写、代码检索、终端执行、测试运行、Git 提交 / 提 MR），包含参数校验、异常处理、超时与幂等；危险操作需用户二次确认，终端命令沙箱执行，路径越权校验。
- MCP 与 Skills：基于 MCP 开发 Server / Client，把研发工具与内部 API 接入 Agent；把高频能力沉淀为可复用 Skills 与提示词模板，在团队内推广。
- 上下文管理：仓库级检索（代码索引 + 语义 / 关键字检索 + 符号依赖）召回跨文件上下文；按窗口裁剪、摘要与分块，支持 @文件 / @目录 / @终端 显式引用；多轮会话历史压缩。
- 补全与编辑：基于上下文与 FIM 的行内实时补全，首字延迟【X ms】；按指令跨文件修改并生成 diff 供用户审查后应用。
- 可靠性与测试：为工具与 Agent 编写单元测试、集成测试与自动化回归测试，用 mock LLM 断言工具调用序列与参数；用 Prompt Engineering 与 Structured Output 约束工具调用格式，降低解析失败。
- 模型与流程：按任务做模型路由（补全用小模型、规划用大模型），【成本或延迟改善数据】；与需求 / 工单系统打通，从 Issue 自动生成实现计划与 MR。

**项目二：边云协同 PD 分离推理框架**（vLLM / vLLM-Ascend）| 核心开发 | 【2026.xx - 至今】
边侧运行 embedding 与 lm_head，云侧运行全部 transformer 层；一次请求跨节点往返多次，中间激活值经两条 HCCL P2P 通道传输。
- 请求终止一致性（核心难点）：实现 abort 与客户端断连在边、云两侧的一致性传导，解决"已预告未消费"留下的 seqno 空洞与通道队头阻塞，做到终止单个请求不阻塞、不影响同服务其他请求。
- 协议与稳定性：设计 UP / DOWN 双通道的 seqno 配对与重排缓冲，控制面用 ZMQ 定义四类通知；修复单批显存不足打死 EngineCore、多模态 encoder 槽位撞顶等问题并补回归测试。
- 性能与质量：控制面轮询间隔由 100 ms 降至 5 ms；编写 GDN prefill / decode 数值对拍脚本。另完成跨节点激活值加扰 / 解扰模块，以及 KV 传输与多 DP 部署加固。

## 专业技能
- 语言：Python（主力）、Java（3 年）、【C++ 待确认】、Shell
- AI 基础设施：vLLM、vLLM-Ascend、PyTorch、HCCL、ZMQ、【Mooncake 待确认】；分布式推理（DP / TP、PD 分离、KV cache 管理）
- LLM 应用：OpenAI 兼容 API、chat template、tool-call parser（qwen3_coder）、function calling 机制、Structured Output
- Agent：Agent 执行循环与多 Agent 协作、function calling、MCP Server / Client、Skills；有 AI Coding Agent 完整项目经验（见项目一）
- 工程：pytest、Git、Linux、性能分析与线上问题定位

## 教育背景
【学校】 | 【专业】 | 【学历】 | 【起止时间】
"""

# 从简历正文中移出的项目，需要时整段粘回 CONTENT 的"项目经历"末尾。
ARCHIVED = r"""
**跨节点激活值加扰与解扰**（安全）| 独立模块设计与实现 | 【2026.10】
边云之间传输的中间激活值是模型内部数据，存在被旁路采集、落盘或误读的风险。
- 设计独立加扰模块：发送前按位异或加扰，接收后逐 bit 还原；两侧用 device_id、自定义因子、client_ip、session_id、对话轮次五个因子协商出同一 seed。
- 模块只在四个接入点被调用（初始化、计算 seed、发送前、接收后），不侵入主干代码。
- 【待补：加扰引入的耗时或吞吐影响数据】

**KV 传输与多 DP 部署加固** | 修复与加固 | 【2026.11 - 2026.12】
- 混合 KV 传输场景下按分组发布远端 block size，加固部分 worker 场景的查询路径；修复 Mooncake 注册时对齐 KV 基址的恢复问题。
- 校验 KV 扩展配置与部署级 DP 的一致性，修复独立 DP rank 折叠导致部署级 DP 丢失；为每个非 LWD 的 dense DP 引擎分配独立 ZMQ identity。
- 【待补：集群规模，或修复前后的失败率 / 性能数据】
"""

TOKEN_RE = re.compile(r"(\*\*.+?\*\*|【.+?】)")


def set_font(run, *, ea=BODY_EA, ascii_=BODY_ASCII, size=10.5, bold=False, color=TEXT):
    run.font.name = ascii_
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), ascii_)
    rfonts.set(qn("w:hAnsi"), ascii_)
    rfonts.set(qn("w:eastAsia"), ea)


def add_rich_text(paragraph, text, **style):
    """把 **加粗** 和 【占位】 标记转成 run。"""
    for token in TOKEN_RE.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            set_font(paragraph.add_run(token[2:-2]), bold=True, **style)
        elif token.startswith("【"):
            set_font(paragraph.add_run(token), **{**style, "color": TODO})
        else:
            set_font(paragraph.add_run(token), **style)


def add_bottom_border(paragraph, color="007999"):
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), color)
    pbdr.append(bottom)
    ppr.append(pbdr)


def build_docx(content, path):
    doc = Document()

    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin = section.bottom_margin = Cm(1.7)
    section.left_margin = section.right_margin = Cm(2.0)

    normal = doc.styles["Normal"]
    normal.font.name = BODY_ASCII
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_EA)

    lines = [line.strip() for line in content.strip().splitlines()]
    first_section = next(i for i, text in enumerate(lines) if text.startswith("## "))
    for index, line in enumerate(lines):
        if not line:
            continue
        previous = lines[index - 1] if index else ""

        if line.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(2)
            set_font(p.add_run(line[2:]), ea=HEAD_EA, ascii_=HEAD_ASCII, size=20, bold=True)
        elif index < first_section:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(4)
            add_rich_text(p, line, size=9.5, color=MUTED)
        elif line.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            set_font(
                p.add_run(line[3:]),
                ea=HEAD_EA, ascii_=HEAD_ASCII, size=11.5, bold=True, color=ACCENT,
            )
            add_bottom_border(p)
        elif line.startswith("- "):
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent = Cm(0.55)
            pf.first_line_indent = Cm(-0.55)
            pf.space_after = Pt(1.5)
            pf.line_spacing = 1.12
            pf.tab_stops.add_tab_stop(Cm(0.55), WD_TAB_ALIGNMENT.LEFT)
            set_font(p.add_run("•\t"))
            add_rich_text(p, line[2:])
        else:
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.line_spacing = 1.12
            if line.startswith("**"):
                pf.space_before = Pt(5)
                pf.space_after = Pt(1.5)
                pf.keep_with_next = True
                add_rich_text(p, line)
            else:
                pf.space_after = Pt(2)
                add_rich_text(p, line, size=9.5, color=MUTED)

    doc.save(path)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    md_path = OUT_DIR / f"{FILE_STEM}.md"
    docx_path = OUT_DIR / f"{FILE_STEM}.docx"
    md_path.write_text(content_text() + "\n", encoding="utf-8")
    build_docx(CONTENT, docx_path)
    for path in (md_path, docx_path):
        print(path)


def content_text():
    return CONTENT.strip()


if __name__ == "__main__":
    main()
