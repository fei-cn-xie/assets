"""MTP 原理与实现：这一套页面的共用小工具。

配色语义（本套专用；色值全部取自 dg.C 调色板，所以 color_audit 仍然全绿）：
  蓝 edge     = 调度 / 控制面（Scheduler、EngineCore）
  橙 cloudp  = Target 验证侧（主模型、拒绝采样）
  绿 cloudd  = MTP 起草侧（draft 模型、proposer / speculator）
  黄 data    = 数据 / KV / 张量 / 缓冲区
  沙 neutral = 中立 / 通用 / 说明
  红 fail    = 拒绝 / 硬限制 / 坑
  冷灰 client = 请求 / 输入输出
线条：紫 ctrl = 调度控制流；黄 data = 张量 / KV 数据流；灰 http = 普通调用；
      虚线 = 异步 / 回边 / 可选。

与其它套的差别：图例是本套自己的（见 legend()），不是 dg.legend_bar()——
那套图例写的是「边端 / 云 P / 云 D」，放在纯 vLLM 的图上会误导。
"""
from __future__ import annotations

import re

from dg import est_lines, label

X = 36
W = 1424


# ------------------------------------------------------------------ 度量 ----
def _seg_size(seg: str, default: float) -> float:
    m = re.search(r"font-size:(\d+)px", seg)
    return float(m.group(1)) if m else float(default)


def text_h(text: str, w: int, default: float = 11, pad: int = 30) -> float:
    """按 <br> 分段、逐段按真实字号估算文字高度（与 render_check 同一套度量）。

    dg.measure_h 会把 <br> 抹掉再整体折行，遇到「标题里手动换行」时会少算行数，
    盒子就会被撑破；这里逐段算，宁可高一点。

    另留 5% 宽度余量：PIL 用的是 msyh 的拉丁字形，draw.io 里的浏览器会落到
    Helvetica/Arial（更宽），刚好卡满一行的话在 draw.io 里会多折一行。
    """
    inner = max(40, (w - pad) * 0.95)
    h = 0.0
    for seg in str(text).split("<br>"):
        s = _seg_size(seg, default)
        h += est_lines(seg, s, inner) * s * 1.32
    return h


# ------------------------------------------------------------------ 文字 ----
def head(p, title: str, sub: str, w: int = 1500) -> int:
    """标题 + 一句话副标题。返回内容可以开始的 y。"""
    th = int(text_h(title, w, 17, 10)) + 6
    p.text(X, 20, w, th, title, "title")
    sh = int(text_h(sub, w, 11, 10)) + 6
    p.text(X, 20 + th + 2, w, sh, sub, "subtitle")
    return 20 + th + 2 + sh


def sec(p, y: int, text: str, x: int = X, w: int = 1300) -> int:
    """小节标题：画在 y-30 处，y 是这一节第一个盒子的顶。"""
    p.text(x, y - 30, w, 22, f"<b>{text}</b>", "text_b")
    return y


def kbox(p, x, y, w, title, anchor="", extra="", role=None, st="box",
         min_h=34, bold_top=False, h=None):
    """带锚点（灰 9px）/补充（棕 9px）的盒子，高度按文字自动算。返回 (id, h)。"""
    lab, _, _ = label(title, anchor, extra)
    if h is None:
        h = max(min_h, int(round(text_h(title, w) + text_h(extra, w, 9)
                                 + text_h(anchor, w, 9) + 12)))
    return p.box(x, y, w, h, lab, st, role, bold_top=bold_top), h


def panel(p, x, y, w, title, lines, role, font=10, min_h=56) -> int:
    """标题 + 若干行正文的说明块。返回底部 y。

    整块是**一个**单元格（标题与正文都写进 label），不是「底板 + 叠在上面的文字」：
    这样在 draw.io 里拖动它时文字跟着走，validate.py 也不会报文字压盒子。
    """
    body = "<br>".join(f'<font style="font-size:{font}px">{ln}</font>' for ln in lines)
    lab = f"<b>{title}</b><br>{body}"
    h = max(min_h, int(text_h(lab, w, 11) + 14))
    p.box(x, y, w, h, lab, "box", role)
    return y + h


def note(p, x, y, w, text, role="neutral") -> int:
    """便签（折角）。返回底部 y。"""
    h = int(text_h(text, w, 10, 16) + 12)
    p.box(x, y, w, h, text, "note", role)
    return y + h


def code(p, x, y, w, lines, role="code") -> int:
    """等宽代码块（命令行 / 配置 / 日志）。每行一个 <br> 段，高度按行数算。

    行宽由调用方保证：9px 等宽字形约 5px/字符，所以每行不超过 (w-20)/5 个字符。
    """
    body = "<br>".join(f'<font style="font-size:9px">{ln}</font>' for ln in lines)
    h = int(len(lines) * 12 + 14)
    p.box(x, y, w, h, body, "code", role)
    return y + h


def concl(p, y, text, w=W, role="neutral", x=X) -> int:
    h = int(text_h(text, w) + 14)
    p.box(x, y, w, h, text, "box", role)
    return y + h


def anchors(p, y, lines, w=W, x=X) -> int:
    # 每行各自包一层 <font>：render_check 只看「这一段里有没有 font-size」，
    # 一个 <font> 包住多行的话，后面几行会被按 11px 量，盒子就会被判溢出。
    body = "<br>".join(f'<font style="font-size:9px" color="#666666">{ln}</font>'
                       for ln in lines)
    h = int(14.6 + text_h(body, w, 9) + 16)
    p.box(x, y, w, h,
          "<b>代码锚点（想自己去翻的时候用）</b><br>"
          f'<font style="font-size:9px" color="#666666">{body}</font>',
          "box", "neutral")
    return y + h


def bridge(p, y, text, w=W, x=X) -> int:
    """页间交接条（阶段色，不占角色色）。"""
    h = int(text_h(text, w, 10) + 14)
    p.box(x, y, w, h, f'<font style="font-size:10px">{text}</font>', "box", "phase")
    return y + h


def table(p, x, y, cols, rows, font=10, head_role="phase", cell_role="neutral") -> int:
    """cols=[(标题, 宽)]；rows=[[单元格, ...]]，单元格可写成 (文字, 角色)。返回底部 y。"""
    hh = max(int(text_h(t, w, font) + 12) for t, w in cols)
    cx = x
    for t, w in cols:
        p.box(cx, y, w, hh, f'<font style="font-size:{font}px"><b>{t}</b></font>',
              "box_center", head_role)
        cx += w
    cy = y + hh
    for row in rows:
        cells = [(c, cell_role) if isinstance(c, str) else c for c in row]
        rh = max(int(text_h(c, w, font) + 12) for (c, _), (_, w) in zip(cells, cols))
        cx = x
        for (c, r), (_, w) in zip(cells, cols):
            p.box(cx, cy, w, rh, f'<font style="font-size:{font}px">{c}</font>', "box", r)
            cx += w
        cy += rh
    return cy


# ------------------------------------------------------------------ 线条 ----
def _lp(label_text):
    return 0 if label_text else None


def harrow(p, x1, x2, y, label="", role="http", st="arrow", decor=False):
    return p.edge(src_pt=(x1, y), dst_pt=(x2, y), label=label, st=st, role=role,
                  label_pos=_lp(label), decor=decor)


def varrow(p, x, y1, y2, label="", role="http", st="arrow", decor=False):
    return p.edge(src_pt=(x, y1), dst_pt=(x, y2), label=label, st=st, role=role,
                  label_pos=_lp(label), decor=decor)


def poly(p, pts, label="", role="http", st="arrow", decor=False):
    """折线箭头：pts[0] 起点、pts[-1] 终点、中间是拐点（全部用页面绝对坐标）。"""
    return p.edge(src_pt=pts[0], dst_pt=pts[-1], points=list(pts[1:-1]),
                  label=label, st=st, role=role, label_pos=_lp(label), decor=decor)


def link(p, a, b, role="http", st="arrow", vertical=True):
    """两个盒子之间的直连箭头（钉住出入点，render_check 与 draw.io 画出来一致）。"""
    if vertical:
        extra = ("exitX=0.5;exitY=1;exitDx=0;exitDy=0;"
                 "entryX=0.5;entryY=0;entryDx=0;entryDy=0;")
    else:
        extra = ("exitX=1;exitY=0.5;exitDx=0;exitDy=0;"
                 "entryX=0;entryY=0.5;entryDx=0;entryDy=0;")
    return p.edge(a, b, st=st, role=role, extra_style=extra)


def vchain(p, x, y, w, steps, gap=26, role="http", st="arrow"):
    """竖直调用链。steps: [(标题, 锚点, 补充, 角色), ...]。返回 (ids, 底部 y)。"""
    ids, cy = [], y
    for s in steps:
        title, anchor, extra, r = (tuple(s) + (None,) * 4)[:4]
        cid, hh = kbox(p, x, cy, w, title, anchor or "", extra or "", role=r)
        ids.append(cid)
        cy += hh + gap
    cy -= gap
    for a, b in zip(ids, ids[1:]):
        link(p, a, b, role=role, st=st)
    return ids, cy


def lane(p, x, y, w, h, title, role="proc1"):
    """泳道底板（装饰，不参与重叠检查）。灰阶底色 + 左上角标题。"""
    p.box(x, y, w, h, "", "lane", role)
    p.text(x + 10, y + 5, w - 20, 20, f"<b>{title}</b>", "text_b")


def flowrows(p, x, y, w, rows, note_x, note_w, gap=24, role="ctrl"):
    """左：竖直流程链；右：与每一步对齐的便签。

    rows: [(标题, 锚点, 补充, 角色, 便签文字), ...]。返回 (ids, 底部 y)。
    """
    ids, cy = [], y
    for title, anchor, extra, r, nt in rows:
        cid, hh = kbox(p, x, cy, w, title, anchor, extra, role=r)
        ids.append(cid)
        if nt:
            note(p, note_x, cy, note_w, nt)
        cy += hh + gap
    cy -= gap
    for a, b in zip(ids, ids[1:]):
        link(p, a, b, role=role)
    return ids, cy


# ------------------------------------------------------------------ 图例 ----
FILL_LEGEND = [
    ("调度 / 控制", "edge"), ("Target 验证侧", "cloudp"), ("MTP 起草侧", "cloudd"),
    ("数据 / KV / 张量", "data"), ("中立 / 通用", "neutral"), ("拒绝 / 硬限制", "fail"),
]
LINE_LEGEND = [
    ("调度控制流", "ctrl", "arrow_thick"), ("张量 / KV 数据流", "data", "arrow_thick"),
    ("普通调用", "http", "arrow"), ("异步 / 回边", "http", "arrow_dash_open"),
]


def legend(p, y, x0=X) -> int:
    """本套统一图例：每页底部一个。色块集合满足 color_audit 的第二套图例要求。"""
    p.text(x0, y, 60, 20, "<b>图例</b>", "text_b")
    cx = x0 + 70
    for text, role in FILL_LEGEND:
        p.box(cx, y - 3, 196, 26, text, "box_center", role)
        cx += 204
    y2 = y + 32
    cx = x0 + 70
    for text, role, st in LINE_LEGEND:
        p.edge(src_pt=(cx, y2 + 12), dst_pt=(cx + 56, y2 + 12), st=st, role=role)
        p.text(cx + 62, y2, 160, 24, text, "subtitle")
        cx += 230
    return y2 + 30
