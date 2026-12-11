"""⑨ 账本：KV 槽位、计数回退与 lookahead。"""
from common import (X, head, sec, panel, concl, anchors, bridge, legend, varrow)
from dg import Doc

TITLE = "⑨ 账本：KV 槽位、计数回退与 lookahead"
SUB = ("一句话：验证前向会把 <b>1+K 行 KV 全部写进去</b>（包括后来被拒的位置）；"
       "被拒时<b>不擦数据，只把 num_computed_tokens 退回去</b>——下一轮从同一批槽位重新覆盖。")


def build(doc: Doc) -> None:
    p = doc.page("⑨ KV 账本", pw=1560, ph=1700)
    y = head(p, TITLE, SUB) + 44

    # ---- 1. 三条槽位带 ------------------------------------------------------
    sec(p, y, "第一步：同一个请求的 KV 槽位，三轮长什么样（K=3）")
    cw, ch, gp = 120, 50, 8
    xs = [56, 184, 330, 458, 586, 714, 870, 998, 1126]

    def strip(yy, cells):
        for x, t, role, extra in cells:
            p.box(x, yy, cw, ch, f"<b>{t}</b>", "box_center", role, extra_style=extra)

    strip(y, [
        (xs[0], "已算", "client", ""), (xs[1], "已算", "client", ""),
        (xs[2], "x 新 token", "cloudp", ""), (xs[3], "d1 草案", "cloudd", ""),
        (xs[4], "d2 草案", "cloudd", ""), (xs[5], "d3 草案", "cloudd", ""),
        (xs[6], "L1 预留", "data", "dashed=1;"), (xs[7], "L2 预留", "data", "dashed=1;"),
        (xs[8], "L3 预留", "data", "dashed=1;"),
    ])
    p.edge(src_pt=(xs[2], y + ch + 10), dst_pt=(xs[5] + cw, y + ch + 10),
           st="bracket", decor=True)
    p.text(xs[2], y + ch + 14, 500, 20, "target 查询范围：1+K 行（全部会写 KV）", "subtitle")
    p.edge(src_pt=(xs[6], y + ch + 10), dst_pt=(xs[8] + cw, y + ch + 10),
           st="bracket", decor=True)
    p.text(xs[6], y + ch + 14, 400, 20, "lookahead：起草器额外写的 K 槽", "subtitle")

    y2 = y + ch + 60
    p.text(56, y2 + 14, 260, 22, "<b>验证结果：只接受 1 个</b>", "text")
    strip(y2, [
        (xs[2], "x 接受", "cloudp", ""), (xs[3], "d1 接受", "cloudd", ""),
        (xs[4], "d2 被拒", "fail", ""), (xs[5], "d3 作废", "fail", "dashed=1;"),
        (xs[6], "L1 脏", "data", "dashed=1;"), (xs[7], "L2 脏", "data", "dashed=1;"),
        (xs[8], "L3 脏", "data", "dashed=1;"),
    ])
    varrow(p, xs[4] + cw // 2, y + ch, y2, role="fail")
    p.text(xs[2], y2 + ch + 8, 700, 20,
           "num_rejected = 3 − 1 = 2 → num_computed_tokens −= 2（只退计数，不擦 KV）", "subtitle")

    y3 = y2 + ch + 56
    p.text(56, y3 + 14, 260, 22, "<b>下一轮：同槽覆盖</b>", "text")
    strip(y3, [
        (xs[2], "新 x'", "cloudp", ""), (xs[3], "新 d1'", "cloudd", ""),
        (xs[4], "新 d2'", "cloudd", ""), (xs[5], "新 d3'", "cloudd", ""),
        (xs[6], "新 L1", "data", "dashed=1;"), (xs[7], "新 L2", "data", "dashed=1;"),
        (xs[8], "新 L3", "data", "dashed=1;"),
    ])
    varrow(p, xs[4] + cw // 2, y2 + ch, y3, role="data")
    p.text(xs[2], y3 + ch + 8, 760, 20,
           "positions 从回退后的位置重算 → compute_slot_mapping 得到同一批槽位 → 新 KV 覆盖旧的",
           "subtitle")
    y = y3 + ch + 66

    # ---- 2. 四笔账 ----------------------------------------------------------
    sec(p, y, "第二步：四笔账（每笔一行代码）")
    y1 = panel(p, X, y, 340, "① 分配", [
        "allocate_slots(num_new_tokens=1+K, num_lookahead_tokens=K)",
        "不预留 lookahead → 起草器写越界或被迫临时扩容。",
        "scheduler.py:741-745；vllm.py:633-658",
    ], "data")
    y2 = panel(p, X + 358, y, 340, "② 补齐", [
        "新请求补到 1+K 行，草案位填 -1。",
        "预算不够时宁可这一轮不排，也不排「不补齐」的（保整图形状）。",
        "scheduler.py:1063-1099、:1330-1334",
    ], "edge")
    y3 = panel(p, X + 716, y, 340, "③ 回退", [
        "num_rejected = 草案数 − 接受数；num_computed_tokens −= num_rejected。",
        "异步调度下 num_output_placeholders 一起退。",
        "scheduler.py:2047-2059",
    ], "fail")
    y4 = panel(p, X + 1074, y, 350, "④ 写回", [
        "request.spec_token_ids = 新草案，下一轮 ① 用。",
        "结构化输出会按语法裁剪并用 -1 补齐。",
        "scheduler.py:2468-2487、:2489-2524",
    ], "cloudd")
    y = max(y1, y2, y3, y4) + 44

    # ---- 3. 两个补充 --------------------------------------------------------
    sec(p, y, "第三步：两个补充")
    y1 = panel(p, X, y, 700, "为什么不用擦数据", [
        "slot_mapping 是由 positions 算出来的（gpu_model_runner.py:2196-2209）。",
        "计数回退后，下一轮 positions 回到被拒位置，compute_slot_mapping 算出<b>同一批槽位</b>，"
        "新数据直接覆盖旧数据——脏数据自愈，零额外开销。",
    ], "cloudd")
    y2 = panel(p, X + 730, y, 694, "异步调度：先乐观，后校正", [
        "异步模式下调度器不等 worker 回报，先按「全部接受」推进账本。",
        "worker 回来后按真实接受数校正：correct_spec_decode_token_counts"
        "（gpu_model_runner.py:1556 起；V2 叫 postprocess_num_computed_tokens，gpu/model_runner.py:2230）。",
        "所以异步路径下「回退」发生在 worker 与调度器两处，别只找一处。",
    ], "neutral")
    y = max(y1, y2) + 30

    y = bridge(p, y, "本页交接：V1 的全链路到这里就齐了。下一页（⑩）把 V2（Model Runner V2）"
                     "并排摆出来：它换了一套 speculator，却多出了「多模块 MTP」与「自适应验证」。") + 30
    y = anchors(p, y, [
        "分配与 lookahead：vllm/v1/core/sched/scheduler.py:741-745；vllm/config/vllm.py:633-658",
        "补齐到 1+K 与 -1 填充：vllm/v1/core/sched/scheduler.py:1063-1099、:1330-1334",
        "回退与指标：vllm/v1/core/sched/scheduler.py:2041-2066；写回草案 :2468-2524",
        "slot_mapping 由 positions 算出：vllm/v1/worker/gpu_model_runner.py:2196-2209",
        "异步校正：vllm/v1/worker/gpu_model_runner.py:1556（correct_spec_decode_token_counts）；"
        "V2：vllm/v1/worker/gpu/model_runner.py:2230",
        "draft 自己的 KV group：vllm/v1/spec_decode/llm_base_proposer.py:1327-1347、:1698-1719",
    ]) + 30
    y = concl(p, y,
              "<b>一句话记住这一页：</b>被拒的 KV <b>不擦、不释放</b>，只把「算到哪了」的计数退回去，"
              "下一轮覆盖同一批槽位；代价是分配时要多留 <b>K 个 lookahead 槽</b>——"
              "<b>这就是开 MTP 会让可用 KV 变少的原因之一。</b>") + 34
    legend(p, y)
