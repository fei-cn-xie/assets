"""② MTP 层内部结构：h + 下一个 token → 再下一个 token。"""
from common import (X, head, sec, kbox, panel, concl, anchors, bridge, legend,
                    harrow, varrow, poly, lane)
from dg import Doc

TITLE = "② MTP 层内部结构：把「h + 下一个 token」变成「再下一个 token」"
SUB = ("一句话：MTP 层 = <b>enorm/hnorm 两个归一化 + eh_proj 把两份向量压回 H 维 + 一层与 target 同构的 decoder layer</b>；"
       "出 logits 用的是 target 的 lm_head（共享），回灌给下一步的是 <b>过 final norm 之前</b> 的那份隐状态。")


def build(doc: Doc) -> None:
    p = doc.page("② MTP 层结构", pw=1560, ph=1900)
    y0 = head(p, TITLE, SUB) + 44
    sec(p, y0, "一张图：上排是 target 的一次前向，下排是 MTP 起草层的一次前向（DeepSeek 为例）")

    # ---- 上排：target --------------------------------------------------------
    p.box(X, y0, 1424, 104, "", "lane", "proc2")
    p.text(X + 10, y0 + 5, 900, 20, "<b>Target 主模型（每步 1 次前向）</b>", "text_b")
    ty, th = y0 + 34, 58
    t1, _ = kbox(p, 56, ty, 210, "input_ids [T]", extra="上轮接受的 token + 本步草案",
                 role="client", h=th)
    t2, _ = kbox(p, 296, ty, 250, "embed_tokens", extra="MTP 复用同一份权重",
                 role="cloudp", h=th)
    t3, _ = kbox(p, 576, ty, 330, "layers[0 … N-1]  × N", anchor="deepseek_v2.py",
                 role="cloudp", h=th)
    t4, _ = kbox(p, 936, ty, 200, "final RMSNorm", anchor="deepseek_v2.py:1589",
                 role="cloudp", h=th)
    t5, _ = kbox(p, 1166, ty, 270, "h  [T, H]", extra="末层、已过 final norm",
                 role="data", h=th)
    for x1, x2 in ((266, 296), (546, 576), (906, 936), (1136, 1166)):
        harrow(p, x1, x2, ty + th // 2, role="data")

    # ---- 下排：MTP 层 --------------------------------------------------------
    b = y0 + 150
    p.box(X, b, 1424, 790, "", "lane", "proc1")
    p.text(X + 10, b + 5, 900, 20,
           "<b>MTP 起草层 DeepSeekMultiTokenPredictorLayer（K 次前向：首步 1+K 行，之后每步 1 行）</b>",
           "text_b")

    r1, _ = kbox(p, 480, b + 50, 300, "embed(t+1)  [T, H]",
                 extra="id 左移一位：位置 i 喂 t_{i+1}",
                 anchor="llm_base_proposer.py:847-850", role="data", h=58)
    r2, _ = kbox(p, 480, b + 138, 300, "enorm = RMSNorm(H)",
                 anchor="deepseek_mtp.py:80, :119", role="cloudd", h=48)
    r3, _ = kbox(p, 830, b + 50, 300, "previous_hidden_states  [T, H]",
                 extra="首步 = target 的 h；之后 = 上一步 MTP 的输出",
                 role="data", h=58)
    r4, _ = kbox(p, 830, b + 138, 300, "hnorm = RMSNorm(H)",
                 anchor="deepseek_mtp.py:81, :120", role="cloudd", h=48)
    r5, _ = kbox(p, 480, b + 216, 650, "cat([e, h], dim=-1) → [T, 2H]",
                 anchor="deepseek_mtp.py:122-124", role="data", h=48)
    r6, _ = kbox(p, 630, b + 294, 350, "eh_proj = Linear(2H → H, bias=False)",
                 anchor="deepseek_mtp.py:82", role="cloudd", h=48)
    r7, _ = kbox(p, 600, b + 372, 410, "mtp_block = DeepseekV2DecoderLayer",
                 extra="MLA 自注意力 + MoE（与 target 的层同构）",
                 anchor="deepseek_mtp.py:101-106, :126-130", role="cloudd", h=70)
    kv, _ = kbox(p, 440, b + 372, 130, "draft KV", extra="独立 group",
                 role="data", st="cylinder", h=70)
    r8, _ = kbox(p, 630, b + 472, 350, "+ residual → pre-final-norm hidden [T, H]",
                 anchor="deepseek_mtp.py:131", role="data", h=48)
    r9, _ = kbox(p, 630, b + 550, 350, "shared_head.norm = RMSNorm(H)",
                 anchor="deepseek_mtp.py:59, :139", role="cloudd", h=48)
    r10, _ = kbox(p, 630, b + 628, 350, "shared_head.head = target 的 lm_head",
                  extra="运行时换成同一份权重", anchor="llm_base_proposer.py:1568-1584",
                  role="cloudd", h=58)
    r11, _ = kbox(p, 630, b + 714, 350, "logits [T, V] → 草案 token",
                  extra="默认 argmax；可按温度采样",
                  anchor="deepseek_mtp.py:221-231", role="cloudd", h=58)

    # target → MTP 的两条输入
    poly(p, [(421, ty + th), (421, y0 + 122), (630, y0 + 122), (630, b + 50)], role="data")
    p.text(436, y0 + 98, 190, 20, "同一份 embedding", "subtitle")
    poly(p, [(1301, ty + th), (1301, y0 + 122), (980, y0 + 122), (980, b + 50)], role="data")
    p.text(1000, y0 + 98, 300, 20, "h（末层、已过 final norm）", "subtitle")

    # 层内主链
    varrow(p, 630, b + 108, b + 138, role="data")
    varrow(p, 980, b + 108, b + 138, role="data")
    varrow(p, 630, b + 186, b + 216, role="data")
    varrow(p, 980, b + 186, b + 216, role="data")
    varrow(p, 805, b + 264, b + 294, role="data")
    varrow(p, 805, b + 342, b + 372, role="data")
    p.edge(src_pt=(600, b + 407), dst_pt=(570, b + 407), st="arrow", role="data",
           extra_style="startArrow=block;")
    varrow(p, 805, b + 442, b + 472, role="data")
    varrow(p, 805, b + 520, b + 550, role="data")
    varrow(p, 805, b + 598, b + 628, role="data")
    varrow(p, 805, b + 686, b + 714, role="data")

    # 回灌边
    poly(p, [(980, b + 496), (1160, b + 496), (1160, b + 79), (1130, b + 79)],
         role="data", st="arrow_dash")
    p.text(1000, b + 502, 330, 20, "回灌：作为下一步的 previous_hidden_states", "subtitle")

    # 左侧步骤标号（把空着的左半边用起来）
    for sy, txt in (
        (b + 50, "① 两路输入：下一个 token 的 embedding + 当前隐状态"),
        (b + 138, "② 各自 RMSNorm"),
        (b + 216, "③ 拼接成 2H 维"),
        (b + 294, "④ 线性压回 H 维"),
        (b + 372, "⑤ 过一层 decoder layer（读 / 写自己的 KV）"),
        (b + 472, "⑥ 残差相加（过 final norm 之前）"),
        (b + 550, "⑦ final norm"),
        (b + 628, "⑧ target 的 lm_head（共享）"),
        (b + 714, "⑨ 采样成草案 token"),
    ):
        p.text(56, sy + 14, 380, 22, f"<b>{txt}</b>", "text")

    # 右侧两块说明
    y1 = panel(p, 1190, b + 50, 250, "共享什么、不共享什么", [
        "① embedding 与 lm_head 与 target <b>共享</b>同一份权重（省显存）",
        "② KV <b>不共享</b>：MTP 层有自己的 KV cache group",
        "③ 位置 0 的 embedding 置零（:118）",
        "④ V3.2 的 topk_indices_buffer 也共享",
    ], "neutral")
    panel(p, 1190, y1 + 20, 250, "选层：哪一层跑这一步", [
        "layers[N + spec_step_idx % num_mtp_layers]",
        "V1 不传 spec_step_idx → 恒跑第 0 层（K 次）",
        "V2 多模块：每步传 step → 逐层各跑一次",
    ], "cloudd")

    y = b + 790 + 30
    y = bridge(p, y, "本页交接：结构清楚了，下一页（③）看这些权重是怎么从 checkpoint 名字变成模块参数的，"
                     "以及「共享」到底是在加载期还是运行期做的。") + 30
    y = anchors(p, y, [
        "层内前向：vllm/model_executor/models/deepseek_mtp.py:108-139"
        "（:118 位置 0 置零；:119-124 enorm/hnorm/cat/eh_proj；:126-131 mtp_block + residual；:139 返回元组）",
        "选层与 logits：同文件 :146-160（层号 = num_hidden_layers + i）、:202-219（% num_mtp_layers）、:221-231",
        "target 的 h（已过 final norm）：vllm/model_executor/models/deepseek_v2.py:1589-1592",
        "共享 embedding / lm_head / topk 缓冲：vllm/v1/spec_decode/llm_base_proposer.py:1475-1510、:1555-1584、:1586-1600",
        "draft KV 独立成组：vllm/v1/spec_decode/llm_base_proposer.py:1327-1347、:1698-1719",
        "首步输入（id 左移、末位换 next_token）：vllm/v1/spec_decode/llm_base_proposer.py:837-857",
        "其它模型同构但细节不同：glm4_moe_mtp.py:90-95（同名三件套）、:106-128（返回单张量）；"
        "qwen3_next_mtp.py:79-87、:107-113（fc / pre_fc_norm_*）、:205-209（顶层 lm_head）",
    ]) + 30
    y = concl(p, y,
              "<b>一句话记住这一页：</b>MTP 层吃两份向量——<b>下一个 token 的 embedding</b> 与 <b>当前步的隐状态</b>，"
              "各自归一化后拼接、压回 H 维、过一层 decoder layer；"
              "<b>出 logits 与回灌用的是两份不同的隐状态（过 final norm 之后 / 之前）。</b>") + 34
    legend(p, y)
