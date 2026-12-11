"""⑧ 验证逻辑：拒绝采样（RejectionSampler）。"""
from common import X, head, sec, kbox, panel, concl, anchors, bridge, legend, harrow
from dg import Doc

TITLE = "⑧ 验证逻辑：拒绝采样——主模型自己当裁判"
SUB = ("一句话：<b>bonus 行先采 → target 行过采样约束 → 逐位判定（贪心 / 随机）→ 被拒位补一个 recovered token</b>；"
       "输出是定长的 [B, K+1]，空位填 -1。判定只用 <b>target 自己的概率</b>，所以输出分布不变。")


def build(doc: Doc) -> None:
    p = doc.page("⑧ 验证：拒绝采样", pw=1560, ph=1700)
    y = head(p, TITLE, SUB) + 44

    # ---- 1. 主流程 ----------------------------------------------------------
    sec(p, y, "第一步：forward() 的五步（横向）")
    bw, gap = 262, 28
    steps = [
        ("输入", "logits [N+B, V]<br>draft_probs [N, V]<br>SpecDecodeMetadata", "data"),
        ("① bonus 行先采", "self.sampler(logits[bonus_logits_indices])<br>rejection_sampler.py:148-162",
         "cloudp"),
        ("② target 行过约束", "apply_logits_processors<br>+ apply_sampling_constraints<br>:167-186", "cloudp"),
        ("③ rejection_sample", "两个 Triton kernel：<br>贪心 / 随机<br>:188-200、:719、:822", "cloudp"),
        ("④ 输出 [B, max_spec_len+1]", "空位填 -1；parse_output 去掉<br>:441-446、:286-302", "data"),
    ]
    ids = []
    for i, (t, a, r) in enumerate(steps):
        cid, hh = kbox(p, X + i * (bw + gap), y, bw, t, anchor=a, role=r, min_h=86)
        ids.append((cid, hh))
        if i:
            harrow(p, X + i * (bw + gap) - gap + 4, X + i * (bw + gap) - 4,
                   y + ids[0][1] // 2, role="http")
    y += ids[0][1] + 44

    # ---- 2. 两条分支 --------------------------------------------------------
    sec(p, y, "第二步：③ 里按「这个请求是不是贪心」分成两条 kernel")
    y1 = panel(p, X, y, 700, "贪心（temperature = 0）", [
        "逐位：<b>token_id = target 的 argmax</b>；<b>rejected = 草案 ≠ target_argmax</b>（:760-761）。",
        "被拒的那一位直接输出 target 的 argmax，后面的草案全部作废。",
        "全中 → 追加 bonus token（:767-773）。",
        "本质：取「草案」与「target 真实输出」的最长公共前缀。",
    ], "cloudp")
    y2 = panel(p, X + 730, y, 694, "随机（temperature > 0）", [
        "每位取 u ~ U[0,1)：<b>accepted = p_draft > 0 且 p_target / p_draft ≥ u</b>（:864-877）。",
        "被拒 → 用 <b>recovered token</b>：从 max(p_t − p_d, 0) 归一化后按 Gumbel-max 采（:1054-1074）。",
        "全中 → 追加 bonus token（:887-893）。",
        "接受 + 补位合起来，输出分布严格等于 target 的分布（论文 arXiv:2211.17192，:47-48）。",
    ], "cloudp")
    y = max(y1, y2) + 44

    # ---- 3. 三条边界 --------------------------------------------------------
    sec(p, y, "第三步：三个必须知道的边界（代码里都有专门处理）")
    y1 = panel(p, X, y, 460, "① padding 的位置（草案 = -1）", [
        "调度器为保住整图形状会给新请求填 -1。",
        "随机核里 draft_token_id < 0 → 直接判拒绝（:857-859）；贪心核同理（:752-758）。",
    ], "fail")
    y2 = panel(p, X + 482, y, 460, "② 草案没有概率（ngram 等）", [
        "draft_probs 为 None 时令 <b>p_draft = 1</b>（:864-865），",
        "接受条件退化成 u ≤ p_target：target 觉得够可能就收。",
        "补位时用 p_target 并排除草案 token 本身（:1037-1042）。",
    ], "fail")
    y3 = panel(p, X + 964, y, 460, "③ p_draft = 0", [
        "理论上不会发生，但除法会出 inf / NaN。",
        "代码显式要求 draft_prob > 0，否则判拒绝（:875-877）。",
    ], "fail")
    y = max(y1, y2, y3) + 44

    # ---- 4. 为什么无损 ------------------------------------------------------
    y = panel(p, X, y, 1424, "第四步：为什么「换了输出分布」的担心是多余的（三层直觉）", [
        "① <b>草案只是提议</b>：它不决定输出，只决定「我们多看几个位置」。",
        "② <b>接受有概率上限</b>：p_target / p_draft 小的地方（target 不喜欢的 token）难被接受；比值 ≥ 1 的地方必然接受。",
        "③ <b>拒绝处补位</b>：从 max(p_t − p_d, 0) 重采，正好补上「草案少给的那部分概率质量」。",
        "所以最终分布 = 直接用 target 分布采样；<b>变的只是速度，不是质量</b>。",
    ], "neutral") + 30

    y = bridge(p, y, "本页交接：验证裁掉了被拒的草案，但那些位置的 KV 已经写进缓存了。"
                     "下一页（⑨）算这笔账：槽位怎么留、计数怎么退、为什么不用擦数据。") + 30
    y = anchors(p, y, [
        "入口与术语表：vllm/v1/sample/rejection_sampler.py:45-66、:107-216（bonus :148-162；约束 :167-186；"
        "rejection_sample :188-200、:407-516）",
        "贪心核：vllm/v1/sample/rejection_sampler.py:719-773（:760-761 判定；:767-773 bonus）",
        "随机核：vllm/v1/sample/rejection_sampler.py:822-893（:857-859 padding；:864-865 无草案概率；"
        ":864-877 判定；:880-882 recovered；:887-893 bonus）",
        "recovered token：vllm/v1/sample/rejection_sampler.py:1020-1077（:1054 残差；:1058-1074 Gumbel-max）",
        "输出与去 -1：vllm/v1/sample/rejection_sampler.py:441-446、:286-302（parse_output）",
        "调用方：vllm/v1/worker/gpu_model_runner.py:3669-3688、:3763-3772",
    ]) + 30
    y = concl(p, y,
              "<b>一句话记住这一页：</b>验证的裁判是 <b>target 自己的概率</b>——贪心比 argmax、随机比 p_t ÷ p_d，"
              "被拒后从残差补位；<b>输出永远是定长 [B, K+1] + -1 填充</b>，"
              "所以整图形状不变，代价是「空位」由 parse_output 收尾。") + 34
    legend(p, y)
