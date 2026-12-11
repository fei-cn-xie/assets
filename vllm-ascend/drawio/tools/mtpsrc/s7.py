"""⑦ 起草器逻辑：propose() 的首步 + K−1 次循环。"""
from common import (X, head, sec, panel, concl, anchors, bridge, legend, vchain, poly)
from dg import Doc

TITLE = "⑦ 起草器逻辑：propose() 的首步与 K−1 次循环"
SUB = ("一句话：<b>首步</b>把 target 的输入「左移一位」喂给 MTP 层，一次算出全部 1+K 行；"
       "<b>之后每步只喂 1 行</b>（上一步的草案 token + 回灌的 hidden），串行 K−1 次，"
       "最后 stack 成 [B, K]。V1 里这 K 次跑的是<b>同一个 MTP 层</b>。")


def cell_of(p, cid):
    return next(c for c in p.cells if c.id == cid)


def build(doc: Doc) -> None:
    p = doc.page("⑦ 起草器逻辑", pw=1560, ph=1700)
    y = head(p, TITLE, SUB) + 44

    # ---- 左：首步 -----------------------------------------------------------
    sec(p, y, "左：首步（输入形状与 target 相同，1+K 行）", w=560)
    left = [
        ("propose() 入口", "llm_base_proposer.py:515-534",
         "K、target_token_ids、target_positions、target_hidden_states、next_token_ids、cad",
         "cloudd"),
        ("set_inputs_first_pass", ":837-857",
         "input_ids 左移一位；每请求末位换成 next_token_ids；hidden 缓冲 = target 的 h；positions 不变",
         "cloudd"),
        ("build_per_group_and_layer_attn_metadata", ":570-572、:991-1003",
         "draft 层的 attention metadata（KV group 独立）", "neutral"),
        ("_determine_batch_execution_and_padding", ":574-576",
         "按 cudagraph 桶补齐到 num_input_tokens", "neutral"),
        ("MTP forward #0", ":593-608",
         "model(input_ids, positions, hidden_states, inputs_embeds)", "cloudd"),
        ("解包 (logits_hidden, feedback_hidden)", ":604-608、:1005-1018",
         "DeepSeekMTPModel 等返回元组；其余 MTP 单张量两用", "data"),
        ("sample_hidden_states = logits_hidden[token_indices_to_sample]", ":618",
         "", "data"),
    ]
    lids, ly = vchain(p, X, y, 560, left, gap=26)
    yl = panel(p, X, ly + 26, 560, "早退分支", [
        "K == 0：前向照跑（让 draft 的 KV 跟上），返回空张量（:623-629）。",
        "K == 1：采 1 个就直接返回（:632-640），不进循环。",
    ], "neutral")

    # ---- 右：循环 -----------------------------------------------------------
    sec(p, y, "右：K−1 次循环（每请求 1 行查询）", x=640, w=780)
    right = [
        ("input_ids = 上一步的草案 token", ":696", "", "data"),
        ("_update_positions_dependent_metadata", ":703-710、:779-818",
         "positions +1；slot_mapping 指向新槽；seq_lens 减被拒数（:687-688）", "neutral"),
        ("重建 attn_metadata（draft_index = step + 1）", ":715-720", "", "neutral"),
        ("写缓冲：input_ids / hidden_states（回灌）", ":723-724", "", "data"),
        ("MTP forward #i", ":749-762", "", "cloudd"),
        ("hidden 回灌 + 采样 + append", ":764-771", "", "cloudd"),
        ("torch.stack → draft_token_ids [B, K]", ":774-777", "", "data"),
    ]
    rids, ry = vchain(p, 640, y, 780, right, gap=26)

    # 首步 → 循环；循环回边
    c7, ra = cell_of(p, lids[6]), cell_of(p, rids[0])
    poly(p, [(c7.x + c7.w, c7.y + c7.h / 2), (618, c7.y + c7.h / 2),
             (618, ra.y + ra.h / 2), (ra.x, ra.y + ra.h / 2)],
         role="http", label="K > 1")
    rf = cell_of(p, rids[5])
    poly(p, [(rf.x + rf.w, rf.y + rf.h / 2), (1440, rf.y + rf.h / 2),
             (1440, ra.y + ra.h / 2), (ra.x + ra.w, ra.y + ra.h / 2)],
         role="http", st="arrow_dash")
    # 「再来一次」放在 f 与 stack 之间的 26px 空隙里（x 避开中间的竖直箭头）
    p.text(1300, rf.y + rf.h + 3, 110, 20, "再来一次", "subtitle")

    y = max(yl, ry) + 44

    # ---- 三个细节 -----------------------------------------------------------
    sec(p, y, "三个容易搞错的细节")
    y1 = panel(p, X, y, 460, "① 为什么每步只喂 1 行", [
        "首步已经用 target 的 1+K 行把「每个位置的下一 token 分布」都算出来了。",
        "起草第 2 个及以后的 token 时，只需要<b>上一行</b>的输出：所以每请求 1 行 query。",
        "K 次小前向是串行的，但每次 batch 很小。",
    ], "cloudd")
    y2 = panel(p, X + 482, y, 460, "② 回灌的是哪一份 hidden", [
        "DeepSeekMTP 返回 (pre-norm hidden, shared_head(pre-norm))：",
        "<b>前者</b>回灌给下一步当 previous_hidden_states；",
        "<b>后者</b>过 lm_head 出 logits。两者各只过一次 final norm（deepseek_mtp.py:135-139）。",
    ], "data")
    y3 = panel(p, X + 964, y, 460, "③ 草案怎么采样", [
        "默认 <b>argmax</b>（:441-451）。",
        "只有 rejection_sample_method='standard' 且 draft_sample_method='probabilistic' 时，"
        "才按温度采样并留下 draft_probs（:481-510），供随机拒绝采样用。",
    ], "neutral")
    y = max(y1, y2, y3) + 30

    y = bridge(p, y, "本页交接：草案生成完了，下一页（⑧）看主模型怎么「验收」它——"
                     "拒绝采样的两条分支、被拒位怎么补、为什么输出分布不变。") + 30
    y = anchors(p, y, [
        "propose 主体：vllm/v1/spec_decode/llm_base_proposer.py:515-777"
        "（首步 :558-618；早退 :623-640；循环 :692-771；输出 :774-777）",
        "输入准备：同文件 :820-857（首步）、:779-818（positions/slot/seq_lens 更新）、"
        ":960-989（model kwargs）、:991-1003（attn metadata）、:1104-1161（padded 批）",
        "草案采样：同文件 :441-451（argmax）、:453-510（按温度 + draft_probs）",
        "元组契约：同文件 :1005-1018；模型侧 vllm/model_executor/models/deepseek_mtp.py:135-139",
        "谁调用：vllm/v1/worker/gpu_model_runner.py:4625-4639、:5020-5297（target hidden 的取法 :5208-5268）",
        "V1 不传 spec_step_idx（kwargs 只有 :735-741 / :981-987）→ deepseek_mtp.py:212-213 恒选第 0 层",
    ]) + 30
    y = concl(p, y,
              "<b>一句话记住这一页：</b>起草 = <b>一次「左移一位」的批量前向 + K−1 次单行前向</b>；"
              "每次把「上一步的 token」和「上一步的 hidden」喂回去，"
              "<b>同一层权重被重复使用 K 次</b>——所以 K 越大，后面的草案越不准。") + 34
    legend(p, y)
