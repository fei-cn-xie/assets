"""① MTP 是什么：让一次前向多产出几个 token。"""
from common import X, W, head, sec, panel, concl, anchors, bridge, legend, table, harrow
from dg import Doc

TITLE = "① MTP 是什么：让一次前向多产出几个 token"
SUB = ("一句话：<b>MTP = 模型自带的「多 token 预测」头</b>。推理时拿它当起草者（draft）：先猜 K 个，"
       "再让主模型<b>一次前向</b>全部验证——猜对的直接收下，猜错的从错处截断。")


def build(doc: Doc) -> None:
    p = doc.page("① MTP 是什么", pw=1560, ph=1700)
    y = head(p, TITLE, SUB) + 44

    # ---- 1. 两个意思 --------------------------------------------------------
    sec(p, y, "第一步：「MTP」这个词有两个意思，别混")
    ya = panel(p, X, y, 700, "训练期：多 token 预测辅助头", [
        "在训练时额外挂 1~n 个预测头，每个头预测未来第 2、3… 个 token（DeepSeek-V3 风格）。",
        "作用：训练信号更密；顺手留下一个推理期可以拿来起草的头。",
        "权重就存在<b>同一份 checkpoint</b> 里：DeepSeek 叫 <font style=\"font-size:9px\">"
        "model.layers.{N}.*</font>，N = <font style=\"font-size:9px\">num_hidden_layers</font>。",
    ], "neutral")
    yb = panel(p, X + 730, y, 694, "推理期：用这个头起草 + 主模型验证（本册讲的）", [
        "把 MTP 层当 drafter：吃主模型的隐状态，自回归地猜出 K 个 token。",
        "主模型把这 K 个草案拼进输入，<b>一次前向</b>算出 K 行验证 logits + 1 行 bonus。",
        "逐位比对：一致就接受，不一致就截断——所以它只是「更快」，不是「更差」。",
    ], "cloudd")
    y = max(ya, yb) + 44

    # ---- 2. 槽位示意 --------------------------------------------------------
    sec(p, y, "第二步：一次带 MTP 的 step，槽位长这样（以 K=3 为例）")
    cy, ch = y, 50
    cells = [
        (56, 130, "t1 已确认", "client", ""),
        (196, 130, "t2 已确认", "client", ""),
        (336, 130, "t3 已确认", "client", ""),
        (506, 170, "x 本步新 token", "cloudp", ""),
        (686, 130, "d1 草案", "cloudd", ""),
        (826, 130, "d2 草案", "cloudd", ""),
        (966, 130, "d3 草案", "cloudd", ""),
        (1136, 170, "bonus（虚位）", "cloudp", "dashed=1;"),
    ]
    for x, w, t, role, extra in cells:
        p.box(x, cy, w, ch, f"<b>{t}</b>", "box_center", role, extra_style=extra)
    p.edge(src_pt=(506, cy + ch + 10), dst_pt=(1096, cy + ch + 10), st="bracket", decor=True)
    p.text(506, cy + ch + 14, 590, 20,
           "target 一次前向的查询行 = 1 + K 行（每行都要写 KV）", "subtitle")
    p.text(56, cy + ch + 14, 430, 20, "已确认的上下文（KV 已在缓存里）", "subtitle")
    p.text(1136, cy + ch + 14, 300, 20, "全中时白送 1 个（只按 target 分布采）", "subtitle")
    oy = cy + ch + 46
    p.box(506, oy, 200, 44, "<b>接受 → 白拿 1 个</b>", "box_center", "cloudd")
    p.box(716, oy, 260, 44, "<b>被拒 → 从这里截断，后面作废</b>", "box_center", "fail")
    p.box(986, oy, 320, 44, "<b>全中 → 追加 bonus，共 K+1 个</b>", "box_center", "cloudp")
    y = oy + 44 + 44

    # ---- 3. 三个量 ----------------------------------------------------------
    sec(p, y, "第三步：三个必须记住的量")
    y1 = panel(p, X, y, 460, "K = num_speculative_tokens", [
        "想要几个草案。K 越大越不准、验证越贵。",
        "vLLM 在 K>1 时会打一条官方告警（同一层要跑多次）。",
        "常用 1~3。",
    ], "cloudd")
    y2 = panel(p, X + 482, y, 460, "1+K = uniform_decode_query_len", [
        "解码时每个请求的查询行数。",
        "调度器按它给新请求补 -1 占位，好保住整图形状。",
    ], "edge")
    y3 = panel(p, X + 964, y, 460, "平均接受长度 = 1 + 接受数/草案数", [
        "唯一核心指标（含 bonus 的口径）。",
        "经验：>2.5 可以加 K，<1.3 不如关掉。",
    ], "cloudp")
    y = max(y1, y2, y3) + 44

    # ---- 4. 代码里的名字 ----------------------------------------------------
    sec(p, y, "第四步：这套概念在 vLLM 里分别叫什么")
    rows = [
        ["草案个数 K", "num_speculative_tokens", "vllm/config/speculative.py:381"],
        ["开关", "--speculative-config '{\"method\":\"mtp\", …}'",
         "vllm/config/speculative.py:1121-1143"],
        ["MTP 层数", "num_nextn_predict_layers → n_predict",
         "speculative.py:672-681；deepseek_mtp.py:146-147"],
        ["起草器（V1）", "EagleProposer（基类 SpecDecodeBaseProposer）",
         "gpu_model_runner.py:682-687；llm_base_proposer.py:515"],
        ["起草器（V2）", "MTPSpeculator / MultiModuleMTPSpeculator",
         "v1/worker/gpu/spec_decode/__init__.py:41-50"],
        ["验证器", "RejectionSampler", "v1/sample/rejection_sampler.py:107-216"],
        ["指标", "SpecDecodingStats / SpecDecodingLogging",
         "v1/spec_decode/metrics.py:17-136"],
    ]
    y = table(p, X, y, [("概念", 230), ("代码里的名字", 640), ("位置（vllm/…）", 554)],
              rows, font=10) + 30

    y = bridge(p, y, "本页交接：概念只有这些。下一页（②）钻进 MTP 层内部，"
                     "看它怎么把「主模型的隐状态 + 下一个 token」变成「再下一个 token 的分布」。") + 30
    y = anchors(p, y, [
        "K 与 1+K：vllm/config/speculative.py:381；vllm/config/vllm.py:660-679",
        "MTP 归入 eagle 家族（use_eagle）：vllm/config/speculative.py:1909-1913",
        "V1 起草：vllm/v1/worker/gpu_model_runner.py:682-687 → "
        "vllm/v1/spec_decode/llm_base_proposer.py:515-777",
        "V2 起草：vllm/v1/worker/gpu/spec_decode/__init__.py:41-50",
        "验证（论文 arXiv:2211.17192）：vllm/v1/sample/rejection_sampler.py:47-48、:107-216",
        "指标：vllm/v1/spec_decode/metrics.py:107-136",
        "行号按本仓当前检出（vllm 81346b242c）写，上游更新后会漂移；翻不到就按函数名搜。",
    ]) + 30
    y = concl(p, y,
              "<b>一句话记住这一页：</b>推理期的 MTP = 「模型自己的头起草 K 个 → 主模型一次前向验证 → "
              "接受多少推进多少」。<b>它不改输出分布，只改一次前向能推进几个 token。</b>") + 34
    legend(p, y)
