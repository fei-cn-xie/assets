"""⑤ 代码架构：一次带 MTP 的 step 里，谁和谁说话。"""
from common import (X, head, sec, kbox, concl, anchors, bridge, legend, table,
                    harrow, varrow, poly)
from dg import Doc

TITLE = "⑤ 代码架构：一次 step 里谁和谁说话"
SUB = ("一句话：五类组件——<b>调度器、执行器（Model Runner）、主模型、拒绝采样器、MTP 起草器</b>；"
       "它们之间只传四样东西：<b>草案 token、隐状态、logits、接受后的 token</b>。"
       "本页按 V1 画，V2 的对应物见页底表。")


def build(doc: Doc) -> None:
    p = doc.page("⑤ 代码架构", pw=1560, ph=1700)
    y0 = head(p, TITLE, SUB) + 44
    sec(p, y0, "一张图：横向是组件，纵向是时间（自上而下）；黄框是数据，橙/绿框是算力")

    row1 = y0 + 50
    row2 = row1 + 100
    row3 = row2 + 100
    row4 = row3 + 100
    row5 = row4 + 100
    row6 = row5 + 100
    lane_h = row6 + 70 + 30 - y0
    lanes = [
        (36, 300, "调度面 Scheduler / EngineCore", "proc1"),
        (356, 320, "执行面 GPUModelRunner（V1）", "proc2"),
        (696, 250, "Target 主模型", "proc4"),
        (966, 250, "验证 RejectionSampler", "proc5"),
        (1240, 220, "MTP 起草 Drafter", "proc3"),
    ]
    for x, w, title, role in lanes:
        p.box(x, y0, w, lane_h, "", "lane", role)
        p.text(x + 10, y0 + 5, w - 20, 20, f"<b>{title}</b>", "text_b")

    H = 70
    # 调度面
    a1, _ = kbox(p, 46, row1, 280, "Scheduler.schedule()",
                 extra="排 1+K 行；填 scheduled_spec_decode_tokens；allocate_slots(+K lookahead)",
                 anchor="scheduler.py:663-681、:823-839、:741-745", role="edge", h=H)
    a2, _ = kbox(p, 46, row2, 280, "SchedulerOutput",
                 extra="scheduled_spec_decode_tokens: {req: [d1, d2, d3]}",
                 anchor="output.py:340-343", role="data", h=58)
    a3, _ = kbox(p, 46, row4, 280, "Scheduler.update_from_output()",
                 extra="接受数；回退 num_computed_tokens；记指标",
                 anchor="scheduler.py:2041-2066", role="edge", h=H)
    a4, _ = kbox(p, 46, row6, 280, "Scheduler.update_draft_token_ids()",
                 extra="request.spec_token_ids = 新草案",
                 anchor="scheduler.py:2468-2487", role="edge", h=H)
    # 执行面
    b1, _ = kbox(p, 366, row2, 300, "_update_states / _prepare_inputs",
                 extra="草案写进 token_ids_cpu；positions = 已算 + 行号；slot_mapping",
                 anchor="gpu_model_runner.py:1521-1533、:2196-2209", role="neutral", h=H)
    b2, _ = kbox(p, 366, row3, 300, "_calc_spec_decode_metadata",
                 extra="SpecDecodeMetadata：logits / target / bonus 三组索引",
                 anchor="gpu_model_runner.py:2833-2906", role="data", h=H)
    b3, _ = kbox(p, 366, row4, 300, "_bookkeeping_sync",
                 extra="parse_output 去 -1；写回 token_ids_cpu / output_token_ids",
                 anchor="gpu_model_runner.py:3763-3772", role="neutral", h=H)
    b4, _ = kbox(p, 366, row6, 300, "_copy_draft_token_ids_to_cpu",
                 extra="独立 stream + event，异步 D2H",
                 anchor="gpu_model_runner.py:4905-4940", role="data", h=H)
    # 主模型 / 验证 / 起草
    c1, _ = kbox(p, 706, row3, 230, "Target forward（一次）",
                 extra="hidden [T, H] → logits [N+B, V]",
                 anchor="gpu_model_runner.py:4473-4499", role="cloudp", h=H)
    d1, _ = kbox(p, 976, row3, 230, "RejectionSampler.forward",
                 extra="bonus → 逐位判 → recovered → [B, K+1]",
                 anchor="rejection_sampler.py:107-216", role="cloudp", h=H)
    e1, _ = kbox(p, 1250, row5, 200, "drafter.propose()",
                 extra="K 次小前向 → draft_token_ids [B, K]",
                 anchor="gpu_model_runner.py:5278-5290", role="cloudd", h=H)

    # ---- 调度面内部 + 回到下一步 -------------------------------------------
    varrow(p, 186, row1 + H, row2, role="ctrl")
    varrow(p, 186, row2 + 58, row4, role="ctrl")
    varrow(p, 186, row4 + H, row6, role="ctrl")
    poly(p, [(46, row6 + 35), (20, row6 + 35), (20, row1 + 35), (46, row1 + 35)],
         role="ctrl", st="arrow_dash")
    p.text(50, row6 + 78, 280, 22, "回到 ①：下一轮读 spec_token_ids", "subtitle")

    # ---- 跨泳道 --------------------------------------------------------------
    harrow(p, 326, 366, row2 + 35, role="ctrl")
    p.text(284, row2 - 22, 150, 20, "SchedulerOutput", "subtitle")
    varrow(p, 516, row2 + H, row3, role="http")
    harrow(p, 666, 706, row3 + 35, role="http")
    harrow(p, 936, 976, row3 + 35, role="data")
    poly(p, [(1040, row3 + H), (1040, row4 + 35), (666, row4 + 35)], role="data")
    p.text(1066, row4 + 44, 160, 20, "sampled_token_ids", "subtitle")
    harrow(p, 366, 326, row4 + 35, role="ctrl")
    p.text(284, row4 - 22, 150, 20, "ModelRunnerOutput", "subtitle")
    poly(p, [(821, row3), (821, row3 - 22), (1350, row3 - 22), (1350, row5)], role="data")
    p.text(980, row3 - 48, 330, 20, "target_hidden_states [T, H]（已过 final norm）", "subtitle")
    poly(p, [(1206, row3 + 35), (1228, row3 + 35), (1228, row5 + 35), (1250, row5 + 35)],
         role="data")
    p.text(1066, row5 + 44, 160, 20, "next_token_ids", "subtitle")
    poly(p, [(1350, row5 + H), (1350, row6 + 35), (666, row6 + 35)], role="data",
         st="arrow_dash")
    p.text(700, row6 + 6, 260, 20, "draft_token_ids [B, K]（异步拷回）", "subtitle")
    harrow(p, 366, 326, row6 + 35, role="ctrl")
    p.text(284, row6 - 22, 150, 20, "DraftTokenIds", "subtitle")

    y = y0 + lane_h + 40
    sec(p, y, "V2（Model Runner V2）里对应的东西")
    rows = [
        ["EagleProposer.propose()",
         "MTPSpeculator / MultiModuleMTPSpeculator.propose()",
         "工厂按 method 选：gpu/spec_decode/__init__.py:41-50"],
        ["SpecDecodeMetadata + draft_probs",
         "InputBatch.cu_num_logits + speculator.draft_logits",
         "V2 缓存 pre-temperature logits，供随机拒绝采样"],
        ["RejectionSampler.forward(metadata, draft_probs, logits, sampling_metadata)",
         "RejectionSampler.__call__(logits, input_batch, draft_logits)",
         "V2 直接返回 num_sampled / num_rejected（:314-328）"],
        ["propose_draft_token_ids() + take_draft_token_ids()",
         "sample_tokens() 里内联调用 + DraftTokensHandler",
         "V2 没有独立的 take 步骤（gpu/model_runner.py:2143-2170）"],
    ]
    y = table(p, X, y, [("V1（vllm/v1/…）", 500), ("V2（vllm/v1/worker/gpu/…）", 470),
                        ("说明", 454)], rows, font=10) + 30

    y = bridge(p, y, "本页交接：组件与数据流已经摊开。下一页（⑥）把它按时间顺序排成泳道时序——"
                     "每一步带上行号，可以直接照着翻源码。") + 30
    y = anchors(p, y, [
        "调度：vllm/v1/core/sched/scheduler.py:663-681、:823-839、:741-745、:2041-2066、:2468-2487；"
        "SchedulerOutput：vllm/v1/core/sched/output.py:340-343",
        "执行：vllm/v1/worker/gpu_model_runner.py:1521-1533、:2196-2209、:2833-2906、:3669-3688、"
        ":3763-3772、:4498-4499、:4625-4639、:4905-4955、:5020-5297",
        "起草：vllm/v1/spec_decode/llm_base_proposer.py:515-777",
        "验证：vllm/v1/sample/rejection_sampler.py:107-216",
        "引擎循环（execute_model → sample_tokens → update_from_output → post_step）："
        "vllm/v1/engine/core.py:600-628",
        "V2：vllm/v1/worker/gpu/model_runner.py:277-279、:1552-1564、:1997-2181；"
        "vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:287-328",
    ]) + 30
    y = concl(p, y,
              "<b>一句话记住这一页：</b>MTP 没有独立的「投机模块」——它就嵌在普通 step 里："
              "调度多排 K 行、<b>主模型多算 K 行 logits、起草器多跑 K 次小前向</b>，"
              "结果由拒绝采样器裁成「实际接受的几个 token」。") + 34
    legend(p, y)
