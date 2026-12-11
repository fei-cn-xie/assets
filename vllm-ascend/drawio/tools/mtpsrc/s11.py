"""⑪ 指标与调参：接受长度怎么算、K 怎么选。"""
from common import X, head, sec, panel, concl, anchors, bridge, legend, table
from dg import Doc

TITLE = "⑪ 指标与调参：接受长度怎么算、K 怎么选"
SUB = ("一句话：主指标是<b>平均接受长度 = 1 + 接受数 / 草案数</b>（含 bonus）。"
       "它掉到 1.0 就等于没开；K 加大之前，先看<b>逐位置接受率</b>。")


def build(doc: Doc) -> None:
    p = doc.page("⑪ 指标与调参", pw=1560, ph=1800)
    y = head(p, TITLE, SUB) + 44

    # ---- 1. 怎么统计、怎么算 ------------------------------------------------
    sec(p, y, "第一步：统计与口径")
    y1 = panel(p, X, y, 700, "怎么统计", [
        "SpecDecodingStats.observe_draft：每步累计 草案批次数 / 草案 token 数 / 接受数，"
        "以及<b>逐位置</b>接受数（metrics.py:17-49）。",
        "调度器在 update_from_output 里调 make_spec_decoding_stats，"
        "并扣掉被语法判为无效的草案（scheduler.py:2060-2066、:2862）。",
        "LoggingStatLogger 按时间窗聚合后打印（vllm/v1/metrics/loggers.py:223-224、:320）。",
    ], "neutral")
    y2 = panel(p, X + 730, y, 694, "怎么算（metrics.py:107-118）", [
        "<b>平均接受长度</b> = 1 + 接受数 / 草案批次数（含 bonus 的惯例口径）。",
        "<b>总接受率</b> = 接受数 / 草案 token 数。",
        "<b>逐位置接受率</b> = 每位置接受数 / 草案批次数。",
        "读法：1.0 = 草案全被拒（等于没开）；K+1 = 每次全中。",
    ], "cloudp")
    y = max(y1, y2) + 44

    # ---- 2. 日志 ------------------------------------------------------------
    sec(p, y, "第二步：必背的那一行日志（metrics.py:120-136）")
    p.box(X, y, 1424, 44,
          '<font style="font-size:10px">SpecDecoding metrics: Mean acceptance length: 2.31, '
          'Accepted throughput: … tokens/s, Drafted throughput: … tokens/s, Accepted: … tokens, '
          'Drafted: … tokens, Per-position acceptance rate: 0.812, 0.541, 0.236, '
          'Avg Draft acceptance rate: 53.0%</font>',
          "code", "code")
    y += 44 + 44

    # ---- 3. Prometheus ------------------------------------------------------
    sec(p, y, "第三步：Prometheus 指标（metrics.py:177-281）")
    rows = [
        ["vllm:spec_decode_num_drafts", "草案批次数", "平均接受长度的分母"],
        ["vllm:spec_decode_num_draft_tokens", "草案 token 总数", "总接受率的分母"],
        ["vllm:spec_decode_num_accepted_tokens", "被接受的草案 token 数", "两个口径的分子"],
        ["vllm:spec_decode_num_accepted_tokens_per_pos{position}",
         "逐位置接受数", "看衰减曲线：第 2 位就 <0.3 就别加 K"],
    ]
    y = table(p, X, y, [("指标", 560), ("含义", 330), ("怎么用", 534)], rows, font=10) + 44

    # ---- 4. K 与 显存 -------------------------------------------------------
    sec(p, y, "第四步：K 怎么选、开了会多占什么")
    y1 = panel(p, X, y, 700, "K 怎么选", [
        "K=1：最稳，收益小；K=2~3：常见甜点；K≥4：逐位接受率衰减 + 验证成本线性上升，常得不偿失。",
        "先看逐位置接受率：第 2 位已经 <0.3 时，加 K 只会多花前向。",
        "硬约束：K ≤ n_predict，或 K 是 n_predict 的整数倍（speculative.py:1478-1486）。",
    ], "cloudd")
    y2 = panel(p, X + 730, y, 694, "开了 MTP 会多占什么", [
        "① draft 权重：MTP 层 + enorm/hnorm/eh_proj（embedding / lm_head 共享，不多占）。",
        "② 每个请求 K 个 lookahead KV 槽；③ draft 自己的 KV cache group。",
        "④ 与 1+K 成正比的 logits / 采样缓冲；⑤ 图桶要按 K+1 对齐。",
        "→ 并发上限下降：max_num_seqs × (1+K) 受 max_num_batched_tokens 约束。",
    ], "fail")
    y = max(y1, y2) + 44

    # ---- 5. 排障 ------------------------------------------------------------
    y = panel(p, X, y, 1424, "第五步：排障清单（按「先看什么」排序）", [
        "① <b>没有 SpecDecoding metrics 这行日志</b> → 草案根本没跑：查 --speculative-config，"
        "以及 drafter 是否创建（gpu_model_runner.py:629-704）。",
        "② <b>接受长度 ≈ 1.0</b> → 草案全被拒：看逐位置率；常见原因是采样参数不匹配"
        "（贪心 vs 随机）或 draft 与 target 权重不配套。",
        "③ <b>启动报 MTP 层权重缺失</b> → 量化时丢了 MTP 层（deepseek_mtp.py:510-527）。",
        "④ <b>K 改大后反而更慢</b> → 验证成本 ×(1+K) 且接受率衰减；回退到 1~3。",
        "⑤ <b>显存 / 并发骤降</b> → lookahead 槽 + draft KV group（见本页「多占什么」）。",
        "⑥ <b>logits 出 NaN</b> → shared_head.head 没被换成 target 的 lm_head"
        "（llm_base_proposer.py:1568-1584）。",
    ], "fail") + 30

    y = bridge(p, y, "本页交接：机制与指标讲完了。接下来三页是落地——⑫ 启动配置、⑬ 使用、⑭ 验证；"
                     "最后一页（⑮）是速查。") + 30
    y = anchors(p, y, [
        "统计与打印：vllm/v1/spec_decode/metrics.py:17-49、:74-137、:177-281；"
        "vllm/v1/metrics/loggers.py:223-224、:320、:1057-1060",
        "调度器侧汇总：vllm/v1/core/sched/scheduler.py:2060-2066、:2862-2879",
        "K 的约束与告警：vllm/config/speculative.py:1356-1365、:1471-1492",
        "显存相关：vllm/config/vllm.py:633-658（lookahead）；"
        "vllm/v1/spec_decode/llm_base_proposer.py:1327-1347、:1698-1719（draft KV group）",
        "draft 的图与 enforce_eager：vllm/v1/worker/gpu_model_runner.py:6202-6214"
        "（speculative_config.enforce_eager 只关 draft 的图）",
    ]) + 30
    y = concl(p, y,
              "<b>一句话记住这一页：</b>判断 MTP 值不值，只看<b>平均接受长度</b>："
              "1.0 = 白开，K+1 = 理论上限；<b>加 K 之前先看逐位置接受率的衰减</b>；"
              "开 MTP 本质是<b>拿并发换单请求速度</b>。") + 34
    legend(p, y)
