"""⑭ 验证：怎么确认它真的在跑、而且没改结果。"""
from common import X, head, sec, panel, concl, anchors, bridge, legend, table, code
from dg import Doc

TITLE = "⑭ 验证：怎么确认它真的在跑、而且没改结果"
SUB = ("一句话：分三层——<b>跑了没有</b>（启动日志 + 指标）、<b>接受得怎么样</b>（接受长度与逐位置率）、"
       "<b>结果对不对</b>（开 / 关对比 + 精度）。仓库里现成的测试就是这三层的标准答案。")


def build(doc: Doc) -> None:
    p = doc.page("⑭ 验证", pw=1560, ph=2100)
    y = head(p, TITLE, SUB) + 44

    # ---- 1. 三层 ------------------------------------------------------------
    sec(p, y, "第一步：三层验证（按顺序做）")
    y1 = panel(p, X, y, 460, "L1 · 跑了没有", [
        "启动日志三件套：",
        "· Detected MTP model. Sharing target model embedding weights…",
        "· Shared target model lm_head with MTP shared_head.head.",
        "· K>1 的告警（同一层要跑多次）",
        "运行日志：SpecDecoding metrics: Mean acceptance length: …",
        "<b>没有这行 = drafter 没跑，或日志被关。</b>",
        "llm_base_proposer.py:1478-1481、:1582-1584；speculative.py:1361-1365；metrics.py:120-136",
    ], "edge")
    y2 = panel(p, X + 482, y, 460, "L2 · 接受得怎么样", [
        "平均接受长度 = 1 + 接受数 / 草案批次数（metrics.py:113-114）。",
        "逐位置接受率看衰减；Prometheus 有四个指标（:177-281）。",
        "读法：≈1.0 = 白开；K+1 = 理论上限；第 2 位就 <0.3 就别加 K。",
    ], "cloudd")
    y3 = panel(p, X + 964, y, 460, "L3 · 结果对不对", [
        "贪心：开 / 关 MTP 的 token 序列应<b>逐 token 相同</b>。",
        "随机：分布相同（多次采样统计，或比 logprobs）。",
        "精度：GSM8K 这类基准不低于不开 MTP 的基线。",
        "<b>接受率高不等于结果对</b>，两者要分开看。",
    ], "cloudp")
    y = max(y1, y2, y3) + 44

    # ---- 2. 四个配方 --------------------------------------------------------
    sec(p, y, "第二步：四个可以照抄的验证配方")
    rows = [
        ["① 强制全拒（最强的「没改结果」证据）",
         "rejection_sample_method=\"synthetic\"，synthetic_acceptance_rates=[0.0]*K",
         "输出与不开 MTP 完全一致；num_drafts > 0 且 accepted == 0",
         "tests/v1/e2e/spec_decode/mtp/test_mtp.py:34-121"],
        ["② 开 / 关对比", "同一批 prompt、temperature=0，比 token_ids / text",
         "仓库口径：≥80% 的 prompt 完全一致，且 GSM8K 精度过阈值",
         "同文件 :152-253；tests/v1/e2e/spec_decode/utils.py:106-174"],
        ["③ 接受长度基线", "run_acceptance_length_eval（mt-bench / humaneval / gsm8k）",
         "与期望接受长度对比（例：2.28 / 2.68 / 2.67）",
         "tests/v1/e2e/spec_decode/acceptance_rates/mtp_other/test_mtp.py:9-38"],
        ["④ 压测", "vllm bench serve / throughput / latency 对比开 / 关",
         "TTFT、TPOT、吞吐；一次只改一个设置",
         "vllm/entrypoints/cli/benchmark/main.py:41-46；昇腾 docs Qwen3.5-397B-A17B.md:1410"],
    ]
    y = table(p, X, y, [("配方", 300), ("怎么做", 400), ("判据", 380), ("出处", 344)],
              rows, font=10) + 30
    y = code(p, X, y, 1424, [
        "# recipe 1: force-reject every draft -- the drafter runs, yet not one output token changes",
        "speculative_config = {",
        "    \"method\": \"mtp\", \"num_speculative_tokens\": 3,",
        "    \"rejection_sample_method\": \"synthetic\",",
        "    \"synthetic_acceptance_rates\": [0.0, 0.0, 0.0],   # every draft is rejected",
        "}",
        "# after the run (disable_log_stats=False is required to get the spec_decode metrics):",
        "assert num_drafts > 0 and num_draft_tokens > 0      # the drafter did run",
        "assert num_accepted_tokens == 0                     # nothing was accepted",
        "assert spec_token_ids == ref_token_ids              # identical to the non-MTP run, token by token",
    ]) + 44

    # ---- 3. 单测清单 --------------------------------------------------------
    sec(p, y, "第三步：仓库里现成的测试（改代码后跑这些）")
    rows = [
        ["拒绝采样核", "tests/v1/sample/test_rejection_sampler.py"],
        ["MTP 起草器（加载、共享权重）", "tests/v1/spec_decode/test_mtp.py、test_llm_base_proposer.py"],
        ["结构化输出与 padding", "tests/v1/spec_decode/test_mtp_structured_output.py、"
                                "tests/v1/structured_output/test_scheduler_speculative_padding.py"],
        ["V2 speculator 与 V1 对照", "tests/v1/spec_decode/test_speculators_correctness.py"],
        ["接受估计 / 自适应验证", "tests/v1/spec_decode/test_acceptance_estimator.py、"
                                 "test_adaptive_verification.py、test_acceptance_length.py"],
        ["动态 K", "tests/v1/spec_decode/test_dynamic_sd.py"],
        ["权重完整性校验", "tests/model_executor/model_loader/test_mtp_validation.py"],
        ["端到端（正确性 / 接受长度）", "tests/v1/e2e/spec_decode/mtp/test_mtp.py、"
                                      "tests/v1/e2e/spec_decode/acceptance_rates/mtp_other/test_mtp.py"],
    ]
    y = table(p, X, y, [("测什么", 420), ("文件（vllm/…）", 1004)], rows, font=10) + 30
    y = code(p, X, y, 1424, [
        "# run with uv + .venv, as required by vllm/AGENTS.md",
        ".venv/bin/python -m pytest tests/v1/spec_decode tests/v1/sample/test_rejection_sampler.py -v",
        ".venv/bin/python -m pytest tests/v1/e2e/spec_decode/mtp/test_mtp.py -v      # needs a real accelerator",
    ]) + 44

    # ---- 4. 排查 ------------------------------------------------------------
    y = panel(p, X, y, 1424, "第四步：「看起来没生效」怎么查", [
        "① <b>没有 SpecDecoding metrics 这行</b> → disable_log_stats 是不是 True"
        "（测试里专门提示过，utils.py:181-185）；drafter 是否创建（只在最后一个 PP rank，"
        "gpu_model_runner.py:629-704）；是不是回退到了不支持的路径（vllm.py:723-727）。",
        "② <b>接受长度 1.0</b> → 采样参数不匹配、draft 与 target 权重不配套，或 K 太大。",
        "③ <b>贪心下输出与不开 MTP 不一致</b> → 先确认没用 synthetic / probabilistic；"
        "再查 shared_head.head 是否换成了 target 的 lm_head（llm_base_proposer.py:1568-1584）。",
        "④ <b>启动就报错</b> → 回到 ④ 页的报错表与 ⑫ 页的硬约束。",
    ], "fail") + 30

    y = bridge(p, y, "本页交接：验证做完，这一册就齐了。最后一页（⑮）是速查——"
                     "文件索引、十个易错点、六道自测题，以及与其它图册的接口。") + 30
    y = anchors(p, y, [
        "端到端正确性：vllm/tests/v1/e2e/spec_decode/mtp/test_mtp.py:34-121（强制全拒）、:152-253（开/关对比）；"
        "vllm/tests/v1/e2e/spec_decode/utils.py:106-122（GSM8K）、:125-174（逐条比 text）、:177-186（取指标）",
        "接受长度基线：vllm/tests/v1/e2e/spec_decode/acceptance_rates/mtp_other/test_mtp.py:9-38",
        "启动日志：vllm/v1/spec_decode/llm_base_proposer.py:1478-1481、:1582-1584；"
        "vllm/config/speculative.py:1361-1365；vllm/config/vllm.py:723-727",
        "运行指标：vllm/v1/spec_decode/metrics.py:107-136、:177-281；"
        "vllm/v1/metrics/loggers.py:223-224、:320、:1057-1059",
        "压测入口：vllm/entrypoints/cli/benchmark/main.py:38-46（latency / serve / throughput / sweep / startup）",
        "昇腾文档的口径：vllm-ascend/docs/source/tutorials/models/Qwen3.5-397B-A17B.md:1410"
        "（「接受率本身不能证明精度」）、:724（PD 两侧 MTP 设置保持一致）",
    ]) + 30
    y = concl(p, y,
              "<b>一句话记住这一页：</b>先看<b>有没有 metrics 日志</b>（在跑），"
              "再看<b>接受长度</b>（值不值），最后用<b>强制全拒 + 开/关对比</b>证明结果没变。"
              "<b>接受率高只说明快，不说明对。</b>") + 34
    legend(p, y)
