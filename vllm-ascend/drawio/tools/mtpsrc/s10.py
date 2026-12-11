"""⑩ 两条实现路径：Model Runner V1 与 V2。"""
from common import (X, head, sec, kbox, panel, concl, anchors, bridge, legend, table,
                    vchain, poly)
from dg import Doc

TITLE = "⑩ 两条实现路径：Model Runner V1 与 V2"
SUB = ("一句话：V2 换了一套 speculator（工厂 + 基类），拒绝采样的接口也变了；"
       "但它多出两样 V1 没有的东西——<b>多模块 MTP（逐层各跑一次）</b>与"
       "<b>在线接受率估计 / 自适应验证</b>。")


def build(doc: Doc) -> None:
    p = doc.page("⑩ V1 与 V2", pw=1560, ph=1800)
    y = head(p, TITLE, SUB) + 44

    # ---- 1. 选择器 + 两列 ----------------------------------------------------
    sec(p, y, "第一步：先看选哪条（use_v2_model_runner）")
    sel, sh = kbox(p, 360, y, 740, "use_v2_model_runner",
                   extra="默认 True；HiSparse / 水印强制 True；VLLM_USE_V2_MODEL_RUNNER 可强制；"
                         "有不支持的特性 → 回退 V1",
                   anchor="vllm/config/vllm.py:681-730", role="edge")
    cy = y + sh + 34
    v1 = [
        ("GPUModelRunner（V1）", "vllm/v1/worker/gpu_model_runner.py:5020-5297",
         "propose_draft_token_ids() → drafter.propose()", "neutral"),
        ("EagleProposer / SpecDecodeBaseProposer",
         "vllm/v1/spec_decode/llm_base_proposer.py:515-777",
         "首步 1+K 行 + K−1 次单行循环", "cloudd"),
        ("RejectionSampler.forward", "vllm/v1/sample/rejection_sampler.py:107-216",
         "入参 metadata + draft_probs + logits；出 [B, K+1]", "cloudp"),
        ("单模块：同一 MTP 层跑 K 次", "deepseek_mtp.py:212-213",
         "V1 不传 spec_step_idx → 恒选第 0 层", "cloudd"),
        ("没有接受率估计，没有自适应 K", "vllm/config/vllm.py:2939-2940", "", "neutral"),
    ]
    v2 = [
        ("GPUModelRunner（V2，README 标 Experimental）",
         "vllm/v1/worker/gpu/model_runner.py:1997-2181",
         "sample_tokens() 里直接调 speculator.propose()（:2143-2157）", "neutral"),
        ("init_speculator 工厂", "vllm/v1/worker/gpu/spec_decode/__init__.py:41-50",
         "MTPSpeculator（单模块）或 MultiModuleMTPSpeculator（多模块）", "cloudd"),
        ("RejectionSampler.__call__",
         "vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:287-328",
         "入参 logits + input_batch + draft_logits；直接返回 num_sampled / num_rejected",
         "cloudp"),
        ("多模块：K 个模块逐层各跑一次",
         "vllm/v1/worker/gpu/spec_decode/multi_module_mtp/speculator.py:275-285、:405-455",
         "每步传 spec_step_idx=step；被拒的尾部要在后续模块重算 KV", "cloudd"),
        ("OnlineAcceptanceEstimator + AdaptiveVerificationManager",
         "acceptance_estimator.py:313；adaptive_verification.py:127",
         "在线估计接受率、按置信度裁剪验证预算；需 FULL 图（vllm.py:2972-2977）", "data"),
    ]
    ids1, y1 = vchain(p, X, cy, 690, v1, gap=26)
    ids2, y2 = vchain(p, 770, cy, 690, v2, gap=26)
    poly(p, [(500, y + sh), (500, y + sh + 16), (381, y + sh + 16), (381, cy)], role="ctrl")
    poly(p, [(960, y + sh), (960, y + sh + 16), (1115, y + sh + 16), (1115, cy)], role="ctrl")
    y = max(y1, y2) + 44

    # ---- 2. 对照表 ----------------------------------------------------------
    sec(p, y, "第二步：逐项对照")
    rows = [
        ["入口", "propose_draft_token_ids()（:5020）", "sample_tokens() 内联（:2143）"],
        ["草案分布", "draft_probs（概率）", "draft_logits（pre-temperature logits）"],
        ["拒绝采样", "nn.Module.forward + parse_output 去 -1",
         "__call__，直接给 num_sampled / num_rejected"],
        ["单模块 MTP", "同一层跑 K 次", "同一层跑 K 次（MTPSpeculator）"],
        ["多模块 MTP", "没有这条分支", "MultiModuleMTPSpeculator（use_multi_module_mtp）"],
        ["接受估计 / 自适应 K", "无", "有；自适应验证需 FULL cudagraph"],
        ["不支持的 spec 方法", "—",
         "ngram / draft_model / suffix / medusa / mlp_speculator / custom_class"],
        ["启用", "总是可用", "默认 True；unsupported → 回退 V1"],
    ]
    y = table(p, X, y, [("维度", 250), ("V1（vllm/v1/…）", 560), ("V2（vllm/v1/worker/gpu/…）", 614)],
              rows, font=10) + 40

    # ---- 3. 多模块 ----------------------------------------------------------
    y = panel(p, X, y, 1424, "第三步：多模块 MTP 的收益与代价（V2 独有）", [
        "<b>收益</b>：checkpoint 里有几层 MTP 就用几层，逐层各跑一次——第 i 层专门预测第 i+1 个 token，"
        "比同一层硬跑 K 次更准。",
        "<b>代价</b>：被拒的尾部 token 要在后续模块重算 KV（re-prefill，缓存尾部窗口 :52-68）；"
        "cudagraph 只有 FULL_DECODE_ONLY / NONE（:98-105）。",
        "<b>怎么选</b>：由 use_multi_module_mtp() = min(num_nextn_predict_layers, K) > 1 决定，"
        "V1 不参与这条分支（speculative.py:1944-1950）。",
    ], "cloudd") + 30

    y = bridge(p, y, "本页交接：两条路径都讲完了。最后两页收口——⑪ 指标与调参（怎么判断 MTP 开得值不值），"
                     "⑫ 文件索引、易错点与自测。") + 30
    y = anchors(p, y, [
        "V2 选择：vllm/config/vllm.py:681-730、:2883-2904；环境变量 vllm/envs.py:302",
        "V1：vllm/v1/worker/gpu_model_runner.py:629-704、:5020-5297；"
        "vllm/v1/spec_decode/llm_base_proposer.py:515-777；vllm/v1/sample/rejection_sampler.py:107-216",
        "V2：vllm/v1/worker/gpu/model_runner.py:277-279、:1552-1564、:1997-2181；"
        "vllm/v1/worker/gpu/spec_decode/__init__.py:41-50",
        "V2 单模块：vllm/v1/worker/gpu/spec_decode/mtp/speculator.py:12-59；"
        "autoregressive/speculator.py:204-392（_run_model :395-449，不传 step 索引）、"
        "speculator.py:400-437（sample_draft）",
        "V2 多模块：vllm/v1/worker/gpu/spec_decode/multi_module_mtp/speculator.py:27-106、:262-303、:400-455",
        "V2 拒绝采样 / 估计 / 自适应：vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:287-328；"
        "acceptance_estimator.py:313；adaptive_verification.py:127",
        "vllm-ascend 侧两套 runner 都有：vllm_ascend/worker/model_runner_v1.py:371、worker/v2/model_runner.py:135；"
        "LWD 数据面要求 V1（vllm_ascend/worker/lwd_cloud_model/lwd_cloud_worker.py:80-81）",
    ]) + 30
    y = concl(p, y,
              "<b>一句话记住这一页：</b>V1 与 V2 的<b>机制完全一样</b>（起草 K 个 → 一次前向验证 → 拒绝采样），"
              "差别在工程实现：V2 用工厂选 speculator、缓存 draft logits、"
              "<b>多出「逐层多模块」与「自适应验证」</b>；本仓默认走 V2，遇到不支持的特性才回退 V1。") + 34
    legend(p, y)
