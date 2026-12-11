"""⑮ 速查：文件索引、易错点与自测。"""
from common import X, head, sec, panel, concl, bridge, legend, table
from dg import Doc

TITLE = "⑮ 速查：文件索引、易错点与自测"
SUB = ("一句话：把前十四页压成一页——<b>哪个文件管什么、哪些地方最容易想错、能不能讲清楚</b>。")


def build(doc: Doc) -> None:
    p = doc.page("⑮ 速查与自测", pw=1560, ph=2000)
    y = head(p, TITLE, SUB) + 44

    # ---- 1. 文件索引 --------------------------------------------------------
    sec(p, y, "第一步：文件索引（路径相对 vllm/）")
    rows = [
        ["config/speculative.py", "MTP 的配置、识别与校验",
         ":37-65、:374-598、:647-693、:1121-1143、:1340-1365、:1471-1492、:1944-1950"],
        ["config/vllm.py", "lookahead、1+K、异步调度默认值、V1/V2 选择",
         ":633-679、:681-730、:1483-1532、:2883-2904"],
        ["engine/arg_utils.py", "命令行 → SpeculativeConfig", ":1699-1701、:1929-1968"],
        ["model_executor/models/deepseek_mtp.py", "MTP 层结构、选层、权重加载",
         ":71-139、:142-231、:299-561"],
        ["model_executor/models/utils.py", "从权重名认出 MTP 层号", ":543-568"],
        ["v1/spec_decode/llm_base_proposer.py", "起草器（V1）：propose、输入准备、共享权重",
         ":261-264、:515-777、:820-857、:1104-1161、:1431-1613"],
        ["v1/spec_decode/metadata.py", "SpecDecodeMetadata 的字段", ":9-27"],
        ["v1/sample/rejection_sampler.py", "拒绝采样：入口、两个 kernel、recovered",
         ":107-216、:304-404、:519-574、:719-773、:822-893、:1020-1077"],
        ["v1/spec_decode/metrics.py", "接受率统计、日志、Prometheus", ":17-136、:177-281"],
        ["v1/core/sched/scheduler.py", "排 1+K 行、lookahead、回退、写回草案",
         ":663-681、:741-745、:823-839、:1063-1099、:2041-2066、:2468-2524"],
        ["v1/worker/gpu_model_runner.py", "执行器（V1）：输入、索引、采样、起草、异步拷贝",
         ":629-704、:1521-1533、:2196-2209、:2833-2906、:3669-3688、:4498-4499、"
         ":4625-4639、:4905-4955、:5020-5297"],
        ["v1/worker/gpu/model_runner.py", "执行器（V2）：sample_tokens 内联起草",
         ":277-279、:1552-1564、:1997-2181"],
        ["v1/worker/gpu/spec_decode/*", "V2 的 speculator 工厂、单/多模块、拒绝采样、估计器",
         "__init__.py:41-50；mtp/speculator.py:12-59；autoregressive/speculator.py:204-449；"
         "multi_module_mtp/speculator.py:27-455；rejection_sampler.py:287-328"],
        ["docs/features/speculative_decoding/", "官方用法：mtp.md（最小示例）、dynamic_speculative_decoding.md（动态 K）",
         "mtp.md:40-76；dynamic_speculative_decoding.md:12-33、:72-76"],
        ["tests/v1/e2e/spec_decode/", "端到端正确性与接受长度基线",
         "mtp/test_mtp.py:34-253；acceptance_rates/mtp_other/test_mtp.py:9-38；utils.py:106-230"],
    ]
    # font=11：与 dg.table 默认一致，color_audit 靠它认出「这是表格页」，
    # 否则几十个中性色单元格会被判成「整页发白」。
    y = table(p, X, y, [("文件", 400), ("职责", 430), ("关键行", 594)], rows, font=11) + 44

    # ---- 2. 易错点 ----------------------------------------------------------
    sec(p, y, "第二步：十个易错点")
    y1 = panel(p, X, y, 700, "概念层（1~5）", [
        "1. 「MTP 是训练技巧，推理无关」→ 推理期它就是 drafter。",
        "2. 「draft 用 target 的 KV」→ 共享的是 embedding / lm_head；KV 独立成组。",
        "3. 「被拒的 KV 要清理」→ 只退计数，下一轮同槽覆盖。",
        "4. 「K 越大越快」→ 逐位接受率衰减 + 验证成本线性上升。",
        "5. 「投机解码不占显存」→ lookahead 槽 + draft KV group + 缓冲。",
    ], "fail")
    y2 = panel(p, X + 730, y, 694, "实现层（6~10）", [
        "6. 「K=3 就是跑 3 层」→ V1 只跑第 0 层 K 次；V2 多模块才逐层。",
        "7. 「输出分布会变」→ 拒绝采样保证与 target 分布一致。",
        "8. 「bonus 是草案的一部分」→ bonus 只从 target 分布采。",
        "9. 「V2 是实验性所以默认关」→ 本仓默认 True（除非有 unsupported 特性）。",
        "10. 「enforce_eager 对整个引擎生效」→ speculative_config.enforce_eager 只关 draft 的图。",
    ], "fail")
    y = max(y1, y2) + 44

    # ---- 3. 自测 ------------------------------------------------------------
    y = panel(p, X, y, 1424, "第三步：六道自测题（能不看图答出来，就算读懂了）", [
        "① 一次 step 里 target 算了 1+K 行，为什么产出最多是 K+1 个 token？",
        "② MTP 层 forward 的两份输入分别是什么？哪一份会回灌给下一步？",
        "③ checkpoint 里 MTP 层的层号从几开始？embedding 加载几份？",
        "④ K=4 而 checkpoint 只有 1 层 MTP，会报错吗？K=3 呢？",
        "⑤ 被拒位置的 KV 怎么处理？为什么这样是安全的？",
        "⑥ 怎么用一条命令证明「MTP 在跑、但一个 token 都没改」？",
    ], "neutral") + 30

    y = bridge(p, y, "与其它图册的接口：概念、昇腾与 LWD 落地 →《vLLM的MTP与投机解码》；"
                     "K+1 与图桶 →《vLLM图捕获》；MTP 块里的 MoE 层 →《vLLM的MoE与专家并行》；"
                     "进程与线程 →《vLLM进程与线程》。") + 30
    y = concl(p, y,
              "<b>一句话记住这一页：</b>MTP 在 vLLM 里不是一个大模块，而是<b>一条穿过调度器、执行器、"
              "模型、采样器的「旁路」</b>：配置多一个 method、调度多排 K 行、模型多一层、"
              "采样多一次拒绝采样、指标多一个接受长度。") + 34
    legend(p, y)
