"""⑬ 使用：请求侧怎么用、哪些东西会互相影响。"""
from common import X, head, sec, panel, concl, anchors, bridge, legend, table
from dg import Doc

TITLE = "⑬ 使用：请求侧怎么用、哪些东西会互相影响"
SUB = ("一句话：<b>请求侧完全无感</b>——同一个 /v1/chat/completions，开不开 MTP 都一样；"
       "但采样参数、结构化输出、异步调度、并发与图桶会和 MTP 相互作用。")


def build(doc: Doc) -> None:
    p = doc.page("⑬ 使用", pw=1560, ph=1800)
    y = head(p, TITLE, SUB) + 44

    # ---- 1. 无感 ------------------------------------------------------------
    y = panel(p, X, y, 1424, "第一步：请求侧不需要改任何东西", [
        "prompt、max_tokens、stream、logprobs 照常；不需要在请求里声明「我要投机解码」。",
        "<b>贪心（temperature=0）下，开 MTP 与不开 MTP 的 token 序列逐 token 相同</b>——这是拒绝采样保证的（⑧ 页）。",
        "流式输出照常，只是每个 step 可能一次吐多个 token；usage 里的 completion_tokens 是实际接受的个数。",
    ], "neutral") + 44

    # ---- 2. 采样参数 --------------------------------------------------------
    sec(p, y, "第二步：采样参数与 MTP 的关系")
    rows = [
        ["temperature = 0", "草案取 argmax", "走贪心核：逐位比 target 的 argmax",
         "rejection_sampler.py:448-451、:760-761"],
        ["temperature > 0", "草案仍取 argmax（默认 draft_sample_method=greedy，p_d 视作 one-hot）",
         "走随机核：p_t / p_d ≥ u 才接受；被拒从残差补位", "rejection_sampler.py:864-877、:1054"],
        ["top_p / top_k", "不作用于草案", "作用于 target 的每个草案位与 bonus 位",
         "rejection_sampler.py:519-574；bonus :148-162"],
        ["penalties / bad_words / allowed_token_ids", "—", "按「已输出 + 草案前缀」逐行施加",
         "rejection_sampler.py:304-387（拼前缀 :389-404）"],
        ["logprobs", "—", "被接受的 token 与 bonus 都给 logprobs",
         "rejection_sampler.py:202-211、:255-265"],
        ["draft_sample_method = probabilistic", "草案按温度采样并留下 draft_probs",
         "随机核用真实的 p_d（更准，但更占显存）",
         "llm_base_proposer.py:261-264、:481-510"],
    ]
    y = table(p, X, y, [("参数", 300), ("对草案", 380), ("对验证 / target", 400),
                        ("位置", 344)], rows, font=10) + 44

    # ---- 3. 三个相互作用 ----------------------------------------------------
    sec(p, y, "第三步：三个会互相影响的地方")
    y1 = panel(p, X, y, 460, "结构化输出（grammar）", [
        "草案要过 validate_tokens；不合语法的草案被裁掉、用 -1 补齐。",
        "被裁掉的个数记入 num_invalid_spec_tokens，<b>不计入接受率的分母</b>。",
        "scheduler.py:2489-2524、:2862",
    ], "cloudp")
    y2 = panel(p, X + 482, y, 460, "异步调度", [
        "MTP 属于 eagle 家族，所以 async_scheduling <b>默认就是开的</b>。",
        "开了之后草案只在需要时才拷回 CPU；账本先乐观推进，再按真实接受数校正（⑨ 页）。",
        "vllm.py:1483-1532；gpu_model_runner.py:4911-4917",
    ], "edge")
    y3 = panel(p, X + 964, y, 460, "并发、图桶与动态 K", [
        "每请求 1+K 行 → 最大 decode 批 = max_num_seqs × (1+K) 个 token；超过 max_num_batched_tokens 或图桶就掉出整图。",
        "并发波动大时可按档位动态选 K；DP>1 时自动禁用。",
        "vllm.py:660-679；docs dynamic_speculative_decoding.md:12-33、:76",
    ], "data")
    y = max(y1, y2, y3) + 44

    # ---- 4. 什么时候该关 ----------------------------------------------------
    y = panel(p, X, y, 1424, "第四步：什么时候该关掉（别硬撑）", [
        "① <b>接受长度 ≈ 1.0</b>：草案全被拒，白花一次前向（⑪ 页）。",
        "② <b>显存吃紧</b>：本仓实测去掉 MTP 能多出约 1 GiB KV"
        "（assets/c_home/bash/pds/30rc_1124/dp2_tp1_194_195/README.md:54）。",
        "③ <b>对首 token 延迟敏感</b>：昇腾文档建议 TTFT 敏感时调小 K 或直接去掉"
        "（vllm-ascend docs Qwen3.5-397B-A17B.md:326）。",
        "④ <b>K 被 TND 上限拦住</b>（K+1 ≤ 16）时别硬凑。",
    ], "fail") + 30

    y = bridge(p, y, "本页交接：会配、会用了，最后一件事是「怎么证明它真的在跑、而且没改结果」。"
                     "下一页（⑭）给三层验证法与四个可以照抄的配方。") + 30
    y = anchors(p, y, [
        "采样与验证：vllm/v1/sample/rejection_sampler.py:107-216（bonus :148-162）、:304-404（惩罚 / 禁用词）、"
        ":407-516（贪心 / 随机分流）、:519-574（temperature / top-k / top-p）",
        "草案采样：vllm/v1/spec_decode/llm_base_proposer.py:261-264、:441-510",
        "结构化输出：vllm/v1/core/sched/scheduler.py:2489-2524、:2862",
        "异步调度默认值：vllm/config/vllm.py:1483-1532；草案拷贝 gpu_model_runner.py:4905-4955",
        "1+K 与动态 K：vllm/config/vllm.py:660-679；vllm/v1/core/sched/scheduler.py:273-277、:1457-1460；"
        "vllm/docs/features/speculative_decoding/dynamic_speculative_decoding.md:12-33、:72-76",
        "测试参考：vllm/tests/v1/spec_decode/test_mtp_structured_output.py、"
        "vllm/tests/v1/structured_output/test_scheduler_speculative_padding.py",
    ]) + 30
    y = concl(p, y,
              "<b>一句话记住这一页：</b>使用者不用改一行请求；<b>要留意的是采样参数怎么落到验证上</b>"
              "（top_p / 惩罚只作用于 target 与 bonus），以及<b>并发上限、图桶、grammar 裁剪</b>这三处会被 MTP 改写。") + 34
    legend(p, y)
