"""⑫ 启动配置：命令行怎么写、字段速查、本仓真实配方与硬约束。"""
from common import X, head, sec, panel, concl, anchors, bridge, legend, table, code
from dg import Doc

TITLE = "⑫ 启动配置：开 MTP 到底要写什么"
SUB = ("一句话：<b>一个 JSON 就够</b>——<font style=\"font-size:9px\">--speculative-config "
       "'{\"method\":\"mtp\",\"num_speculative_tokens\":K}'</font>；"
       "其余字段都有默认，本仓部署只用了三个字段。但昇腾与 PD 上有几条<b>硬约束</b>要一起配。")


def build(doc: Doc) -> None:
    p = doc.page("⑫ 启动配置", pw=1560, ph=2100)
    y = head(p, TITLE, SUB) + 44

    # ---- 1. 最小启动 --------------------------------------------------------
    sec(p, y, "第一步：最小启动（在线 / 离线）")
    y1 = code(p, X, y, 700, [
        "# online: vllm serve (docs/features/speculative_decoding/mtp.md:62-68)",
        "vllm serve XiaomiMiMo/MiMo-7B-Base \\",
        "    --tensor-parallel-size 1 \\",
        "    --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":1}'",
        "",
        "# legacy flags (exclusive with the same keys in JSON, arg_utils.py:1937-1950)",
        "--spec-method mtp --spec-tokens 1",
    ])
    y2 = code(p, X + 730, y, 694, [
        "# offline: LLM(...) (mtp.md:40-53)",
        "llm = LLM(",
        "    model=\"XiaomiMiMo/MiMo-7B-Base\",",
        "    tensor_parallel_size=1,",
        "    speculative_config={",
        "        \"method\": \"mtp\",",
        "        \"num_speculative_tokens\": 1,",
        "    },",
        ")",
        "# '-' in JSON keys becomes '_' (arg_utils.py:1955-1957)",
    ])
    y = max(y1, y2) + 44

    # ---- 2. 字段速查 --------------------------------------------------------
    sec(p, y, "第二步：字段速查（默认值都来自 speculative.py）")
    rows = [
        [("method", "edge"), "None", "mtp；写 deepseek_mtp / qwen3_5_mtp 会被归一并告警", ":387、:1121-1125"],
        [("num_speculative_tokens", "edge"), "None → 取 n_predict", "K：草案个数，必须 > 0", ":381、:1471-1486"],
        [("model", "edge"), "None → target 的权重目录", "只有 Gemma4 助手模型这类才需要单独给", ":384、:1127-1143"],
        [("enforce_eager", "edge"), "None → 跟 target", "只关 draft 的图，target 照常走图", ":378-379"],
        [("disable_padded_drafter_batch", "edge"), "False", "不补齐 draft 批 → 与异步调度、整图互斥", ":435-439"],
        [("draft_sample_method", "edge"), "greedy", "probabilistic 才留 draft_probs（更占显存）", ":588-594"],
        [("rejection_sample_method", "edge"), "standard", "synthetic（按给定接受率）/ block（仅 V2）", ":517-523"],
        [("synthetic_acceptance_rates / _length", "edge"), "None", "synthetic 模式的逐位接受率 / 目标接受长度", ":525-537"],
        [("num_speculative_tokens_per_batch_size", "edge"), "None", "动态 K：[[起, 止, K], …] 按并发档位选", ":479-484"],
        [("draft_tensor_parallel_size", "edge"), "None → target TP", "只能是 1 或等于 target 的 TP", ":395-397、:1534-1540"],
        [("quantization / kv_cache_dtype / moe_backend / attention_backend", "edge"), "None → 继承 target",
         "draft 侧的覆盖项", ":403-418"],
        [("index_share_for_mtp_iteration", "edge"), "None → 读 checkpoint", "V3.2：step 1+ 复用 step 0 的稀疏索引", ":430-432"],
    ]
    y = table(p, X, y, [("字段", 400), ("默认值", 190), ("作用", 560), ("位置（speculative.py）", 274)],
              rows, font=10) + 44

    # ---- 3. 本仓真实配方 ----------------------------------------------------
    sec(p, y, "第三步：本仓部署脚本里的真实写法")
    rows = [
        ["云 P / 云 D（LWD PD）", '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}',
         "c_home/bash/pds/30rc_1124/sidecar/cloud_{p,d}.sh:31、:30"],
        ["fix_1120 那套包", "同上，K=1", "c_home/bash/pds/fix_1120/{prefill,decode}.sh:111"],
        ["Qwen3.5 系", '"method":"qwen3_5_mtp"（启动时归一成 mtp 并告警）',
         "c_home/bash/pds/30rc_1124/mooncake_pd_195/{prefill,decode}.sh:35-36"],
        ["单机集中式", "与 cloud_d 相同，去掉 LWD 与 Mooncake",
         "c_home/bash/base/centralized_195/serve.sh:40"],
        ["边端 edge", "不带 —— MTP 只在云侧跑", "c_home/bash/pds/30rc_1124/lwd_dp2_tp4_17_231/README.md:101-107"],
        ["要关掉", "删掉这一行即可", "c_home/bash/base/centralized_195/README.md:88"],
    ]
    y = table(p, X, y, [("场景", 250), ("--speculative-config", 620), ("出处（assets/…）", 554)],
              rows, font=10) + 30
    y = code(p, X, y, 1424, [
        "# a real cloud-D launch command (c_home/bash/pds/30rc_1124/sidecar/cloud_d.sh:18-31, abridged)",
        "python -m vllm.entrypoints.cli.main serve /home/weight/Qwen3.6-27B/ \\",
        "  --tensor-parallel-size 2 --max-model-len 65536 --max-num-seqs 128 --max-num-batched-tokens 8192 \\",
        "  --async-scheduling \\",
        "  --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":3,\"enforce_eager\":true}' \\",
        "  --compilation-config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[4,8,...,100]}'",
        "# graph buckets are multiples of K+1=4: 4,8,...,100 = decode batches of 1..25 requests",
    ]) + 44

    # ---- 4. 硬约束 ----------------------------------------------------------
    y = panel(p, X, y, 1424, "第四步：昇腾与 PD 上的四条硬约束（踩到会报错或掉性能）", [
        "① <b>TND 布局 K+1 ≤ 16</b>：昇腾 fused attention 的 TND 布局对 query 长度有上限，"
        "超了直接报错（vllm_ascend/attention/attention_v1.py:274-275，mla/sfa/dsa 同构）。",
        "② <b>padded drafter 与整图互斥</b>：disable_padded_drafter_batch=True 时直接 NotImplementedError"
        "（vllm_ascend/spec_decode/llm_base_proposer.py:348-355）；它还会关掉异步调度（vllm.py:1508-1516）。",
        "③ <b>图桶要按 K+1 对齐</b>：最大 decode 形状 = max_num_seqs × (1+K)；"
        "桶没覆盖就掉出整图，大 EP 下还可能缓冲溢出（vllm-ascend docs：graph_mode.md:306、release_notes.md:1453）。",
        "④ <b>PD 两侧的 K</b>：hybrid Mamba 模型要求 P/D 的 K 相等；其它模型建议 P=1、D≥1"
        "（vllm-ascend docs：pd_disaggregation_mooncake_multi_node.md:431-433、GLM5.md:1414-1415）。",
    ], "fail") + 30

    y = bridge(p, y, "本页交接：配置写对了之后，请求侧怎么用？下一页（⑬）讲采样参数、结构化输出、"
                     "异步调度与并发是怎么和 MTP 互相影响的。") + 30
    y = anchors(p, y, [
        "CLI 解析：vllm/engine/arg_utils.py:666、:1699-1701、:1929-1968",
        "字段定义：vllm/config/speculative.py:374-598；校验与推导：:1121-1143、:1340-1365、:1471-1492、:1534-1540",
        "官方文档：vllm/docs/features/speculative_decoding/mtp.md（:40-53 离线、:62-68 在线、:70-76 注意事项）；"
        "dynamic_speculative_decoding.md（:12-33 动态 K、:72-76 限制）",
        "本仓部署：assets/c_home/bash/pds/30rc_1124/*/cloud_{p,d}.sh、assets/c_home/bash/base/centralized_195/serve.sh",
        "昇腾约束：vllm-ascend/vllm_ascend/attention/attention_v1.py:274-275；"
        "vllm-ascend/vllm_ascend/spec_decode/llm_base_proposer.py:348-355；"
        "vllm-ascend/docs/source/user_guide/feature_guide/graph_mode.md:306、user_guide/release_notes.md:1453",
    ]) + 30
    y = concl(p, y,
              "<b>一句话记住这一页：</b>开 MTP = <b>一行 JSON（method + K）</b>；"
              "本仓再加 <b>enforce_eager: true</b> 让 draft 跑 eager、target 走整图。"
              "<b>昇腾上 K+1 ≤ 16、图桶按 K+1 对齐、PD 两侧 K 要协调</b>——这三件事比 JSON 本身更容易踩坑。") + 34
    legend(p, y)
