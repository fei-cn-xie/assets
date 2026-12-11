"""④ 配置怎么变成 MTP：--speculative-config 的决策链。"""
from common import X, head, sec, flowrows, concl, anchors, bridge, legend, table
from dg import Doc

TITLE = "④ 配置怎么变成 MTP：顺着 --speculative-config 走一遍"
SUB = ("一句话：<b>method=mtp + K</b> 就够了——草案权重默认取 target 的目录；"
       "剩下的 draft 配置、层数、架构名、各项派生量都是 vLLM 自己推出来的，"
       "其中有几处<b>会直接报错</b>，别等到跑起来才发现。")


def build(doc: Doc) -> None:
    p = doc.page("④ 配置决策链", pw=1560, ph=1800)
    y = head(p, TITLE, SUB) + 44
    sec(p, y, "第一步：十步决策链（左：代码顺序；右：这一步在防什么）")

    rows = [
        ("① 命令行给一段 JSON", "--speculative-config",
         '{"method":"mtp","num_speculative_tokens":K}', "client",
         "K 必填（大于 0）；model 可以不给——MTP 的草案权重就在 target 的权重目录里。"),
        ("② method 归一", "speculative.py:1121-1125",
         "deepseek_mtp / qwen3_5_mtp / … → mtp", "edge",
         "MTPModelTypes 里除 mtp 以外的 26 种写法都会打 deprecation 警告并改回 mtp。"),
        ("③ model 缺省 → 取 target 的权重目录", "speculative.py:1127-1143",
         "量化配置也继承 target", "edge",
         "没有 target_model_config 直接报错——method=mtp 不能脱离 target 单独用。"),
        ("④ 造 draft_model_config", "speculative.py:1254-1293",
         "ModelConfig(runner='draft', tokenizer 同 target)", "edge",
         "draft 的 hf_overrides 由 target 的可调用 overrides 组合而来（:1063-1087）。"),
        ("⑤ hf_config_override 改写 draft 的 config", "speculative.py:647-693",
         "model_type → deepseek_mtp；写 n_predict 与 architectures", "cloudd",
         "deepseek_v3 / deepseek_v32 / glm_moe_dsa 都归到 deepseek_mtp；"
         "V3.2 用 DeepseekV32MTPModel，V4 用 DeepSeekV4MTPModel。"),
        ("⑥ 自动识别 method = mtp", "speculative.py:1340-1343",
         "draft 的 model_type ∈ MTPModelTypes", "cloudd",
         "DeepSeek V4.1 没有经典 MTP 头（只有 DSpark 阶段），这里直接报错并提示改用 dspark（:1344-1355）。"),
        ("⑦ K 与 n_predict 的校验", "speculative.py:1356-1365、:1471-1492",
         "K 缺省 = n_predict；K > n_predict 必须整除", "fail",
         "K>1 会打告警：同一层要跑多次，接受率可能下降（step3p5_mtp / inkling_mtp 除外）。"),
        ("⑧ 派生属性", "speculative.py:1853-1950",
         "use_eagle() / uses_draft_kv_cache() / use_multi_module_mtp()", "neutral",
         "use_eagle()=True 让 MTP 复用 eagle 的调度与起草路径；"
         "use_multi_module_mtp()=min(层数, K)>1，只在 V2 用；MTP 的 max_num_new_slots_for_drafting=0。"),
        ("⑨ VllmConfig 派生量", "vllm.py:633-679",
         "num_lookahead_tokens = K；uniform_decode_query_len = 1+K", "data",
         "调度器按它们预留 KV 槽、给新请求补 -1 占位；worker 预热读的是同一份属性，不会各算各的。"),
        ("⑩ 选哪套 Model Runner", "vllm.py:681-730",
         "use_v2_model_runner：默认 True", "edge",
         "HiSparse / 水印强制 V2；ROCm 部分架构、无 Triton、或有不支持的特性"
         "（ngram / draft_model / suffix / medusa 等，:2883-2904）时回退 V1。"),
    ]
    _, y = flowrows(p, X, y, 600, rows, 676, 784, gap=26)
    y += 44

    sec(p, y, "第二步：会报错或告警的组合（按踩坑频率排）")
    trows = [
        ["K > n_predict 且不能整除", "ValueError（保证 MTP 模块能整除复用）",
         "speculative.py:1478-1486"],
        ["给了 K 但没有 target（method=mtp）", "ValueError", "speculative.py:1128-1130"],
        ["target 是 DeepSeek V4.1", "ValueError：改用 dspark", "speculative.py:1344-1355"],
        ["K > 1", "warning：同一层跑多次，接受率可能下降", "speculative.py:1356-1365"],
        ["checkpoint 缺 MTP 层权重", "加载期 ValueError", "deepseek_mtp.py:510-527"],
        ["method 写成 deepseek_mtp 之类", "warning：已废弃，自动改成 mtp",
         "speculative.py:1121-1125"],
    ]
    y = table(p, X, y, [("触发条件", 420), ("行为", 600), ("位置", 404)], trows,
              font=10) + 30

    y = bridge(p, y, "本页交接：配置就绪后，下一页（⑤）把「一次 step 里谁和谁说话」摊成一张架构图——"
                     "五类组件、七条数据流，V1 与 V2 的对应物都标在同一张图上。") + 30
    y = anchors(p, y, [
        "method 归一与 model 缺省：vllm/config/speculative.py:1121-1143",
        "draft_model_config 构造：vllm/config/speculative.py:1254-1293（hf_overrides 组合 :1063-1087）",
        "hf_config_override：vllm/config/speculative.py:647-693（DeepSeek 系）、:694-1053（其它 20 多种模型）",
        "自动识别 / V4.1 拒绝 / K>1 告警 / n_predict 校验：vllm/config/speculative.py:1340-1365、:1471-1492",
        "派生属性：vllm/config/speculative.py:1853-1891、:1909-1913、:1931-1936、:1944-1950",
        "VllmConfig：vllm/config/vllm.py:633-658（lookahead）、:660-679（1+K）、:681-730（V2 选择）、:2883-2904",
    ]) + 30
    y = concl(p, y,
              "<b>一句话记住这一页：</b>开 MTP 只需要 <b>method=mtp + K</b>；"
              "草案权重、层数、架构名、KV 预留、查询行数都是推导出来的。"
              "<b>K 与 checkpoint 里的 MTP 层数必须「整除或不超过」，否则启动即报错。</b>") + 34
    legend(p, y)
