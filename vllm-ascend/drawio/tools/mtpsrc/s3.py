"""③ 权重：从 checkpoint 名字到 MTP 层参数，以及「共享」在什么时候发生。"""
from common import X, head, sec, panel, concl, anchors, bridge, legend, table
from dg import Doc

TITLE = "③ 权重：从 checkpoint 名字到 MTP 层参数"
SUB = ("一句话：MTP 权重和 target 权重躺在<b>同一份 checkpoint</b> 里，层号从 <font style=\"font-size:9px\">"
       "num_hidden_layers</font> 起算；加载时按名字改写进 <b>model.layers.{N}.mtp_block.*</b>，"
       "<b>embedding / lm_head 只留一份</b>。")


def build(doc: Doc) -> None:
    p = doc.page("③ 权重映射与共享", pw=1560, ph=1500)
    y = head(p, TITLE, SUB) + 44

    # ---- 1. 名字映射 --------------------------------------------------------
    sec(p, y, "第一步：名字怎么改（DeepSeek 为例）")
    rows = [
        ["model.layers.{N}.self_attn.* / mlp.*", "插入 .mtp_block",
         "model.layers.{N}.mtp_block.*", "deepseek_mtp.py:553-557"],
        ["model.layers.{N}.enorm / hnorm / eh_proj / shared_head.*", "原样留在层内",
         "model.layers.{N}.enorm …", "deepseek_mtp.py:537-552"],
        ["model.layers.{N}.embed_tokens.*", "提到顶层；只加载第一层那一份",
         "model.embed_tokens.*", "deepseek_mtp.py:558-560、:494-500"],
        ["…mlp.gate_proj / up_proj", "stacked 合并", "…mlp.gate_up_proj",
         "deepseek_mtp.py:300-302"],
        ["…self_attn.q_a_proj / kv_a_proj_with_mqa", "stacked 合并",
         "…self_attn.fused_qkv_a_proj", "deepseek_mtp.py:303-304"],
        ["…mlp.experts.{i}.{gate|up|down}_proj", "专家映射",
         "…experts.w13_weight / w2_weight", "deepseek_mtp.py:314-325、:444-477"],
        [("model.layers.{N}. / layers.{N}. / model.language_model.layers.{N}.", "data"),
         "认层号：N = num_hidden_layers + i，i 小于 num_nextn_predict_layers",
         "get_spec_layer_idx_from_weight_name", "models/utils.py:543-568"],
    ]
    y = table(p, X, y, [("checkpoint 里的名字", 470), ("规则", 380),
                        ("模块里的名字", 330), ("位置", 244)], rows, font=10) + 40

    # ---- 2. 两个为什么 ------------------------------------------------------
    sec(p, y, "第二步：两个「为什么」")
    y1 = panel(p, X, y, 700, "为什么 embedding 只加载第一份", [
        "DeepSeek-V3 技术报告：MTP 模块<b>共享 embedding 层</b>。",
        "代码：spec_layer 不是起始层、且名字里没有 .layers → 直接 continue（:494-500）。",
        "所以每个 MTP 层不再各存一份 embedding——这是 MTP 省显存的大头。",
    ], "cloudd")
    y2 = panel(p, X + 730, y, 694, "config.json 里哪个字段决定 MTP 层数", [
        "DeepSeek 系：<font style=\"font-size:9px\">num_nextn_predict_layers</font>；"
        "Qwen 系：<font style=\"font-size:9px\">mtp_num_hidden_layers</font>；"
        "MiniMax：<font style=\"font-size:9px\">num_mtp_modules</font>。",
        "加载前由 hf_config_override 统一改写成 <font style=\"font-size:9px\">n_predict</font> "
        "+ <font style=\"font-size:9px\">architectures</font>（speculative.py:672-681、:838、:915、:1031）。",
        "模型类只读 num_hidden_layers 与 num_nextn_predict_layers（deepseek_mtp.py:146-147）。",
    ], "neutral")
    y = max(y1, y2) + 40

    # ---- 3. 运行期共享 ------------------------------------------------------
    sec(p, y, "第三步：运行期再共享一次（加载完之后）")
    y1 = panel(p, X, y, 460, "embedding", [
        "MTP 模型没有 has_own_embed_tokens → 直接把 draft 的 embed_tokens 换成 target 的那个对象。",
        "只在 PP=1 时共享；PP>1 时各自加载。",
    ], "cloudp")
    y2 = panel(p, X + 482, y, 460, "lm_head", [
        "draft.lm_head = target.lm_head；再把每一层 shared_head.head 也换成它。",
        "不换的话，checkpoint 没带 lm_head 时 shared_head.head 未初始化，会出 NaN。",
    ], "cloudp")
    y3 = panel(p, X + 964, y, 460, "topk_indices_buffer（V3.2）", [
        "稀疏索引的缓冲也与 target 共享。",
        "配合 index_share_for_mtp_iteration：step 0 自己算 top-k，step 1+ 复用。",
    ], "data")
    y = max(y1, y2, y3) + 40

    # ---- 4. 完整性校验 ------------------------------------------------------
    y = panel(p, X, y, 1424, "第四步：加载完还有一道完整性校验（踩过坑的地方）", [
        "遍历所有预期的 MTP 层号：只要有一层没加载到任何权重，就抛 ValueError——"
        "最常见的起因是「量化时把 MTP 层丢了」的 checkpoint。",
        "此时要么换一份带 MTP 层的权重，要么关掉投机解码（deepseek_mtp.py:510-527）。",
    ], "fail") + 30

    y = bridge(p, y, "本页交接：权重就位之后，剩下的是「怎么把它配出来」。"
                     "下一页（④）顺着 --speculative-config 走一遍决策链：哪些值会被推导、哪些组合会直接报错。") + 30
    y = anchors(p, y, [
        "名字改写与共享 embedding：vllm/model_executor/models/deepseek_mtp.py:334、:349、:494-500、:531-561",
        "stacked / 专家映射：同文件 :300-325、:444-477；层完整性校验 :510-527",
        "认层号：vllm/model_executor/models/utils.py:543-568",
        "运行期共享：vllm/v1/spec_decode/llm_base_proposer.py:1431、:1475-1515（embedding）、"
        ":1555-1584（lm_head）、:1586-1600（topk 缓冲）、:1602-1613（index_share 开关）",
        "step 0 / step 1+ 的 top-k 复用：vllm/v1/spec_decode/llm_base_proposer.py:584-616",
        "config 字段改写：vllm/config/speculative.py:647-693、:838、:915、:1031",
    ]) + 30
    y = concl(p, y,
              "<b>一句话记住这一页：</b>MTP 权重 = checkpoint 里第 N 层往后的那几层；"
              "加载时改名字、<b>embedding 只留一份</b>，运行期再把 <b>lm_head 换成 target 的同一个对象</b>；"
              "少加载一层会在启动时直接报错。") + 34
    legend(p, y)
