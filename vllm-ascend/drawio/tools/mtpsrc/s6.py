"""⑥ 时序：一次带 MTP 的 step（V1 主路径）。"""
from common import legend
from dg import Doc
from seq import Seq

TITLE = "⑥ 时序：一次带 MTP 的 step（V1 主路径，K 个草案）"
SUB = ("一句话：<b>调度 → 准备输入 → 一次前向 → 拒绝采样 → 记账 → 起草</b>；"
       "每一步都带行号，可以照着翻源码。草案在 step 的<b>后半段</b>才生成，"
       "下一轮调度才用得上。")


def build(doc: Doc) -> None:
    p = doc.page("⑥ 一次 step 时序", pw=2000, ph=2400)
    s = Seq(p, lanes=[("sch", "Scheduler 调度器", "edge"),
                      ("ec", "EngineCore", "edge"),
                      ("mr", "GPUModelRunner", "neutral"),
                      ("tg", "Target 主模型", "cloudp"),
                      ("rs", "RejectionSampler", "cloudp"),
                      ("dr", "Drafter（MTP）", "cloudd")],
            lane_w=330, title=TITLE, subtitle=SUB,
            lane_roles={"sch": "proc1", "ec": "proc2", "mr": "proc3",
                        "tg": "proc4", "rs": "proc5", "dr": "proc1"})

    s.phase("① 调度：把上一轮起草的 K 个 token 排进这一轮")
    s.step("sch", "schedule()：每个请求排 1+K 行", "scheduler.py:663-681",
           "num_new_tokens = num_tokens_with_spec + placeholders − num_computed_tokens",
           role="edge")
    s.step("sch", "填 scheduled_spec_decode_tokens；清空 spec_token_ids",
           "scheduler.py:823-839", role="edge")
    s.step("sch", "allocate_slots(num_lookahead_tokens=K)", "scheduler.py:741-745",
           "给起草器多留 K 个 KV 槽", role="edge")
    s.msg("sch", "ec", "SchedulerOutput（含草案）", mode="sync", role="ctrl")
    s.msg("ec", "mr", "execute_model()", mode="sync", role="ctrl")

    s.phase("② 准备输入：草案变成 1+K 行查询")
    s.step("mr", "update_req_spec_token_ids：草案写进 token_ids_cpu",
           "gpu_model_runner.py:1521-1533", role="neutral")
    s.step("mr", "positions = 已算 + 行号；compute_slot_mapping",
           "gpu_model_runner.py:2196-2209", role="neutral")
    s.step("mr", "_calc_spec_decode_metadata：三组 logits 索引",
           "gpu_model_runner.py:2833-2906", "N 行验证 + 每请求 1 行 bonus", role="data")

    s.phase("③ 一次前向：主模型算出 1+K 行")
    s.msg("mr", "tg", "input_ids / positions / attn_metadata", mode="data", role="data")
    s.step("tg", "backbone 前向 → hidden [T, H]（已过 final norm）",
           "deepseek_v2.py:1589-1592", role="cloudp")
    s.msg("tg", "mr", "hidden_states", mode="return", role="data")
    s.step("mr", "logits = compute_logits(hidden[logits_indices])",
           "gpu_model_runner.py:4498-4499", role="neutral")

    s.phase("④ 验证：拒绝采样")
    s.msg("mr", "rs", "logits [N+B, V] + SpecDecodeMetadata + draft_probs",
          mode="data", role="data")
    s.step("rs", "bonus 行先按 target 分布采", "rejection_sampler.py:148-162",
           role="cloudp")
    s.step("rs", "逐位判定：贪心比 argmax；随机比 p_t ÷ p_d",
           "rejection_sampler.py:760-761、:864-877", role="cloudp")
    s.step("rs", "被拒位从残差补位；全中追加 bonus",
           "rejection_sampler.py:1054、:887-893", role="cloudp")
    s.msg("rs", "mr", "sampled_token_ids [B, K+1]（空位 -1）", mode="return", role="data")

    s.phase("⑤ 记账与回写")
    s.step("mr", "parse_output 去 -1 → 每个请求实际接受的 token",
           "gpu_model_runner.py:3763-3772", role="neutral")
    s.msg("mr", "ec", "ModelRunnerOutput", mode="return", role="ctrl")
    s.msg("ec", "sch", "update_from_output", mode="sync", role="ctrl")
    s.step("sch", "接受数 = 产出 − 1；被拒数回退 num_computed_tokens",
           "scheduler.py:2041-2059", role="edge")
    s.step("sch", "append_output_token_ids；记 spec_decode 指标",
           "scheduler.py:2098-2101、:2060-2066", role="edge")

    s.phase("⑥ 起草：用本步隐状态猜下一轮的 K 个")
    s.msg("mr", "dr", "target_hidden_states + next_token_ids（gpu_model_runner.py:5262-5268）",
          mode="data", role="data")
    s.step("dr", "set_inputs_first_pass：id 左移、末位换 next_token",
           "llm_base_proposer.py:847-855", role="cloudd")
    s.step("dr", "MTP forward #0 → 第 1 个草案", "llm_base_proposer.py:593-608",
           "V1 不传 spec_step_idx → 恒跑第 0 层", role="cloudd")
    s.step("dr", "循环 K−1 次：每步 1 行查询，hidden 回灌",
           "llm_base_proposer.py:692-771", role="cloudd")
    s.msg("dr", "mr", "draft_token_ids [B, K]", mode="return", role="data")
    s.step("mr", "_copy_draft_token_ids_to_cpu：独立 stream + event",
           "gpu_model_runner.py:4905-4940", role="data")
    s.msg("mr", "ec", "take_draft_token_ids()（gpu_model_runner.py:4899-4903）",
          mode="return", role="ctrl")
    s.msg("ec", "sch", "update_draft_token_ids", mode="sync", role="ctrl")
    s.step("sch", "request.spec_token_ids = 新草案（下一轮 ① 用）",
           "scheduler.py:2468-2487", role="edge")

    s.note(("sch", "dr"),
           "一次 step 结束：每个请求实际前进 1 + 接受数 个 token。"
           "被拒位置的 KV 留在槽里不擦除，下一轮同一批槽位被新数据覆盖。",
           role="neutral")
    legend(p, s._layout_rows(dry=True) + 44)
