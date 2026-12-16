---
name: auto-eval
description: 仅用于对 $auto-label（指代分割）与 $question-det（多页试卷框题）的输出结果进行严格只读、独立盲审的自动化质量评估、多层级指标量化、缺陷归因与返修工单生成；由当前 Agent 直接查看高信噪比取证图完成视觉核验并导出完整报告包（不修改原标注目录）。
---

# 当前 Agent 主导的独立自动评估与深度质检（`$auto-eval`）

## 任务路由与严格隔离铁律（必读）

- **适用场景**：对 `$auto-label`（单图/批量指代分割）或 `$question-det`（多页试卷/教辅套卷框题）的会话目录、导出目录、`project.json`、`annotations.json`、`questions.json` 或 ZIP 数据包进行**独立质检（无真值 Reference-Free）**、**有真值基准评测（Reference-Based GT）**、或 **A/B 版本回归对比**。
- **严格只读隔离**：`$auto-eval` 严禁修改、覆盖或写入待评估的原标注目录！所有评估状态、视觉取证图与报告均写入独立的 `--output-dir <eval_dir>`。
- **反自确认偏置（盲审原则）**：评估阶段不得轻信原标注 Agent 的 `visual_ack` 或 `visual_review_conclusion`。`get_eval_brief` 默认屏蔽原标注自评结论，直到所有视觉判定完成后由 `compute_eval_summary` 统一解盲并计算**原标注自检诚实度（Self-Audit Calibration）**。
- **主模型边界**：你就是本流程的独立质检专家。本地 `scripts/run.py` 仅负责确定性 L1 探针、可选 GT 匹配、6 类高信噪比取证图合成、多层级评分汇总与报告导出，**不调用任何外部大模型**。

## 准备与参考文档

1. 先运行 `check --project-root <项目根路径>` 验证本地 `backend/eval_engine/` 可用。
2. 按待评任务阅读对应评分标准与 32 项缺陷编码速查：
   - 指代分割任务（`grounding`）：阅读 [rubric-grounding.md](references/rubric-grounding.md)
   - 多页试卷框题任务（`question-det`）：阅读 [rubric-qdet.md](references/rubric-qdet.md)
   - 全部 CLI 子命令与 15 个工具 JSON 示例：阅读 [commands.md](references/commands.md)
3. 使用 `init <待评路径> --output-dir <独立评估目录> [--task auto|grounding|question-det] [--gt <GT路径>] [--profile strict|standard|fast]` 建立评估会话。

## 七阶段闭环执行规程（同一会话串行调用）

通过 `tool <评估目录> --name <工具名> --args-file <JSON文件>` 提交参数：

1. **领取盲审任务书（`get_eval_brief`）**：获取 L1 客观维度分、L1 告警列表及按风险排序的 `unaudited_p0` / `unaudited_p1` 队列。
2. **残余漏检扫描（`render_residual_map`）**：先用 `view_image` 查看 `init` 自动生成的（或按页生成的）**残余漏检排查图**（已标区压暗、未标区高亮）。发现明显漏标核心主体、漏标内部细粒度子件、漏框题目/小题/配图/手写/公共材料时，立即调用 `record_missed_findings` 登记 `FN`；若确认无漏框，对 `residual::*` 录入 `record_item_verdict(status="pass")`（同时清除软像素误报）。
3. **逐项隔离核验（`render_item_spotlight`）**：按 `P0 → P1` 顺序分批生成「左干净原图 | 右单目标叠层+标尺」隔离特写卡片，彻底消除密图遮挡盲区；逐张用 `view_image` 看图后调用 `record_item_verdict` 写入多维 0–5 子分、状态与标准化缺陷编码。
4. **关系、跨页与高清边界复核**：
   - `render_relation_audit`：审查 `grounding` 的 `text` vs `text_ref`、母体 vs `part`、空间序数，或 `question-det` 的大题-小题、配图、手写、公共材料、例题-解析归属连线；
   - `render_cross_page_audit`（仅 `question-det` 多页卷）：逐对审查相邻页底/顶 45% 拼图，重点死守 **S0 缺页断层严禁误连红线（`Q-XPG-01`）**；
   - `inspect_eval_crop` / `cross_check_oracle` / `run_eval_python`：对疑似切字、留白、小部件边界、孔洞扣缺、或争议坐标进行 2x–4x 放大与只读像素测量；
   - `render_gt_diff`（仅 GT 模式）：查看绿=TP、红=FP、蓝=FN 像素差分图。
5. **解盲汇总与多层级量化（`compute_eval_summary`）**：全部 `P0` 必检项（`strict` 档同时要求 ≥50% `P1` 项）核验完毕后调用 `compute_eval_summary`，系统自动解盲原标注自检结论，返回：
   - 综合得分（0–100）、评级（`S/A/B/C/D`）、门禁决策（`PASS/CONDITIONAL_REWORK/REWORK/REJECT`）与 S0 否决详情；
   - 六大维度得分 + **按任务自适应多层级指标**（`grounding`: `object → query → image → project`；`question-det`: `region → entity → relation → page → exam_set`）；
   - 原标注自检诚实度（`self_audit_calibration`）、帕累托 Top 缺陷与六大工程根因归因。
6. **签字确认与封板（`confirm_eval_review` → `finish`）**：基于实际看图证据与汇总结果撰写详尽中文 `executive_summary` 与可选 `system_recommendations`，调用 `confirm_eval_review` 后再调用 `finish`。
7. **校验与多形态导出（`review` → `export`）**：输出 `eval_report.json`、`eval_report.md`、`eval_dashboard.html`、`fix_plan.json` 与分层次指标 CSV。多版本对比用 `compare`，多份评估汇总用 `batch-summary`（L5 批次级）。

## 关键硬性护栏

- 任何 `record_item_verdict` / `record_missed_findings` 必须引用真实存在的 `evidence_ids`，禁止无图盲判。
- 所有缺陷编码必须来自标准 64 项 Error Taxonomy（`G-*` 或 `Q-*`），严禁随意造码。
- 触发任一 `S0` 致命缺陷将自动触发一票否决（最高仅可评为 `C/REWORK` 或 `D/REJECT`）。
- 导出默认拒绝未封板会话；仅在用户明确需要草稿时使用 `--allow-partial`。
