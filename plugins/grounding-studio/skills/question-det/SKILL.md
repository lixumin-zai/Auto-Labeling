---
name: question-det
description: 由当前 Agent 直接看多页试卷/教辅图片，完成细粒度多边形题目标注（双字段 q_label + bind_id、小题拆解、跨栏与分离配图、公共题干与完形绑定、手写解答拆类、例题与解析分类、跨页衔接与残缺题标定），经确定性校验与双视图拼图看图确认后导出 questions.json 与 Grounding Studio project.json。
---

# 当前 Agent 主导的多页题目框选（`$question-det`）

你就是本流程的主模型：直接查看多页原图、识别版面与细粒度多边形、建立跨栏/跨页/父子/公共题干/手写关系、查看渲染拼图并修正。本地 `scripts/run.py` 只负责状态持久化、版面先验、确定性校验、Macro/Fine 双视图渲染与导出，不另行调用外部大模型。

## 准备

1. 阅读 [spec.md](references/spec.md) 掌握 13 类细粒度类别、8 类显式关系、7 类残缺状态与命令参数。
2. 先运行 `check --project-root <项目根路径>` 验证本地 Python/Pillow 与 `backend/question_det.py` 可用。
3. 使用 `init <图片目录或有序图片路径...> --output-dir <会话目录>` 建立多页持久化会话，返回每页原图路径与版面分栏先验。**必须逐页用看图工具实际查看每张原图**。

## 逐步执行（同一会话串行调用）

通过 `tool <会话目录> --name <工具名> --args-file <JSON文件>` 提交参数：

1. `set_page_meta`：记录每页 `printed_page_no`、`layout_type`（含 `double_spread` / `non_question`）、`section_titles`（排除项清单）与分栏线。
2. `upsert_page_regions`：逐页提交全部细粒度多边形区域（归一化 `0..1000`）：
   - 双字段：`q_label`（非唯一展示号，如 `Q1` / `Q2(1)` / `Q5-1` / `M1` / `H2` / `E1`）+ `bind_id`（全局唯一绑定键）；
   - **小题必须拆为 `sub_question`** 并通过 `parent_bind_id` 关联至大题 `question_stem`；
   - **公共题干、共用图、完形短文**拆为多边形 `shared_stem` / `shared_figure` / `shared_table`，各子题通过关系绑定；
   - **手写解答**拆开标为 `handwritten_answer` 并绑定对应题目/小题；
   - **例题与印刷解析**分别标为 `example_question` / `printed_solution` 并绑定；
   - 倾斜/L形绕排/绕图手写使用任意多边形 `polygon` 精确贴合；并排图带与跨栏分离配图严禁合框吞并邻题。
3. `upsert_relations`：提交 `sub_question_of`、`uses_shared_stem`、`uses_shared_figure`、`figure_of`、`handwriting_of`、`solution_of`、`continuation_of` 等显式关系。
4. `render_boundary_strip` + `link_cross_page`：对相邻页 $(p, p+1)$ 生成底/顶拼图核验真实跨页续接 vs 缺页断层（印刷页码跳号或语义不连贯时严禁合并，分别标 `incomplete_tail` / `incomplete_head`）。
5. `render_and_verify`：执行确定性校验（重叠、图题号匹配、关系完整性、孤立图、残缺审计），输出 **`overview_grid.jpg`（样例同款 Macro）** 与 **`overview_fine_grid.jpg`（Fine 细粒度）** 及 `preview_revision`。**必须打开两张总览图肉眼验收**，发现问题立即修正并重渲。
6. `confirm_visual_review`：仅在实际看过最新渲染图且确认无待修问题后，提交对应 `preview_revision` 与检查结论。
7. `finish` → `review` → `export`：导出 `questions.json`、`project.json`（可直接导入 Grounding Studio 前端微调多边形）、`overview_grid.jpg`、`overview_fine_grid.jpg`、逐页叠加图与可选单题裁切 `crops/`。
