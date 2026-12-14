---
name: question-det
description: 仅用于多页试卷/教辅/作业本套卷（Exam Set）的多边形题目框选与关系图标注（13 类细粒度区域、8 类结构关系、7 类残缺定标、0-1000 标尺看图、像素漏框审计与跨页衔接）；由当前 Agent 直接看图并驱动确定性工具完成（通用物体指代/分割请改用 $auto-label）。
---

# 当前 Agent 主导的多页试卷框题（`$question-det`）

## 任务路由边界（必读）

- **使用 `$question-det` 的场景**：试卷、练习册、作业本、教材扫描件或拍照页等**按套卷（Exam Set）组织的单页或多页题目框选**，包括大题/题干/小题拆解、分离配图绑定、公共题干/完形材料共享、手写解答拆类、例题与印刷解析、跨页续接与缺页断层防护。
- **严禁使用 `$question-det` 的场景**：如果用户的任务是**自然图像/实验器材/电路图的物体指代、内部零件分割、点/线/文本 Query、一物多表或像素级二值 masks**，**立即切换到 `$auto-label` 技能**，不要用 `$question-det` 标注通用物体，也不要混用两套脚本或 `project.json` 结构。

你就是本流程的主模型：直接查看整套试卷的有序原图、使用内置标尺工具定位精确坐标、提交细粒度多边形与结构关系、对照像素审计与高清验收图修正并导出。本地 `scripts/run.py` 只负责套卷会话持久化、版面先验、标尺看图与放大、确定性与像素审计、防遮挡 Macro/Fine 渲染与导出，**不调用外部大模型，也不依赖指代分割引擎**。

## 准备

1. 阅读 [spec.md](references/spec.md) 掌握 13 类细粒度类别、8 类关系、7 类残缺状态与全部 10 个工具参数。
2. 先运行 `check --project-root <项目根路径>` 验证本地 Python/Pillow 与 `backend/question_det.py` 可用。
3. 使用 `init <图片目录或有序图片路径...> --output-dir <会话目录> --document-name "<套卷名称>"` 建立整套试卷会话，返回有序每页原图路径与版面分栏先验。**必须逐页实际查看原图**。

## 逐步执行（同一会话串行调用）

通过 `tool <会话目录> --name <工具名> --args-file <JSON文件>` 提交参数：

1. **标尺巡检与局部放大（替代手写临时 Python 脚本！）**：
   - 调用 `inspect_page(page_index=i, with_overlay=false)` 生成带 **0–1000 原图 X/Y 坐标刻度尺**的高清全页图，直接读取精确边界坐标；
   - 对密集小题、小配图、绕图手写或模糊边界调用 `crop_zoom(page_index=i, bbox=[x1,y1,x2,y2], with_overlay=true)` 生成带原图坐标标尺的局部放大图。
2. `set_page_meta`：记录每页 `printed_page_no`、`layout_type`（`single_column` / `double_column` / `triple_column` / `mixed` / `double_spread` / `non_question`）、`section_titles`（大题标题/卷头排除项）与分栏线。
3. `upsert_page_regions`：逐页提交全部细粒度多边形区域（归一化 `0..1000`）：
   - 双字段：`q_label`（展示号，如 `Q1` / `Q2(1)` / `Q5-1` / `M1` / `H2` / `E1`）+ `bind_id`（全局唯一绑定键）；
   - **小题必须拆为 `sub_question`** 并通过 `parent_bind_id` 关联至大题 `question_stem`；
   - **公共题干、共用图、完形短文**拆为多边形 `shared_stem` / `shared_figure` / `shared_table`，各子题通过关系绑定；
   - **手写解答**拆开标为 `handwritten_answer` 并绑定对应题目/小题；
   - **例题与印刷解析**分别标为 `example_question` / `printed_solution` 并绑定；
   - 倾斜/L形绕排/绕图手写使用任意多边形 `polygon` 精确贴合；**严禁自交多边形、严禁把底部大片空白答题区包入题框、严禁切断印刷字符边缘**。
4. `upsert_relations`：提交 `sub_question_of`、`uses_shared_stem`、`uses_shared_figure`、`figure_of`、`handwriting_of`、`solution_of`、`continuation_of` 等显式关系。
5. `render_boundary_strip` + `link_cross_page`：对相邻页 $(p, p+1)$ 生成底/顶拼图核验真实跨页续接 vs 缺页断层（印刷页码跳号或语义不连贯时严禁合并，分别标 `incomplete_tail` / `incomplete_head`）。
6. `render_and_verify`：执行**结构校验 + 像素审计**（检测自交多边形、同题子区域异常重叠、图题号不匹配、跨页跳号、未覆盖笔迹漏框 `UNCOVERED_INK_BLOCK`、底部过度留白 `EXCESSIVE_WHITESPACE_BOX`、边缘字迹裁切 `BORDER_INK_CLIP`），输出：
   - **`overview_macro_path`**（Macro 样例总览图，防遮挡标签）
   - **`overview_fine_path`**（Fine 细粒度总览图，防遮挡标签）
   - **`page_verify_paths`**（每页高清单页核验图）
   - **`preview_revision`**
   **必须打开总览图及存在像素告警的单页高清图肉眼验收**；如仍有错漏，用 `crop_zoom` 复查并修正后重新 `render_and_verify`。
7. `confirm_visual_review`：仅在实际看过最新渲染图且确认无待修问题后，提交对应 `preview_revision`、检查结论 `conclusion`（以及可选 `checked_pages` / `checked_cross_page`）。
8. `finish` → `review` → `export`：导出 `questions.json`、`project.json`（可直接导入 Grounding Studio 试卷工作台或通过 `upload --as-workspace` 新建独立套卷）、`overview_grid.jpg`、`overview_fine_grid.jpg`、逐页叠加图与可选单题裁切 `crops/`。
