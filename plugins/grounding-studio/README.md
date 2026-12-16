# Grounding Studio Codex Plugin (v0.8.0)

单插件包含三套**严格隔离、各司其职**的专业技能（标注 + 评估闭环）。使用前请按任务类型选择唯一匹配的技能，**严禁混用脚本、会话或导出格式**。

## 三技能任务路由表

| 维度 | `$auto-label`（多粒度指代与分割） | `$question-det`（多页试卷/教辅套卷框题） | `$auto-eval`（独立只读自动评估与质检） |
| :--- | :--- | :--- | :--- |
| **适用任务** | 自然场景、实验器材、电路图、UI/图表中的目标指代、内部细粒度部件、点/线/文本/拒识标注、像素级二值掩码 | 试卷、练习册、教辅、作业本等**按套卷组织的多页图片**题目框选、小题拆分、分离配图、公共题干、手写拆类、跨页衔接与残缺定标 | 对 `$auto-label` 与 `$question-det` 产物做**严格只读独立盲审质检**、GT 基准评测、A/B 回归对比、多层级指标量化与根因诊断 |
| **组织层级** | 单图会话（可 `merge` 合并为项目） | **整套试卷（Exam Set / 多页有序序列）** | **多层级自适应**（指代：`object→query→image→project→batch`；试卷：`region→entity→relation→page→exam_set→batch`） |
| **数据模型** | 10 类 Query + `elements`/`expressions` | 13 类细粒度区域 + 8 类关系 + 7 类残缺 | 6 维评分 + 64 项标准缺陷编码 + 6 类工程根因 + S0 硬红线门禁 + `fix_plan.json` |
| **CLI 入口** | `npm run plugin -- <cmd>` | `npm run plugin:qdet -- <cmd>` | `npm run plugin:eval -- <cmd>`（`skills/auto-eval/scripts/run.py`） |
| **专属工具** | `run_segment_image`、`run_doubao_grounding`、`inspect_region`/`extract_region`/`refine_mask`、`run_python` | `inspect_page`、`crop_zoom`、`render_boundary_strip`、`link_cross_page`、像素漏框审计 | `get_eval_brief`（盲审）、`render_residual_map`、`render_item_spotlight`、`render_relation_audit`、`render_cross_page_audit`、`inspect_eval_crop`、`render_gt_diff`、`run_eval_python`、`record_item_verdict`、`record_missed_findings`、`compute_eval_summary` |
| **主要产物** | `project.json`、`annotations.json`、`masks/`、`*-refseg.zip` | `questions.json`、`project.json`、`overview_grid.jpg`、`crops/` | `eval_report.json`、`eval_report.md`、`eval_dashboard.html`、`fix_plan.json`、分层 CSV、A/B Diff |

### 3. `$auto-eval`（独立只读评估）

```bash
npm run plugin:eval -- check --project-root .
npm run plugin:eval -- init ./test/1/out/row-0129-qdet --output-dir ./eval_out/row-0129-qdet --profile strict
# 串行调用 tool: get_eval_brief -> render_residual_map / render_item_spotlight / render_relation_audit / inspect_eval_crop -> record_item_verdict / record_missed_findings -> compute_eval_summary -> confirm_eval_review -> finish
npm run plugin:eval -- review ./eval_out/row-0129-qdet
npm run plugin:eval -- export ./eval_out/row-0129-qdet
npm run plugin:eval -- compare ./eval_a ./eval_b --output-dir ./eval_diff
npm run plugin:eval -- batch-summary ./eval_1 ./eval_2 --output-dir ./eval_batch
```

**当前 Codex Agent 是主模型。** 两个技能都不调用项目内置的外部大模型循环（不读取 `REFDET_BASE_URL` / `REFDET_API_KEY`），而是由当前会话的 Agent 直接看图、做语义规划与定位、调用确定性本地工具、查看渲染图验收并修正。

## 目录结构

```text
grounding-studio/
├── plugin.json                      # Agent Plugins 标准入口 (v0.7.0)
├── .codex-plugin/plugin.json         # Codex 兼容入口 (v0.7.0)
├── assets/icon.svg
└── skills/
    ├── auto-label/                  # $auto-label：10 类多粒度指代与分割
    │   ├── SKILL.md
    │   ├── agents/openai.yaml
    │   ├── references/workflow.md
    │   ├── references/commands.md
    │   ├── references/vision-python.md
    │   └── scripts/run.py
    └── question-det/                # $question-det：多页套卷题目框选
        ├── SKILL.md
        ├── agents/openai.yaml
        ├── references/spec.md
        └── scripts/run.py
```

## 安装

仓库 `.agents/plugins/marketplace.json` 已注册本地源 `grounding-studio-local`：

```bash
codex plugin marketplace add .
codex plugin add grounding-studio@grounding-studio-local
```

插件运行时需指向本地 Grounding Studio 仓库（`--project-root <path>` 或环境变量 `GROUNDING_STUDIO_ROOT`）；脚本会自动切入 `backend/.venv/bin/python`。

## 快速命令

### 1. `$auto-label`（指代与分割）

```bash
npm run plugin -- check --project-root .
npm run plugin -- init frontend/public/images/bedroom.jpg --output-dir out/bedroom
# 串行调用 tool: save_description -> plan_queries -> [run_segment_image / run_python / inspect_region] -> upsert_annotation -> render_and_verify -> confirm_visual_review -> finish
npm run plugin -- review out/bedroom
npm run plugin -- export out/bedroom --status done
npm run plugin -- merge out/img1 out/img2 --output-dir out/combined --status done
npm run plugin -- upload out/combined --api-url http://127.0.0.1:8174/api --merge-remote
```

### 2. `$question-det`（多页套卷框题）

```bash
npm run plugin:qdet -- check --project-root .
npm run plugin:qdet -- init ./exam_pages --output-dir out/exam_set --document-name "七下数学月考卷"
# 串行调用 tool: inspect_page / crop_zoom -> set_page_meta -> upsert_page_regions -> upsert_relations -> render_boundary_strip -> link_cross_page -> render_and_verify -> confirm_visual_review -> finish
npm run plugin:qdet -- review out/exam_set
npm run plugin:qdet -- export out/exam_set --render-crops --status done
# 可上传至默认框题项目，或带 --as-workspace 直接在平台新建独立套卷（Exam Set）
npm run plugin:qdet -- upload out/exam_set/export --api-url http://127.0.0.1:8174/api --as-workspace
```

## 验证测试

```bash
npm run test:plugin
```
