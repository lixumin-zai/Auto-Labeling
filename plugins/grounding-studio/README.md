# Grounding Studio Codex Plugin (v0.7.0)

单插件包含两套**严格隔离、各司其职**的标注技能。使用前请先按任务类型选择唯一匹配的技能，**严禁混用两套技能的脚本、会话或导出格式**。

## 双技能任务路由表

| 维度 | `$auto-label`（多粒度指代与分割） | `$question-det`（多页试卷/教辅套卷框题） |
| :--- | :--- | :--- |
| **适用任务** | 自然场景、实验器材、电路图、UI/图表中的目标指代、内部细粒度部件、点/线/文本/拒识标注、像素级二值掩码 | 试卷、练习册、教辅、作业本等**按套卷组织的多页图片**题目框选、小题拆分、分离配图、公共题干、手写拆类、跨页衔接与残缺定标 |
| **组织层级** | 单图会话（可 `merge` 合并为项目） | **整套试卷（Exam Set / 多页有序序列）** |
| **数据模型** | 10 类 Query（`point`/`line`/`text`/`basic_category`/`text_ref`/`state`/`spatial`/`ordinal`/`part`/`no_target`）+ `elements`/`expressions` | 13 类细粒度区域 + 8 类结构关系边 + 7 类残缺状态（`q_label` + `bind_id` 双字段 `QuestionDetectionDocument`） |
| **CLI 入口** | `npm run plugin -- <cmd>`（`skills/auto-label/scripts/run.py`） | `npm run plugin:qdet -- <cmd>`（`skills/question-det/scripts/run.py`） |
| **专属工具** | `run_segment_image`（文本分割验收）、`run_doubao_grounding`、`inspect_region`/`extract_region`/`refine_mask`、`run_python`（子进程隔离沙箱）、`also_query_ids` | `inspect_page`（0-1000 标尺全页图）、`crop_zoom`（0-1000 标尺局部放大）、`render_boundary_strip`、`link_cross_page`、像素漏框/留白/裁切审计 |
| **视觉验收** | 防遮挡标签叠加图 + 高密度分层对比图（Macro vs Fine/Text/Point/Line） | `overview_grid.jpg`（Macro 样例视图）+ `overview_fine_grid.jpg`（Fine 细粒度视图）+ 高清逐页验收图 |
| **主要产物** | `project.json`、`annotations.json`、原分辨率 `masks/`、`*-refseg.zip` | `questions.json`、`project.json`、`overview_grid.jpg`、`overview_fine_grid.jpg`、逐页叠加图、可选 `crops/` |
| **平台上传** | `PUT /api/projects/grounding` | `PUT /api/projects/question-det` 或 `POST /api/workspaces`（独立套卷） |
| **不适用场景** | 不要用于多页试卷框题、小题关系或跨页衔接 | 不要用于物体指代分割、点/线/部件掩码或单图多表达 |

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
