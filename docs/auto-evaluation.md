# 独立自动评估与多层级质检系统（Auto-Evaluation v0.8.0）

[项目首页](../README.md) · [指代标注](grounding.md) · [试卷框题](question-detection.md) · [Agent Harness](agent-harness.md)

打开 [自动评估工作台](http://localhost:5174/#/auto-eval)，或使用 Codex 插件第三技能 `$auto-eval`（`npm run plugin:eval`）与离线评估 CLI（`npm run auto-eval`）。

---

## 1. 核心设计原则

1. **严格只读隔离**：评估模块绝不修改、覆盖或写入待评估的原标注会话或导出目录；所有证据图、报告与返修工单写入独立 `eval_dir` 或独立的 SQLite `eval_reports` 表。
2. **反自确认偏置（盲审 + 自检诚实度校准）**：评估初始化时自动屏蔽原标注 Agent 的 `visual_ack` / `visual_review_conclusion`，待独立视觉审图结束后由 `compute_eval_summary` 统一解盲，量化「伪确认（False Confidence）」与「内置校验器盲区」。
3. **三层证据融合**：`L1 确定性与像素/拓扑探针` × `L2 独立视觉高信噪比取证核验` × `L3（可选）GT 最优匈牙利匹配`。
4. **按任务自适应的多层级指标体系**：
   - **指代分割 (`grounding`)**：`L1 对象/图元级 (object)` → `L1 Query 级 (query)` → `L2 单图级 (image)` → `L3 项目级 (project)` → `L5 批次级 (batch)`
   - **多页试卷框题 (`question-det`)**：`L1 区域/对象级 (region)` → `L2 逻辑题实体 & 8 类关系级 (entity / relation)` → `L3 单页级 (page)` → `L4 整套试卷级 (exam_set)` → `L5 批次级 (batch)`

---

## 2. 六大评估维度与质量门禁

- **总分合成**：六大维度加权基础分减去严重度惩罚 $\min(35, 12 N_{S0} + 4 N_{S1} + 1 N_{S2})$。
- **质量等级与硬红线**：
  - `S`（≥92 且 $S0=0, S1=0, S2 \le 2$）→ `PASS`
  - `A`（≥85 且 $S0=0, S1=0$）→ `PASS`
  - `B`（≥70 且 $S0=0, S1 \le 3$）→ `CONDITIONAL_REWORK`
  - `C`（50–69.9 或触发任意 `S0` 一票否决）→ `REWORK`
  - `D`（<50 或 $S0 \ge 3$）→ `REJECT`
- **64 项标准化缺陷编码**：`G-LOC/BND/SEM/CAT/NEG/COV/REL/PRO`（32 项）与 `Q-REC/EXC/GEO/CAT/REL/XPG/CMP/PRO`（32 项），并自动归因至 6 类工程根因（`RC-PROMPT` / `RC-TOOL-ROUTE` / `RC-PERCEPTION` / `RC-RELATION` / `RC-SELF-CHECK` / `RC-DATA-NOISE`）。

---

## 3. 快速使用方式

### 3.1 Codex 插件当前 Agent 主导盲审（`$auto-eval`，零额外 LLM 费用）

```bash
npm run plugin:eval -- check --project-root .
npm run plugin:eval -- init ./test/1/out/row-0129-qdet --output-dir ./eval_out/row-0129-qdet --profile strict
# 串行调用 tool: get_eval_brief -> render_residual_map / render_item_spotlight / render_relation_audit /
# render_cross_page_audit / inspect_eval_crop -> record_item_verdict / record_missed_findings ->
# compute_eval_summary -> confirm_eval_review -> finish
npm run plugin:eval -- review ./eval_out/row-0129-qdet
npm run plugin:eval -- export ./eval_out/row-0129-qdet
npm run plugin:eval -- compare ./eval_a ./eval_b --output-dir ./eval_diff --label-a v0.7 --label-b v0.8
npm run plugin:eval -- batch-summary ./eval_1 ./eval_2 --output-dir ./eval_batch
```

### 3.2 离线评估 Harness CLI（支持 L1 零费用或 `--vlm` 独立高阶裁判盲审）

```bash
# 仅运行 L1 多层级探针 + 6 类取证图 + HTML 看板与 fix_plan.json（零费用）
npm run auto-eval -- ./test/1/out/row-0129 -o ./eval_out/row-0129

# 启用独立高阶 VLM 盲审（读取 EVAL_JUDGE_MODEL / REFDET_VERIFIER_MODEL）
npm run auto-eval -- ./test/1/out/row-0129-qdet -o ./eval_out/row-0129-qdet --vlm --max-cost 1.5
```

### 3.3 FastAPI 接口与前端工作台

- `GET /api/eval/schema` — 完整评分标准、多层级目录与 64 项缺陷编码表
- `POST /api/eval/run` / `POST /api/jobs/auto-eval` — 同步或后台异步评估工作区、内存项目或本地产物目录
- `GET /api/eval/reports` / `GET /api/eval/reports/{id}` / `GET /api/eval/reports/{id}/html` — 查看报告与交互看板
- `POST /api/eval/compare` / `POST /api/eval/batch-summary` — A/B 回归对比与 L5 批次级总评测
