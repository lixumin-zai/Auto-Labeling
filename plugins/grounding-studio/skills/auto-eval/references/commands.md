# `$auto-eval` CLI 子命令与 15 个工具参数参考 (v0.8.0)

仓库快捷命令：`npm run plugin:eval -- <subcommand> ...`（或直接运行 `scripts/run.py` 并加 `--project-root`）。

## 1. CLI 子命令

```bash
# 环境与引擎校验
npm run plugin:eval -- check --project-root .

# 只读初始化独立评估会话（自动识别 grounding / question-det，自动生成首批残余漏检排查图）
npm run plugin:eval -- init ./test/1/out/row-0129-qdet --output-dir ./eval_out/row-0129-qdet --profile strict

# 有真值 GT 基准评测模式
npm run plugin:eval -- init ./pred_dir --output-dir ./eval_out/gt_bench --gt ./gt_project.json

# 检查评估完整度（未完成退出码 2）
npm run plugin:eval -- review ./eval_out/row-0129-qdet

# 导出完整报告包（eval_report.json / eval_report.md / eval_dashboard.html / fix_plan.json / 分层 CSV）
npm run plugin:eval -- export ./eval_out/row-0129-qdet

# A/B 回归对比（Mode C）
npm run plugin:eval -- compare ./eval_v07 ./eval_v08 --output-dir ./eval_diff --label-a v0.7 --label-b v0.8

# 多份评估汇总为 L5 批次级总评测报告
npm run plugin:eval -- batch-summary ./eval_out/set1 ./eval_out/set2 --output-dir ./eval_out/batch_report
```

## 2. 会话工具调用示例（`tool <eval_dir> --name <tool>`）

### 2.1 `get_eval_brief`（盲审任务书，屏蔽原自评）
```json
{"priority_filter": ["P0", "P1"]}
```

### 2.2 `render_residual_map`（残余漏检排查图）
```json
{"page_index": 0, "dim_alpha": 0.62}
```

### 2.3 `render_item_spotlight`（逐项隔离特写卡片，每张最多 6 格）
```json
{"item_ids": ["p0_q01", "p0_q02", "p0_q03"], "mode": "side_by_side", "max_per_sheet": 6}
```

### 2.4 `render_relation_audit`（结构与关系专审图）
- `grounding` 可选 `focus`: `"all" | "hierarchy" | "text_vs_ref" | "spatial_order"`
- `question-det` 可选 `focus`: `"all" | "hierarchy" | "figures" | "handwriting" | "shared_materials"`
```json
{"page_index": 0, "focus": "all"}
```

### 2.5 `render_cross_page_audit`（跨页衔接与缺页断层条，仅 `question-det`）
```json
{"page_pairs": [[0, 1]]}
```

### 2.6 `inspect_eval_crop`（2x–4x 高清边界放大镜）
```json
{"target_id": "p0_q03", "enhance": "contrast", "with_overlay": true, "zoom": 3.0}
```

### 2.7 `cross_check_oracle`（客观边缘梯度交叉佐证）
```json
{"item_id": "p0_q03"}
```

### 2.8 `run_eval_python`（隔离只读像素测量沙箱）
```json
{"page_index": 0, "code": "print('size:', width, height)\nresult = {'w': width, 'h': height}"}
```

### 2.9 `render_gt_diff`（仅 GT 模式：绿=TP 红=FP 蓝=FN）
```json
{"page_index": 0}
```

### 2.10 `mark_evidence_viewed`（标记已通过 view_image 查看的取证图）
```json
{"evidence_ids": ["ev_001", "ev_002"]}
```

### 2.11 `record_item_verdict`（批量或单条录入视觉判定与 0–5 多维打分）
```json
{
  "verdicts": [
    {
      "item_id": "residual::page_0",
      "scope_level": "page",
      "status": "pass",
      "evidence_ids": ["ev_001"],
      "scores": {"D1_recall_exclusion_purity": 5.0},
      "note": "已查看残余图 ev_001，右侧未覆盖墨迹均为页首语法笔记与相邻页窄条，无漏题。"
    },
    {
      "item_id": "p0_q03",
      "scope_level": "region",
      "status": "major_issue",
      "evidence_ids": ["ev_002", "ev_003"],
      "scores": {"D2_polygon_tightness_conflict": 2.5},
      "defects": [
        {"code": "Q-GEO-01", "severity": "S1", "region_id": "p0_q03", "page_index": 0, "detail": "右缘切到单词末尾字母 d"}
      ],
      "note": "放大图 ev_003 确认右侧切字约 6px。"
    }
  ]
}
```

### 2.12 `record_missed_findings`（登记肉眼发现的漏检 FN）
```json
{
  "findings": [
    {
      "page_index": 0,
      "expected_category": "question",
      "bbox_norm": [60, 720, 480, 860],
      "description": "左下角第 8 题完整题干与选项完全漏框",
      "severity": "S0",
      "defect_code": "Q-REC-01",
      "root_cause": "RC-PERCEPTION",
      "evidence_ids": ["ev_001"]
    }
  ]
}
```

### 2.13 `compute_eval_summary` → `confirm_eval_review` → `finish`
```bash
npm run plugin:eval -- tool ./eval_out/demo --name compute_eval_summary --args '{}'
npm run plugin:eval -- tool ./eval_out/demo --name confirm_eval_review \
  --args '{"eval_revision": 4, "executive_summary": "已逐项检查全部 P0 与重点 P1 项，确认无漏题、无缺页误连，仅局部存在 1 处边缘轻切字，建议定向精修后交付。"}'
npm run plugin:eval -- tool ./eval_out/demo --name finish --args '{}'
```
