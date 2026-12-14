# `$question-det` 规范与命令参数参考

完整标注标准（13 类细粒度类别、8 类关系、7 类残缺状态与 25 类全场景矩阵）请参阅仓库文档 [docs/question-detection.md](../../../../../docs/question-detection.md)。

---

## 1. 枚举速查

- **13 类 `category`**：`question`、`question_stem`、`sub_question`、`continuation`、`options`、`figure`、`table`、`shared_stem`、`shared_figure`、`shared_table`、`handwritten_answer`、`example_question`、`printed_solution`
- **8 类关系 `type`**：`part_of`、`continuation_of`、`sub_question_of`、`uses_shared_stem`、`uses_shared_figure`、`figure_of`、`handwriting_of`、`solution_of`
- **7 类残缺 `completeness`**：`complete`、`incomplete_head`、`incomplete_tail`、`incomplete_cropped`、`incomplete_missing_ref`、`incomplete_orphan_figure`、`incomplete_occluded`
- **6 类版面 `layout_type`**：`single_column`、`double_column`、`triple_column`、`mixed`、`double_spread`、`non_question`

---

## 2. CLI 子命令总览

可通过仓库快捷命令 `npm run plugin:qdet -- <subcommand> ...` 或直接运行 `python3 scripts/run.py <subcommand> ...`（脚本自动切入 `backend/.venv/bin/python`）：

| 子命令 | 用途 | 关键参数 |
| :--- | :--- | :--- |
| `check` | 检查 Python/Pillow/Pydantic 与 `backend/question_det.py` 可用性 | `--project-root <dir>` |
| `init` | 初始化多页持久化会话并计算每页版面分栏先验 | `<dir_or_images...>` `--output-dir <session_dir>` `--document-name <name>` |
| `tool` | 执行单次确定性工具操作并持久化到 `session.json` | `<session_dir>` `--name <tool>` (`--args-file <json>` 或 `--args '<json>'`) |
| `review` | 检查会话完成状态、校验错误与看图确认（未完成退出码 `2`） | `<session_dir>` |
| `export` | 导出 `questions.json`、`project.json`、Macro/Fine 拼图、逐页图与可选裁切 | `<session_dir>` `[--output-dir <dir>]` `[--render-crops]` `[--status annotating\|done]` `[--allow-partial]` |
| `upload` | 推送至 `PUT /api/projects/question-det`。`--merge-remote` 保留其他图片并替换整份题框文档 | `<session_or_export_dir>` `[--api-url http://127.0.0.1:8174/api]` `[--merge-remote]` |

> 参数传递约定：`--args-file` 接收 **JSON 文件路径**（推荐用于较长的多边形列表）；`--args` 接收 **内联 JSON 字符串**（适合简短参数）。

---

## 3. 全部 8 个会话工具参数示例

### 3.1 `set_page_meta`（设置单页版面与印刷页码）

```json
{
  "page_index": 0,
  "printed_page_no": "3",
  "layout_type": "double_column",
  "column_splits_norm": [500],
  "section_titles": ["7.1.2 两条直线垂直", "知识点1 垂直的定义"]
}
```

### 3.2 `upsert_page_regions`（写入或追加单页细粒度多边形）

- `mode`：`"replace"`（默认，整页覆盖）或 `"append"`（按 `region_id` 追加/更新）。
- 每个区域支持 `polygon`（`0..1000` 归一化任意顶点列表）或 `bbox`（`[x1, y1, x2, y2]`）。

```json
{
  "page_index": 0,
  "mode": "replace",
  "regions": [
    {
      "region_id": "p0_r01",
      "q_label": "Q2",
      "bind_id": "bind_p0_q2",
      "category": "question_stem",
      "bbox": [35, 310, 480, 365],
      "printed_no": "2",
      "first_line_snippet": "2. 如图，直线 AB 与 CD 相交于点 O，OM⊥AB。"
    },
    {
      "region_id": "p0_r02",
      "q_label": "Q2(1)",
      "bind_id": "bind_p0_q2_1",
      "parent_bind_id": "bind_p0_q2",
      "category": "sub_question",
      "bbox": [35, 370, 480, 412],
      "printed_no": "1"
    },
    {
      "region_id": "p0_r03",
      "q_label": "H2",
      "bind_id": "bind_p0_hw2",
      "parent_bind_id": "bind_p0_q2",
      "category": "handwritten_answer",
      "polygon": [[42, 470], [305, 470], [305, 610], [460, 610], [460, 668], [42, 668]]
    }
  ]
}
```

### 3.3 `upsert_relations`（写入显式关系边）

- `mode`：`"append"`（默认，自动去重）或 `"replace"`。

```json
{
  "mode": "append",
  "relations": [
    {
      "type": "sub_question_of",
      "source_bind_id": "bind_p0_q2_1",
      "target_bind_id": "bind_p0_q2"
    },
    {
      "type": "handwriting_of",
      "source_bind_id": "bind_p0_hw2",
      "target_bind_id": "bind_p0_q2",
      "note": "绕图 L 形手写证明过程"
    }
  ]
}
```

### 3.4 `render_boundary_strip`（生成相邻页底/顶跨页对照图）

```bash
python3 scripts/run.py tool out/qdet_session \
  --name render_boundary_strip \
  --args '{"prev_page": 0, "next_page": 1}'
```

返回 `visual_path`（`visuals/boundary_p0_p1.jpg`），打开该图对照印刷页码与首尾句判断是否真实跨页。

### 3.5 `link_cross_page`（执行跨页合并、公共材料跨页绑定或残缺定标）

```json
{
  "merge_continuations": [
    {
      "prev_bind_id": "bind_p0_q5",
      "next_bind_id": "bind_p1_q5_cont",
      "relation_type": "continuation_of",
      "reason": "印刷页码 3→4 连续，(1) 续接 (2)"
    }
  ],
  "shared_links": [
    {
      "question_bind_id": "bind_p1_q12",
      "material_bind_id": "bind_p0_m1",
      "relation_type": "uses_shared_stem",
      "reason": "公共阅读材料声明完成 10~13 题"
    }
  ],
  "mark_incomplete": [
    {
      "bind_id": "bind_p3_q14",
      "completeness": "incomplete_tail",
      "reason": "中间缺印刷第 7 页，严禁与第 8 页误连"
    }
  ]
}
```

### 3.6 `render_and_verify`（确定性校验 + 双视图拼图渲染）

```bash
python3 scripts/run.py tool out/qdet_session --name render_and_verify --args '{}'
```

返回 `preview_revision`、`overview_macro_path`（Macro 样例同款图）、`overview_fine_path`（Fine 细粒度图）及 `validation` 诊断列表。**每次修改区域/关系/跨页都会使旧确认失效，必须重新调用并实际看图。**

### 3.7 `confirm_visual_review`（提交看图验收结论）

```bash
python3 scripts/run.py tool out/qdet_session \
  --name confirm_visual_review \
  --args '{"preview_revision": 1, "conclusion": "已查看 Macro 与 Fine 双总览图，确认无重叠、配图归属及跨页衔接准确"}'
```

### 3.8 `finish`、`review`、`export` 与 `upload`

```bash
python3 scripts/run.py tool out/qdet_session --name finish --args '{}'
python3 scripts/run.py review out/qdet_session
python3 scripts/run.py export out/qdet_session --render-crops --status done
# 仅在用户要求推送至后端平台时调用：
python3 scripts/run.py upload out/qdet_session/export --api-url http://127.0.0.1:8174/api --merge-remote
```
