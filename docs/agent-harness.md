# 闭环自动标注 Agent Harness 与本地批量运行指南

[指代标注规范和人工验收](grounding.md) · [项目管理](projects.md) · [API 协议](api-protocol.md)

本文档详细介绍 Grounding Studio 的 **Pi-Style 闭环多轮工具调用 Agent Harness**（[backend/harness.py](../backend/harness.py)）和 **本地高并发批量标注工具**（[backend/batch_label.py](../backend/batch_label.py)）。

---

## 1. 设计理念

相比把所有目标都硬编码交给 SAM 或用固定线性流水线“一锤子买卖”，本 Harness 采用受 `pi-agent-core` 启发的极简闭环设计：

1. **真实多轮工具闭环**：核心就是一个透明可控的 `while turn < max_turns and cost < max_cost_cny:` 循环，每一轮由多模态模型基于当前状态自主决定下一步动作（并行发出一个或多个 OpenAI Function Calling 工具调用）。
2. **模型自主选择分割接口**：按类别/描述寻找目标可用 `run_segment_image`，已有目标框可用 `run_sam2`，两者无固定调用顺序；还可选择 `run_python` 几何代码沙箱、`bbox_direct`、`vlm_polygon`，或先 `crop_zoom` 放大再标。
3. **视觉闭环自检与自修**：模型可以调用 `render_and_verify(visual_inspect=true)` 将所有当前标注叠加画回原图，作为下一轮多模态观察图自行肉眼审图；同时几何沙箱报错或校验错误都会直接以工具结果回传给模型，驱动模型在下一轮自动修正。
4. **成本可见、预算硬止损**：所有调用按「未命中输入 / 前缀缓存命中 / 输出」三档单价精确记账，超过 `max_cost_cny` 或 `max_turns` 自动优雅汇总已有标注。

---

## 2. 闭环工作流

```text
[图像输入 + 10 类 Query 规范 + 工具定义]
                │
                ▼
     ┌─────────────────────┐
     │  Turn N: 调用 VLM   │ ◀────────────────────────────────────┐
     │  (OpenAI tool_calls)│                                      │
     └──────────┬──────────┘                                      │
                │                                                 │
    ┌───────────┴──────────────────────────────────────┐          │
    │ 1) save_description + plan_queries (首轮并行)     │          │
    │ 2) 按需调用 crop_zoom / run_python / 分割工具     │          │
    │ 3) upsert_annotation 写入或覆盖修复单条 Query     │          │
    │ 4) render_and_verify 规则校验 + 叠加回图肉眼核查  │          │
    │ 5) 发现偏框/报错/漏标 ────────────────────────────┼──────────┘
    │ 6) 全部准确 → 调用 finish 结束                    │
    └───────────┬──────────────────────────────────────┘
                ▼
    [最终确定性规则校验 → 输出 Studio 图元 / Query / 描述 / 成本报告]
```

> 所有工具入参均采用 **0–1000 归一化显式命名坐标**（`{"xmin", "ymin", "xmax", "ymax"}` 与 `{"x", "y"}`），Harness 自动换算为原图像素；新的 SAM2 接口会拒绝越界/颠倒框，返回模型修正。

---

## 3. 核心工具说明

| 工具名 | 作用 | 关键入参 | 返回与视觉反馈 |
| --- | --- | --- | --- |
| `save_description` | 保存图像结构化描述文本（第 1 步） | `domain`, `summary`, `key_objects[]`, `text_labels[]`, `spatial_relations[]` | 写入持久化纯文本图述，触发前端实时图述预览 |
| `plan_queries` | 登记本次要标注的 Query 清单 | `queries: [{query_id, query_type, query, hint?}]` | 自动过滤非法或废弃类别（如 `外观属性`、`功能与常识推理`），返回已接受列表 |
| `crop_zoom` | 裁切并放大图像局部细节 | `bbox: {xmin, ymin, xmax, ymax}`, `reason?` | 将放大后的局部 JPEG 作为下一轮多模态观察图回传，并在前端实时展示缩略图 |
| `inspect_region` | 观察原图、拉伸对比度、锐化、边缘或二值图 | `mode` 取 `original/contrast/sharpen/edges/binary`，可选 `bbox`、`grid_step`、`threshold` | 返回原图坐标范围与局部预览，不创建标注 |
| `extract_region` | 提取暗色、亮色或同色连通区域 | `bbox`、`mode` 取 `dark/light/color`，可选 `threshold`、`seed`、`tolerance` | 返回带孔轮廓的 `geometry_ref`、像素包围框、面积、触边提示和青色叠加图 |
| `refine_mask` | 去噪、补缝、内缩或扩张 | `geometry_ref`、`mode` 取 `open/close/erode/dilate`，`radius` 为 1–4 原图像素 | 返回新的候选和叠加图，保留原候选 |
| `run_python` | 在安全 AST 沙箱中执行纯 Python 几何代码 | `code`, `bbox?`（自动转为像素 tuple 注入）, `label?` | 返回 `geometry_ref`（如 `geom_1`）供 `upsert_annotation` 引用；代码报错直接返回错误信息供模型自修 |
| `run_sam2` | 按已定位框调用外部 SAM2 提取 Mask | `bbox`, `label?`（旧服务还支持 `points`） | 配置了 `SGLANG_URL` 或 `SAM_SERVICE_URL` 且启用时暴露；返回 `geometry_ref`（如 `sam_1`）与 mask 质量分数 |
| `run_segment_image` | 按类别/自然语言描述定位并分割所有匹配实例 | `text`, `mask_threshold?`, `polygon_epsilon?`, `max_new_tokens?` | 配置了 `SGLANG_URL` / `SEGMENT_IMAGE_URL` 或新 SAM2 地址且启用时暴露；每个非空实例返回独立 `geometry_ref`，模型自主选择后引用 |
| `upsert_annotation` | 写入或覆盖修复某条 Query 的标注 | `query_id`, `targets: [{label, tool?, geometry_ref?, bbox?, polygon?, point?, points?, line_kind?}]` | 同一 `query_id` 重复写入自动计入 `repair_count`；`no_target` 传 `targets: []` |
| `render_and_verify` | 执行确定性规则校验并渲染叠加自检图 | `visual_inspect?: boolean`（默认 `true`） | 返回所有 error/warning 诊断列表，并将带 `q1/q2/...` 标签的叠加渲染图回传给模型自查 |
| `finish` | 申请结束当前图像标注 | `summary` | 默认需要在收到最新叠加图的下一轮确认。修改描述、规划或标注后需重新渲染 |

前端的「局部增强与像素级分割」对应 API 参数 `enable_image_tools`，默认开启，独立于 `enable_code_exec`。单图和批量 CLI 可用 `--no-image-tools` 关闭。`bbox` 和 `seed` 均使用原图 0–1000 坐标。提取和修整保留原始像素分辨率，处理区域长边上限为 2048 像素，轮廓上限为 100 条。超限时缩小区域、指定种子或改用分割服务。

开启看图复核时请为 `render_and_verify` 后的确认留出至少一轮。`verification.passed` 表示规则校验通过，`verification.vlm_verified` 表示模型收到当前版本的预览后调用了 `finish` 并通过校验。预算或轮次耗尽的结果需要人工复核。

---

## 4. 模型自主分割路由策略

每条目标在写入时会记录最终使用的工具（`executed_tool`），并在前端报告与 `summary.json` 的 `tool_stats` 中统计：

| 工具标识 | 前端显示 | 适用场景 |
| --- | --- | --- |
| `sam2_box` / `sam2_point` | SAM2 框分割 / 点分割 | 复杂不规则自然物体或粘连边缘（配置了 SAM2 服务时按需调用） |
| `segment_image` | 文本分割 | 按类别或描述查找未知位置目标、多个同类实例；保留孔洞和不连通区域 |
| `code_exec` | Python 视觉与几何代码 | 原图像素处理、坐标网格、对比度/阈值掩码 `mask_to_polygons`、圆形/椭圆、弧线、交点与自定义 `show_image()` 回图 |
| `vlm_polygon` | VLM 轮廓描边 | 贴合语义边界的中等多边形轮廓，或精细局部部件（`part`） |
| `bbox_direct` | 紧致 BBox | 显式 `文本"xxx"` 的文字最小包围盒、矩形仪器/看板/书本等轴对齐目标 |
| `vlm_point` | VLM 点定位 | `point` 类 Query（几何顶点、交点、中心点、标注点） |
| `vlm_line` | VLM 线定位 | `line` 类 Query（`segment` 线段 / `line` 直线 / `path` 曲线路径） |
| `none` | 无目标 | `no_target` 拒识样本 |

---

## 5. Python 几何沙箱 (`run_python`)

为保证安全，[backend/harness.py](../backend/harness.py) 在执行 `run_python` 代码前会进行 **AST 白名单静态检查**，严格禁止 `import`、属性双下划线访问（`__class__` 等）、文件/网络/系统调用与危险内建函数，仅暴露以下只读变量与纯几何辅助函数：

### 可用上下文变量
- `width`, `height`：当前原图像素宽高（`int`）
- `bbox`：若调用时传入了 0–1000 归一化 `bbox`，自动转换为原图像素 `(x1, y1, x2, y2)` 元组，否则为 `None`
- `math`：标准数学函数库

### 内置几何函数
- `ellipse_polygon(cx, cy, rx, ry, steps=32, rotation_deg=0.0)` → 椭圆/圆形闭合多边形点列
- `rounded_rect_polygon(x1, y1, x2, y2, radius, steps_per_corner=6)` → 圆角矩形闭合多边形
- `regular_polygon(cx, cy, radius, sides=6, rotation_deg=-90.0)` → 正多边形顶点
- `arc_points(cx, cy, rx, ry, start_deg, end_deg, steps=24)` → 圆弧/椭圆弧有序点列
- `bezier_curve(control_points, steps=24)` → 任意阶贝塞尔曲线采样点列
- `line_intersection(p1, p2, p3, p4)` → 两直线交点 `(x, y)`（平行返回 `None`）
- `bbox_poly(x1, y1, x2, y2)` → 矩形四顶点多边形

### 代码输出约定
模型代码必须将结果赋值给变量 `result`，支持三种格式：
- 区域：`result = {"polygon": [(x1, y1), (x2, y2), ...]}` 或 `{"polygons": [[...], ...]}`
- 线：`result = {"points": [(x1, y1), ...], "line_kind": "path"}`（`segment` / `line` / `path`）
- 点：`result = {"point": (x, y)}`

---

## 6. 豆包计价、前缀缓存与性能调优

### 计价与多模型汇率配置（`.env`）

```dotenv
REFDET_PRICE_INPUT_PER_M=4.8
REFDET_PRICE_OUTPUT_PER_M=24.0
REFDET_PRICE_CACHE_HIT_PER_M=1.2
REFDET_CURRENCY=CNY
# 美元计费模型折算人民币汇率（默认 6.7）
USD_TO_CNY_RATE=6.7
```

- 内置模型与自动人民币换算（统一按 `¥` 记账与展示）：
  - `doubao-seed-2-1-pro-260915`：输入 `¥4.8/M`、缓存命中 `¥1.2/M`、输出 `¥24.0/M`。
  - `gemini-4-hydrogen`（全模态、1M 上下文、64K 输出）：输入 `$1.05/M`、缓存命中 `$0.053/M`、输出 `$5.25/M`，乘以 `USD_TO_CNY_RATE`（默认 `6.7`）折算为 `¥7.035 / ¥0.3551 / ¥35.175 / 百万tok`。
- Harness 会自动解析接口返回的 `usage.prompt_tokens_details.cached_tokens`（兼容 `cached_prompt_tokens` 字段）。
- 在多轮工具循环中，前序系统提示词、图像与历史工具调用作为共享前缀，实测缓存命中率可达 **50%–65%**，大幅降低多轮迭代成本。

### 思考模型延迟调优

- 对豆包 Seed 2.x / `thinking` 系列推理模型，默认思考模式单轮耗时可能超过 60 秒。[backend/refdet.py](../backend/refdet.py) 对匹配 `seed-2` / `seed-1-6` / `thinking` 的模型自动默认传入 `reasoning_effort="minimal"`，使单轮响应降至约 3–17 秒。
- 可在 `.env` 中通过 `REFDET_REASONING_EFFORT` 显式覆写（如 `minimal`、`low`、`medium`、`high` 或 `off` 不传该字段），通过 `REFDET_TIMEOUT` 调整单次请求超时秒数（默认 `180`）。

---

## 7. 单图 CLI 与本地批量自动标注

### 单图 / 目录快速命令行 (`npm run harness`)

```bash
npm run harness -- frontend/public/images/living-room.jpg \
  --output out/project.json \
  --description-out out/living-room.description.txt \
  --trace out/trace.json \
  --preview out/preview.jpg \
  --max-turns 10 \
  --max-cost 0.8
```

### 本地批量自动标注 (`npm run batch-label`)

适合几十到上千张图像的离线生产标注，入口脚本为 [backend/batch_label.py](../backend/batch_label.py)：

```bash
# 示例 1：批量处理整个图片目录（支持递归扫描 jpg/jpeg/png/webp/gif）
npm run batch-label -- /path/to/images \
  --output-dir ./batch_out \
  --project-name "物理实验题库批标" \
  --concurrency 3 \
  --resume \
  --max-queries 10 \
  --max-turns 12 \
  --max-cost-per-image 0.6 \
  --max-total-cost 20.0

# 示例 2：按文件清单（每行一个图片路径，支持 # 注释）批量跑，限定 Query 类型
npm run batch-label -- ./image_list.txt \
  --output-dir ./batch_part_only \
  --query-types point,line,part,text_ref,no_target \
  --instruction "重点标注实验装置部件与字母标号" \
  --resume
```

#### 全部命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `input`（位置参数） | 必填 | 图片目录（递归查找）、单张图片路径或 `.txt` 路径清单 |
| `--output-dir`, `-o` | `batch_output` | 批量输出目录 |
| `--project-name` | `批量自动标注项目` | 写入 `project.json` 的项目名称 |
| `--model` | 读取 `.env` | 指定推理模型 ID（如 `doubao-seed-2-1-pro-260915` 或 `gemini-4-hydrogen`），自动匹配对应人民币单价 |
| `--concurrency`, `-c` | `2` | 并发处理图像数 |
| `--limit` | `0` | 仅处理前 N 张图像（`0` 表示全部，适合先小样本试跑） |
| `--resume` | `false` | 开启断点续跑：跳过 `records/` 中已成功落盘的图像，不重复付费 |
| `--max-queries` | `36` | 单图最大规划 Query 数（范围 `1..80`，兼顾宏观主体与物体内部细粒度子件） |
| `--max-turns` | `12` | 单图最大 Agent 迭代轮数 |
| `--max-cost-per-image` | `1.0` | 单图人民币预算上限（¥） |
| `--max-total-cost` | `20.0` | 整批人民币总预算上限（¥），触顶后自动停止调度新图像 |
| `--query-types` | 全部 10 类 | 逗号分隔的启用品类 key，如 `point,line,text,part,no_target` |
| `--sam2-url` | 读取 `.env` | 覆盖 `SAM_SERVICE_URL` |
| `--segment-image-url` | 读取 `.env` | 覆盖 `SEGMENT_IMAGE_URL` |
| `--no-segment-image` | 默认启用 | 禁用模型调用文本分割工具 |
| `--no-sam2` / `--no-code-exec` / `--no-vlm-polygon` / `--no-crop-zoom` / `--no-visual-inspect` | 均启用 | 按需关闭对应 Agent 工具 |
| `--instruction` | `""` | 追加给每张图像的额外领域指令 |

#### 输出目录结构

```text
batch_out/
├── project.json                  # 可直接导入 Grounding Studio 前端复核的完整项目
├── descriptions.txt              # 全部图像的汇总纯文本描述
├── summary.json                  # 整批统计：成功/续跑/失败数、总成本、Token/缓存命中、工具分布
├── descriptions/
│   └── 0001_bedroom.txt          # 单图纯文本描述
├── previews/
│   └── 0001_bedroom.overlay.jpg  # 单图叠加自检渲染预览图（方便快速抽检质量）
├── traces/
│   └── 0001_bedroom.trace.json   # 单图完整多轮工具调用轨迹与每轮耗时/成本
└── records/
    └── 0001_bedroom.record.json  # 单图断点记录（供 --resume 跳过已完成任务）
```

> 批量完成后，直接打开 Grounding Studio 前端，点击右上角 **「导入」** 选择 `batch_out/project.json`，即可在画布上逐张抽检、人工微调轮廓或增删 Query，再导出最终 RefSeg/RefDet ZIP 数据集。
