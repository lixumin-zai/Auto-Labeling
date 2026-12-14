# API 与实时流式协议参考

本文档说明 Grounding Studio 后端（[backend/main.py](../backend/main.py)）暴露的所有 HTTP 接口、NDJSON 流式事件协议、独立 SAM / SAM 2 适配协议、导出数据格式以及环境变量配置。

后端默认运行于 `http://127.0.0.1:8174`，内置 OpenAPI 文档见 `http://127.0.0.1:8174/docs`。

---

## 1. 接口总览

| 方法 | 路径 | Content-Type | 用途 |
| --- | --- | --- | --- |
| `GET` | `/api/health` | `application/json` | 返回服务状态、`sam_configured`、`segment_image_configured`、`doubao_grounding_configured`、`refdet_configured`、`default_model`、`usd_to_cny_rate` 与当前 `pricing` |
| `GET` | `/api/services/status` | `application/json` | 统一返回 `backend/services/` 下全部外部服务（`segment_image`、`sam`、`doubao_grounding`）的配置状态与脱敏地址 |
| `POST` | `/api/services/segment-image` | `application/json` | 调用外部文本分割服务（`/segment/image`），返回原图像素/归一化坐标轮廓、孔洞与可选叠加预览图 |
| `POST` | `/api/services/sam` | `application/json` | 统一外部 SAM / SAM 2 分割网关（与 `/api/inference/sam` 共享实现） |
| `POST` | `/api/services/doubao-grounding` | `application/json` 或 `text/plain` | **豆包一次性多物体 Grounding 服务**：入参 `prompt` / `queries`，按 `label:caption:[x1,y1,x2,y2]`（找不到返回 `NONE`）输出；默认返回含 `raw_text`/`lines`/`detections`/`elements`/`cost`/`preview_image` 的 JSON，传 `response_format="text"` 直接返回纯文本 |
| `GET` | `/api/models` | `application/json` | 返回可选模型预设列表（`doubao-seed-2-1-pro-260915`、`gemini-4-hydrogen` 等）及按 `USD_TO_CNY_RATE` 折算后的人民币单价 |
| `GET` | `/api/query-schema` | `application/json` | 返回 10 类显式 Query 标注规范（点 / 线 / 文本 / 面级指代 / 拒识，`query_types[]`） |
| `GET` | `/api/projects/{task}` | `application/json` | 读取该任务的当前项目，无记录时返回 `404` |
| `PUT` | `/api/projects/{task}` | `application/json` | 校验任务标识、结构和关联，整份替换该任务的当前项目 |
| `GET` / `PUT` | `/api/project` | `application/json` | 兼容旧版 `current` 记录，独立于两个任务的保存位置 |
| `POST` | `/api/inference/sam` | `application/json` | 转发点/框提示至独立 SAM / SAM 2 服务并返回原图像素多边形 |
| `POST` | `/api/inference/refdet` | `application/json` | 单次多模态 RefDet 预标注推理（返回图元、Query 与成本） |
| `POST` | `/api/harness/auto-label` | `application/json` | 运行闭环 Agent Harness，完成后一次性返回 `HarnessRunResult` |
| `POST` | `/api/harness/auto-label/stream` | `application/x-ndjson` | 运行闭环 Agent Harness 并**逐行实时推送**过程事件与最终结果 |
| `GET` | `/api/question-det/schema` | `application/json` | 返回多页题目框选 v1.0 规范（13 类细粒度区域、8 类关系、7 类残缺与策略默认值） |
| `GET` | `/api/question-det/simulation` | `application/json` | 零费用返回内置 6 页 · 25 类全场景仿真结果、Macro/Fine 双总览图与 Studio `project.json` |
| `POST` | `/api/question-det/validate` | `application/json` | 对 `QuestionDetectionDocument` 执行归一化、确定性规则校验与可选双视图重渲 |
| `POST` | `/api/question-det/auto-label` | `application/json` | 同步运行 5 阶段多页题目框选闭环流程，返回 `QuestionDetRunResult` |
| `POST` | `/api/question-det/auto-label/stream` | `application/x-ndjson` | 运行 5 阶段多页题目框选闭环流程并**逐行实时推送**各阶段/逐页/跨页/费用事件与最终结果 |

---

### 项目读写约定

`task` 可取 `grounding` 或 `question-det`。`PUT` 的 JSON 必须包含匹配路径的 `task`、`version: 1`、项目 `name` 和非空的 `images`。图片通过唯一 `id` 标识，`src` 使用内嵌图像或 `/images/` 示例路径。保存成功返回 `saved`、`updated_at` 和 `images` 数量。未支持的任务、标识不一致、错误引用或文档尺寸不匹配均返回 `422`。

```bash
curl --fail http://127.0.0.1:8174/api/projects/grounding
curl --fail http://127.0.0.1:8174/api/projects/question-det
```

指代项目只保存图元和 Query，不接受题框文档。框题项目的图像保留空的 `elements` 和 `expressions`，未开始标注时可以暂缺 `questionDocument`。新任务接口拒绝 `questionProjection: true` 的兼容投影。旧文件可先在[工作台迁移](projects.md)。保存草稿只检查结构。交付前通过 `/api/question-det/validate` 检查题框语义和跨页关系。

## 2. 自动标注流式接口 (`POST /api/harness/auto-label/stream`)

### 请求体 (`HarnessRequest`)

同时适用于 `/api/harness/auto-label` 与 `/api/harness/auto-label/stream`：

```json
{
  "image": "data:image/jpeg;base64,...",
  "image_width": 1600,
  "image_height": 1067,
  "image_name": "bedroom.jpg",
  "query_types": ["point", "line", "text", "basic_category", "text_ref", "state", "spatial", "ordinal", "part", "no_target"],
  "extra_instruction": "",
  "max_queries": 36,
  "max_turns": 12,
  "max_cost_cny": 1.0,
  "enable_sam2": true,
  "enable_segment_image": true,
  "enable_code_exec": true,
  "enable_vlm_polygon": true,
  "enable_crop_zoom": true,
  "enable_image_tools": true,
  "enable_visual_inspect": true,
  "fallback_to_bbox": true,
  "enable_vlm_verify": true,
  "drop_failed": true,
  "color_offset": 0,
  "base_url": null,
  "api_key": null,
  "model": null,
  "sam2_url": null,
  "segment_image_url": null
}
```

> `base_url` / `api_key` / `model` / `sam2_url` / `segment_image_url` 留空或省略时，自动读取后端 `.env` 中的配置。两个分割工具分别由 `enable_sam2` 和 `enable_segment_image` 控制，默认均启用；只有配置了地址的工具才会向模型暴露。

### NDJSON 响应事件协议

响应头包含 `Content-Type: application/x-ndjson`、`Cache-Control: no-cache`、`X-Accel-Buffering: no`。每行一个 UTF-8 JSON 对象（以 `\n` 分隔），按执行顺序实时推送：

| `type` | 触发时机 | 关键字段 |
| --- | --- | --- |
| `start` | 图像载入完成、启动循环前 | `image` (`id/name/width/height`), `max_turns`, `max_cost_cny`, `pricing`, `model` |
| `turn_start` | 每轮调用 VLM 之前 | `turn`, `max_turns`, `cumulative_cost` |
| `assistant_delta` | 上游模型 SSE 逐字流式输出时 | `turn`, `channel` (`reasoning` / `content` / `tool_args`), `delta`；工具参数流附加 `tool_index`, `tool_name` |
| `assistant_response` | 收到模型本轮完整回复后 | `turn`, `assistant_note`, `tool_count`, `turn_cost`, `cumulative_cost`, `prompt_tokens`, `uncached_input_tokens`, `cached_tokens`, `completion_tokens`, `total_tokens` |
| `tool_start` | 某个工具开始执行时 | `turn`, `call_index`, `call_id`, `name`, `args_summary` |
| `tool_end` | 某个工具执行完成时 | `turn`, `call_index`, `call_id`, `name`, `args_summary`, `ok`, `result_summary`, `duration_ms`, `has_visual_feedback`, `planned_count`, `annotated_count`, `repair_count`；按工具附加：`description_text` + `domain`（`save_description`）、`planned_queries[]`（`plan_queries`）、`query_id` + `is_repair`（`upsert_annotation`）、`visual_preview` Base64 JPEG（`crop_zoom` / `render_and_verify`） |
| `turn_end` | 本轮全部工具执行完毕后 | `turn`, `trace` (`AgentTurnTrace`), `planned_count`, `annotated_count`, `repair_count` |
| `budget_reached` | 累计成本达到 `max_cost_cny` 时 | `turn`, `cumulative_cost`, `max_cost_cny` |
| `result` | 闭环完成并完成最终校验（最后一行） | `result`（完整 `HarnessRunResult`，含 `elements`, `expressions`, `description_text`, `cost`, `verification`, `tool_stats`, `agent_turns`, `stages`, `preview_image`） |
| `error` | 模型超时、上游报错或异常中断 | `message` |

#### 示例流式片段

```json
{"type":"start","image":{"id":"...","name":"bedroom.jpg","width":1600,"height":1067},"max_turns":6,"max_cost_cny":0.5,"model":"doubao-seed-2-1-pro-260915","pricing":{"input_per_m":4.8,"output_per_m":24.0,"cache_hit_per_m":1.2,"currency":"CNY"}}
{"type":"turn_start","turn":1,"max_turns":6,"cumulative_cost":0.0}
{"type":"assistant_response","turn":1,"assistant_note":"","tool_count":2,"turn_cost":0.0296,"cumulative_cost":0.0296,"prompt_tokens":3412,"uncached_input_tokens":1564,"cached_tokens":1848,"completion_tokens":830,"total_tokens":4242}
{"type":"tool_start","turn":1,"call_index":0,"call_id":"call_1","name":"save_description","args_summary":"domain=室内卧室场景"}
{"type":"tool_end","turn":1,"call_index":0,"call_id":"call_1","name":"save_description","ok":true,"result_summary":"已保存描述 [室内卧室场景]","duration_ms":0,"has_visual_feedback":false,"planned_count":0,"annotated_count":0,"repair_count":0,"description_text":"【图像描述】bedroom.jpg（室内卧室场景）\n...","domain":"室内卧室场景"}
{"type":"result","result":{"mode":"agent_loop","stop_reason":"finished","elements":[...],"expressions":[...],"cost":{...}}}
```

> 当客户端主动关闭连接（如前端点击「停止运行」触发 `AbortController.abort()`）时，服务端生成器 `finally` 分支会自动 `task.cancel()` 取消后台 Agent 协程，避免无谓消耗 Token。

---

## 3. 多页题目框选接口（`/api/question-det/*`）

面向多页教辅/试卷的细粒度多边形题目检测、跨页衔接与关系图构建（完整标注标准见 [docs/question-detection.md](question-detection.md)）。

### 3.1 请求体 (`QuestionDetAPIRequest`)

同时适用于 `POST /api/question-det/auto-label` 与 `POST /api/question-det/auto-label/stream`：

```json
{
  "document_name": "七下数学第七章",
  "pages": [
    {
      "id": "page-00",
      "name": "page_0.jpg",
      "image": "data:image/jpeg;base64,...",
      "image_width": 784,
      "image_height": 1280
    }
  ],
  "policy": {
    "split_sub_questions": true,
    "split_handwriting": true,
    "include_examples": true,
    "include_printed_solutions": true,
    "split_shared_materials": true,
    "split_cloze_items": true,
    "enable_cross_page": true,
    "fragment_order_rule": "reference_hybrid",
    "macro_include_handwriting": true
  },
  "extra_instruction": "",
  "max_repair_turns": 1,
  "concurrency": 2,
  "max_cost_cny": 3.0,
  "always_verify_page_boundaries": false,
  "base_url": null,
  "api_key": null,
  "model": null
}
```

### 3.2 流式事件协议 (`POST /api/question-det/auto-label/stream`)

响应为 `application/x-ndjson`，按 5 阶段流水线实时推送：

| `type` | 触发时机 | 关键字段 |
| --- | --- | --- |
| `start` | 任务初始化 | `document_name`, `page_count`, `model`, `max_cost_cny`, `pricing` |
| `stage_start` | 切换阶段时 | `stage` (`ingest` / `detect` / `repair` / `cross_page` / `finalize`), `label` |
| `page_ingested` | 单页摄取与栏线先验完成 | `page_index`, `name`, `width`, `height`, `layout_prior` |
| `page_start` | 单页开始调用 VLM 初检 | `stage`, `page_index`, `name` |
| `page_detected` | 单页初检解析完毕 | `page_index`, `name`, `region_count`, `layout_type`, `printed_page_no`, `cumulative_cost` |
| `page_verified` | 单页完成一轮视觉自检返修 | `page_index`, `turn`, `applied_patches`, `review_note`, `cumulative_cost` |
| `cross_page_checked` | 完成一对相邻页跨页核查 | `prev_page`, `next_page`, `pages_continuous`, `merged_count`, `discontinuity_reason`, `cumulative_cost` |
| `result` | 全部阶段与渲染完成（末行） | `result`（完整 `QuestionDetRunResult`，含 `document`, `validation`, `overview_macro_image`, `overview_fine_image`, `page_macro_images`, `page_fine_images`, `studio_project`, `stages`, `repair_count`, `cross_page_decisions`, `cost`） |
| `error` | 超时或异常中断 | `message` |

### 3.3 校验与重渲 (`POST /api/question-det/validate`)

```json
{
  "document": { "...": "QuestionDetectionDocument" },
  "pages": [{ "name": "page_0.jpg", "image": "data:image/jpeg;base64,..." }],
  "render_previews": true
}
```

返回归一化后的 `document` 和 `validation`（`QuestionDetValidationReport`）。仅校验多边形与关系时可以省略 `pages`。提供原图时，页数、顺序、尺寸和可选 ID 必须匹配文档，接口会额外返回 `studio_project`。`render_previews` 开启时还会重渲 `overview_macro_image` 和 `overview_fine_image`。

框题结果的 `studio_project` 可直接提交给 `PUT /api/projects/question-det`。`questionDocument.pages[].image_id` 必须唯一并对应项目内同尺寸的图片，`page_index` 从 0 连续编号。`pages[].review_status` 记录页面审核状态。重新编辑后应先校验全文，再交付校验接口返回的 `document`。

---

## 4. 独立 SAM / SAM 2 服务接入协议

后端不在本进程加载分割模型。Agent 通过 OpenAI function calling 自主选择以下两个工具，无固定调用顺序；前端交互分割 `/api/inference/sam` 也支持新的 SAM2 bbox 协议。

### SGLang JSON 分割接口

在项目 `.env` 或 `backend/.env` 中配置：

```dotenv
SGLANG_URL=http://10.195.0.3:45678
SGLANG_API_KEY=your-sglang-api-key
SGLANG_TIMEOUT=300
```

自动派生 `POST /segment/image` 与 `POST /segment/sam2`。也可通过 `SEGMENT_IMAGE_URL` / `SAM_SERVICE_URL`，前端「服务设置」，或 API 的 `segment_image_url` / `sam2_url` 分别覆盖完整地址。优先级为请求覆盖 > 对应端点环境变量 > `SGLANG_URL`；只配置其中一个新接口完整地址时，可推导另一接口地址。旧 SAM 地址不用于推导文本接口。

| Agent 工具 | 上游请求 | 用途 |
| --- | --- | --- |
| `run_segment_image` | `{"image_base64":"...","text":"sofa","include_masks":false,"mask_threshold":0.5,"polygon_epsilon":1.0,"max_new_tokens":512}` | 按类别或自然语言寻找并分割所有匹配实例，无需 bbox |
| `run_sam2` | `{"image_base64":"...","bbox":[100,150,400,350]}` | 按已定位框提取 mask；新接口仅支持 bbox，不接受正负点和 text |

- 模型的 bbox 仍使用 0–1000 归一化命名坐标，适配层换算为原图像素 `xyxy`；新 SAM2 提示框必须有序且在范围内，不会裁剪或交换坐标。返回尺寸和坐标协议均校验，保留框外预测轮廓。
- 图片以纯 Base64 转发，支持本地、上传及已由 Harness 下载的图片；超过 20 MiB / 2000 万像素时返回工具错误。Harness 将带 EXIF 旋转的图像统一转正，所有工具看到同一图像与坐标。
- 两个接口均使用 `Authorization: Bearer <SGLANG_API_KEY>`（未设置时兼容 `SAM_API_KEY`），自动附带 `X-Request-Id`。密钥和图片 Base64 不写入工具观察、轨迹或日志。
- 解析 `code/msg/data` 包装。文本分割每个非空实例得到独立 `geometry_ref`（例如 `seg_1`），工具观察仅含标签、归一化 bbox、mask_area 和引用；模型选择一个或多个引用交给 `upsert_annotation`。服务端不提供分类置信度，因此不会生成该分数。
- 所有不连通轮廓与孔洞都保留，孔洞写为 `operation: "subtract"` 图元，叠加预览和导出 mask 也会扣除；SAM2 的 `score` 仅记录 mask 质量。
- `instances=[]` 为正常无匹配目标。`mask_area=0` 为空掩码，不创建几何引用；SAM2 空 mask 返回可修复的工具错误。非零 code、HTTP 错误或格式错误不会被转换成「无目标」。
- 默认超时 300 秒，可通过 `SGLANG_TIMEOUT` 调整。503 带有效的 `Retry-After`（0–30 秒）时最多重试两次，复用请求 ID；其他错误直接回传模型供其修正、重试或更换工具。

### 兼容旧 SAM 服务

`SAM_SERVICE_URL` 指向其他路径（如 `/predict`）时沿用以下协议，使用 `SAM_API_KEY` 鉴权，仍支持正负点。

### 发送给 SAM 服务的请求

```json
{
  "image": "data:image/jpeg;base64,...",
  "image_width": 1600,
  "image_height": 1200,
  "points": [{"x": 1280, "y": 800, "label": 1}],
  "box": [1040, 590, 1599, 1035]
}
```

- 坐标系为**原图像素**，左上角 `(0, 0)`；`points` 中 `label=1` 表示正点、`label=0` 表示负点；`box` 为 `[x1, y1, x2, y2]`。`points` 与 `box` 至少提供一个。
- 若设置了 `SAM_API_KEY`，后端自动附带请求头 `Authorization: Bearer <SAM_API_KEY>`。

### SAM 服务期望响应

```json
{
  "polygons": [
    [[1050, 600], [1599, 650], [1599, 1030], [1120, 950]]
  ],
  "score": 0.98
}
```

- `polygons` 为一个或多个闭合多边形（每个至少 3 个原图像素点 `[x, y]`）；`score` 可选。
- 如现有推理服务返回二值 Mask 或 RLE，只需在独立服务或 [backend/main.py](../backend/main.py) / [backend/harness.py](../backend/harness.py) 的 `Sam2HttpAdapter` 中转为多边形轮廓即可。

---

## 5. 导出数据 Schema

### `annotations.json`（ZIP 数据集内）

```json
{
  "version": 1,
  "coordinate_system": "image_pixels",
  "task": "referring_segmentation",
  "images": [
    {
      "id": "im-1",
      "file_name": "lab.png",
      "width": 1000,
      "height": 800,
      "status": "done",
      "description": "【图像描述】lab.png（物理实验）\n...",
      "cost": {
        "currency": "CNY",
        "total_calls": 4,
        "uncached_input_tokens": 5200,
        "cached_tokens": 9800,
        "completion_tokens": 1800,
        "total_tokens": 16800,
        "total_cost": 0.0800
      },
      "elements": [
        {
          "id": "el-1",
          "name": "酒精灯的灯芯",
          "color": "#0F6E6E",
          "shapes": [
            { "kind": "polygon", "operation": "add", "points": [{"x": 180, "y": 210}, "..."] }
          ],
          "mask": "masks/im-1/el-1.png"
        },
        {
          "id": "el-2",
          "name": "点A",
          "color": "#0ea5e9",
          "shapes": [
            { "kind": "point", "operation": "add", "points": [{"x": 200, "y": 500}] }
          ]
        },
        {
          "id": "el-3",
          "name": "光线传播路径",
          "color": "#6366f1",
          "shapes": [
            { "kind": "line", "operation": "add", "lineKind": "path", "points": [{"x": 100, "y": 100}, {"x": 500, "y": 400}] }
          ]
        }
      ],
      "expressions": [
        { "id": "ex-1", "text": "酒精灯的灯芯", "category": "部件级指代", "elementIds": ["el-1"] },
        { "id": "ex-2", "text": "显微镜", "category": "无目标 / 拒识", "elementIds": [] }
      ]
    }
  ]
}
```

---

## 6. 环境变量完整清单

后端启动时自动加载 `backend/.env` 与项目根目录 `.env`（不覆盖进程已有环境变量）：

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `REFDET_BASE_URL` | 空 | OpenAI 兼容多模态模型网关 Base URL（必填以启用自动标注） |
| `REFDET_API_KEY` | 空 | 模型 API Key（仅后端使用，不暴露给浏览器） |
| `REFDET_MODEL` | `gpt-4o` | 模型名称（如 `doubao-seed-2-1-pro-260915`） |
| `REFDET_REASONING_EFFORT` | Seed 2.x 自动 `minimal` | 思考深度覆盖（`minimal` / `low` / `medium` / `high` / `off`） |
| `REFDET_TIMEOUT` | `180` | 单次模型 HTTP 请求超时时间（秒） |
| `REFDET_PRICE_INPUT_PER_M` | `4.8` | 未命中输入单价（元 / 百万 Token） |
| `REFDET_PRICE_OUTPUT_PER_M` | `24.0` | 输出单价（元 / 百万 Token） |
| `REFDET_PRICE_CACHE_HIT_PER_M` | `1.2` | 缓存命中输入单价（元 / 百万 Token） |
| `REFDET_CURRENCY` | `CNY` | 费用币种标识（前端统一展示人民币 `CNY`） |
| `USD_TO_CNY_RATE` | `6.7` | 美元计费模型（如 `gemini-4-hydrogen`）折算为人民币的汇率 |
| `GEMINI_HYDROGEN_PRICE_INPUT_USD` | `1.05` | `gemini-4-hydrogen` 输入单价（美元 / 百万 Token，可选覆写） |
| `GEMINI_HYDROGEN_PRICE_OUTPUT_USD` | `5.25` | `gemini-4-hydrogen` 输出单价（美元 / 百万 Token，可选覆写） |
| `GEMINI_HYDROGEN_PRICE_CACHE_HIT_USD` | `0.053` | `gemini-4-hydrogen` 缓存命中单价（美元 / 百万 Token，可选覆写） |
| `DOUBAO_GROUNDING_MODEL` | `doubao-seed-2-1-pro-260915` | 豆包一次性 Grounding 服务默认模型 |
| `DOUBAO_BASE_URL` / `DOUBAO_API_KEY` | 回退 `REFDET_*` | 单独覆盖豆包一次性 Grounding 网关与密钥 |
| `GROUNDING_API_URL` | `http://127.0.0.1:8174/api` | Codex Plugin / 外部代理调用主 FastAPI `/api/services/*` 的基地址 |
| `SAM_SERVICE_URL` | 空 | 独立 SAM / SAM 2 推理服务完整 URL |
| `SAM_API_KEY` | 空 | SAM 服务可选 Bearer Token |
| `SGLANG_URL` | 空 | SGLang 基地址，派生 `/segment/image` 与 `/segment/sam2` |
| `SGLANG_API_KEY` | 空 | 两个 JSON 分割接口的 Bearer Token，未设置时兼容 `SAM_API_KEY` |
| `SGLANG_TIMEOUT` | `300` | JSON 分割单次 HTTP 请求超时（秒），适配 SAM2 首次加载 |
| `SEGMENT_IMAGE_URL` | 空 | 覆盖文本分割接口完整 URL |
| `GROUNDING_DATABASE` | `backend/data/grounding.sqlite3` | SQLite 数据库文件路径 |
| `CORS_ORIGINS` | `http://localhost:5174,http://127.0.0.1:5174` | 允许跨域直连的浏览器源列表（逗号分隔） |
| `SERVER_HOST` | `0.0.0.0` | 直接运行 `python backend/main.py` 时的监听地址 |
| `SERVER_PORT` | `8174` | 直接运行 `python backend/main.py` 时的监听端口 |
