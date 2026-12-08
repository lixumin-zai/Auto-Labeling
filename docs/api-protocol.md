# API 与实时流式协议参考

本文档说明 Grounding Studio 后端（[backend/main.py](../backend/main.py)）暴露的所有 HTTP 接口、NDJSON 流式事件协议、独立 SAM / SAM 2 适配协议、导出数据格式以及环境变量配置。

后端默认运行于 `http://127.0.0.1:8174`，内置 OpenAPI 文档见 `http://127.0.0.1:8174/docs`。

---

## 1. 接口总览

| 方法 | 路径 | Content-Type | 用途 |
| --- | --- | --- | --- |
| `GET` | `/api/health` | `application/json` | 返回服务状态、`sam_configured`、`refdet_configured` 与当前 `pricing` |
| `GET` | `/api/query-schema` | `application/json` | 返回 9 类显式 Query 标注规范（`query_types[]`） |
| `GET` | `/api/project` | `application/json` | 读取 SQLite 持久化项目（尚无项目时返回 `404`） |
| `PUT` | `/api/project` | `application/json` | 校验多对多引用完整性并保存完整项目 |
| `POST` | `/api/inference/sam` | `application/json` | 转发点/框提示至独立 SAM / SAM 2 服务并返回原图像素多边形 |
| `POST` | `/api/inference/refdet` | `application/json` | 单次多模态 RefDet 预标注推理（返回图元、Query 与成本） |
| `POST` | `/api/harness/auto-label` | `application/json` | 运行闭环 Agent Harness，完成后一次性返回 `HarnessRunResult` |
| `POST` | `/api/harness/auto-label/stream` | `application/x-ndjson` | 运行闭环 Agent Harness 并**逐行实时推送**过程事件与最终结果 |

---

## 2. 自动标注流式接口 (`POST /api/harness/auto-label/stream`)

### 请求体 (`HarnessRequest`)

同时适用于 `/api/harness/auto-label` 与 `/api/harness/auto-label/stream`：

```json
{
  "image": "data:image/jpeg;base64,...",
  "image_width": 1600,
  "image_height": 1067,
  "image_name": "bedroom.jpg",
  "query_types": ["point", "line", "basic_category", "text_ref", "state", "spatial", "ordinal", "part", "no_target"],
  "extra_instruction": "",
  "max_queries": 10,
  "max_turns": 12,
  "max_cost_cny": 1.0,
  "enable_sam2": true,
  "enable_code_exec": true,
  "enable_vlm_polygon": true,
  "enable_crop_zoom": true,
  "enable_visual_inspect": true,
  "fallback_to_bbox": true,
  "enable_vlm_verify": true,
  "drop_failed": true,
  "color_offset": 0,
  "base_url": null,
  "api_key": null,
  "model": null,
  "sam2_url": null
}
```

> `base_url` / `api_key` / `model` / `sam2_url` 留空或省略时，自动读取后端 `.env` 中的配置。

### NDJSON 响应事件协议

响应头包含 `Content-Type: application/x-ndjson`、`Cache-Control: no-cache`、`X-Accel-Buffering: no`。每行一个 UTF-8 JSON 对象（以 `\n` 分隔），按执行顺序实时推送：

| `type` | 触发时机 | 关键字段 |
| --- | --- | --- |
| `start` | 图像载入完成、启动循环前 | `image` (`id/name/width/height`), `max_turns`, `max_cost_cny`, `pricing`, `model` |
| `turn_start` | 每轮调用 VLM 之前 | `turn`, `max_turns`, `cumulative_cost` |
| `assistant_response` | 收到模型本轮回复后 | `turn`, `assistant_note`, `tool_count`, `turn_cost`, `cumulative_cost`, `prompt_tokens`, `uncached_input_tokens`, `cached_tokens`, `completion_tokens`, `total_tokens` |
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

## 3. 独立 SAM / SAM 2 服务接入协议

后端不在本进程加载分割模型，而是通过 HTTP 适配层转发给独立部署的 SAM / SAM 2 服务（前端交互分割 `/api/inference/sam` 与 Agent 的 `run_sam2` 工具复用同一协议）。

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

## 4. 导出数据 Schema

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

## 5. 环境变量完整清单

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
| `REFDET_CURRENCY` | `CNY` | 费用币种标识（`CNY` / `USD`） |
| `SAM_SERVICE_URL` | 空 | 独立 SAM / SAM 2 推理服务完整 URL |
| `SAM_API_KEY` | 空 | SAM 服务可选 Bearer Token |
| `GROUNDING_DATABASE` | `backend/data/grounding.sqlite3` | SQLite 数据库文件路径 |
| `CORS_ORIGINS` | `http://localhost:5174,http://127.0.0.1:5174` | 允许跨域直连的浏览器源列表（逗号分隔） |
| `SERVER_HOST` | `0.0.0.0` | 直接运行 `python backend/main.py` 时的监听地址 |
| `SERVER_PORT` | `8174` | 直接运行 `python backend/main.py` 时的监听端口 |
