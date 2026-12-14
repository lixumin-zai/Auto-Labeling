# 当前 Agent 调用本地工具

以下示例在 Grounding Studio 仓库根目录运行。安装到 Codex 缓存后，使用所加载技能的 `scripts/run.py` 绝对路径，并传 `--project-root /path/to/mask-labeling`。`npm run plugin --` 只是仓库内的脚本快捷入口。

## 环境与初始化

```bash
npm run plugin -- check --project-root .

npm run plugin -- init frontend/public/images/bedroom.jpg \
  --output-dir out/bedroom --query-types basic_category,part,no_target
```

`check` 检查本地依赖和后端兼容性，并**自动读取项目根目录及 `backend/` 下的本地 `.env`** 解析文本分割服务参数（`SEGMENT_IMAGE_URL` / `SGLANG_URL` / `SGLANG_TIMEOUT`，仅报告是否已配置与脱敏地址，绝不泄露密钥、不发网络请求、不读取 `REFDET_*` 或 SAM 配置）。默认使用 `backend/.venv/bin/python`（Windows 为 `backend/.venv/Scripts/python.exe`），不存在时使用启动脚本的 Python；可用 `--python` 指定解释器。`--project-root` 或 `GROUNDING_STUDIO_ROOT` 指定项目，源码工作区可自动发现。依赖安装见项目 README。

`init` 只载入一张图片，保存 `session.json` 并返回图片路径，不产生任何语义标注。当前 Agent 应先用 `view_image` 或可用的视觉工具打开原图。默认 `max_queries=36`，允许 `1..80`，默认启用全部 **10 类**（点 / 线 / 文本 / 面级指代 / 拒识）；可用 `--project-name` 命名。已有会话不会被覆盖。

`check` 还会核对视觉执行、数据集导出、`upsert_annotation.also_query_ids` 与 `text` 类别能力。旧会话保留其已保存的 Query 上限，不会因升级自动改动。

## 参数文件

每次 `tool` 从 JSON 文件读取当前 Agent 写好的参数，也支持 `--args '<JSON>'`。复杂对象、几何代码和多行说明优先用文件，避免 shell 转义问题。以下 `description.json`、`queries.json` 等由当前 Agent 根据看图结果生成，不能未经检查套用示例内容。

规划采用**双层多粒度（宏观核心主体 + 物体内部细粒度关键子件）× 一物多表**：先盘点 3–6 个核心主体，再主动往物体内部钻取关键细粒度部件（如接线柱、正负极、表盘、指针、刀片、玻璃泡、按钮/拉手等），兼顾细粒度同类集合召回与重点单件的多维表达；小图、限制类别或用户指定数量时按实际范围缩减。

```bash
npm run plugin -- tool out/circuit --name save_description --args-file description.json
npm run plugin -- tool out/circuit --name plan_queries --args-file queries.json
```

`description.json` 示例：

```json
{
  "domain": "初中物理电路器材示意图",
  "summary": "根据实际所见填写画面摘要",
  "key_objects": ["电流表", "灯泡L₂", "灯泡L₁", "开关S₁", "开关S₂", "电池组"],
  "fine_grained_parts": ["电流表-、0.6、3接线柱", "电流表表盘与红色指针", "灯泡L₁/L₂左右接线柱与玻璃泡", "开关S₁/S₂刀片与左右接线柱", "电池组正负极接线柱"],
  "text_labels": ["L₂", "L₁", "S₁", "S₂", "A", "-", "0.6", "3", "+", "-"],
  "spatial_relations": ["电流表位于左下，开关S₁位于电流表与电池组之间"]
}
```

`queries.json` 示例：

```json
{
  "queries": [
    {"query_id": "q1", "query_type": "basic_category", "query": "电流表"},
    {"query_id": "q2", "query_type": "basic_category", "query": "图中的所有接线柱"},
    {"query_id": "q3", "query_type": "part", "query": "电流表的中间接线柱"},
    {"query_id": "q4", "query_type": "text_ref", "query": "电流表的0.6接线柱"},
    {"query_id": "q5", "query_type": "ordinal", "query": "电流表从左数第二个接线柱"},
    {"query_id": "q6", "query_type": "text", "query": "电流表的文本\"0.6\""},
    {"query_id": "q7", "query_type": "no_target", "query": "图中不存在的目标，按原图构造"}
  ]
}
```

## 写入和修正标注

```bash
npm run plugin -- tool out/bedroom --name upsert_annotation --args-file annotation.json
```

下列目标格式可分别放入 `targets` 中。坐标均为原图 0–1000 归一化，当前 Agent 根据原图定位：

```json
{"query_id":"q1","targets":[{"label":"床","tool":"bbox_direct","bbox":{"xmin":120,"ymin":250,"xmax":850,"ymax":900}}]}
```

```json
{"query_id":"q2","targets":[{"label":"靠背","tool":"vlm_polygon","polygon":[{"x":120,"y":250},{"x":700,"y":250},{"x":700,"y":410},{"x":120,"y":410}]}]}
```

```json
{"query_id":"q_point","targets":[{"point":{"x":500,"y":400}}]}
```

```json
{"query_id":"q_line","targets":[{"points":[{"x":100,"y":100},{"x":800,"y":100}],"line_kind":"segment"}]}
```

```json
{"query_id":"q3","targets":[]}
```

**一物多表绑定同一图元**（围绕单个核心元素一次绑定空间、序数、状态、文本指代等多种表述，无需重复分割）：

```json
{"query_id":"q_car_ref","also_query_ids":["q_car_spatial_1","q_car_ordinal","q_car_state"],"targets":[{"label":"小车A","geometry_ref":"sam_1"}]}
```

或复用已有 Query 的指定实例（如从包含多辆小车的 `q_cars` 中复用第 0 辆）：

```json
{"query_id":"q_spatial","reuse_query_id":"q_cars","target_index":0}
```

这些 Query 必须先规划并符合各自语义。`reuse_query_id` 复制提交时的几何快照；来源修正后，重新提交受影响的复用 Query，再渲染和确认。省略 `target_index` 复用所有兼容目标，索引从 0 开始。

`also_query_ids` 的每个 ID 必须是已规划、无首尾空白的字符串，且与主 Query 的几何类型一致。自引用会被跳过、重复项按首次出现去重，返回 `result.bound_query_ids` 以主 ID 开头。一次操作将**完整目标集合**写到全部 ID，已有目标会整体覆盖；其中任意目标报错，全部绑定回滚。成功后内容版本只增加一次，旧预览确认失效。

例如基础类别“小车”若覆盖两辆小车，不能把这两个目标一起绑定给只指小车 A 的 `text_ref`。应先标全部实例，再用 `reuse_query_id` + `target_index` 选中 A，必要时同时用 `also_query_ids` 给 A 的其他表述绑定同一个实例。后续修正也要带上全部相关 ID，别名不会自动跟随来源变化。

**实体与文字是不同类别与目标**：`text_ref` 的“小车A”“电流表的0.6接线柱”标实体/子件本体；召回文字区域本身必须使用独立的 `text`（文本）类别（如 `文本"A"`、`电流表的文本"0.6"`）。二者不能因为标号相同就绑定同一几何。

点、线必须先在规划中登记相应类型。`vlm_polygon/point/line` 是兼容后端的几何来源标签，这里的坐标由**当前 Agent**提供，不会因此调用另一个 VLM。修正时对同一 Query 再次提交 `upsert_annotation`；任何已有预览确认都会失效。

## 局部增强、轮廓提取和掩码修整

`bbox` 和 `seed` 使用原图 0–1000 坐标。选框略留边，种子点放在目标内部。用实际返回的 `geometry_ref` 替换示例中的 `mask_1`。

```bash
npm run plugin -- tool out/bedroom --name inspect_region --args '{"bbox":{"xmin":200,"ymin":150,"xmax":500,"ymax":400},"mode":"contrast","grid_step":50}'
npm run plugin -- tool out/bedroom --name extract_region --args '{"bbox":{"xmin":200,"ymin":150,"xmax":500,"ymax":400},"mode":"color","seed":{"x":350,"y":240},"tolerance":20}'
npm run plugin -- tool out/bedroom --name refine_mask --args '{"geometry_ref":"mask_1","mode":"close","radius":1}'
```

`inspect_region` 还支持 `original`、`sharpen`、`edges` 和 `binary`。`extract_region` 的 `dark` / `light` 默认使用自动灰度阈值，也可以指定 `threshold`（0–255）。`color` 需要 `seed`，其他模式给出 `seed` 时只保留该点所在连通块。`refine_mask` 用 `open` 去噪、`close` 补缝、`erode` 内缩、`dilate` 扩张。半径范围为 1–4 像素。比对 `visual_path` 的青色区域和原图，触边时检查目标是否截断。候选需用 `upsert_annotation` 显式写入。

## 自主 Python 视觉代码工作台（`run_python`）与快捷裁剪

当前 Agent 可以自由编写 Python 代码直接操作原图像素 `image`（不必受限于固定的 `crop_zoom`）：支持自定义裁图并叠加 `0–1000` 坐标网格、对比度/边缘增强、颜色/亮度阈值分割并提取多边形轮廓、像素测量、批量生成多个 `geometries`，并通过 `show_image(img, caption)` 保存任意可视化图像到 `visual_paths` 供 `view_image` 查看：

```bash
npm run plugin -- tool out/bedroom --name run_python --args-file inspect_or_segment.json
```

示例 1 — 自己写代码放大局部并叠加坐标尺后回传查看（无需给 `result`）：

```json
{
  "code": "crop = crop_norm(120, 200, 480, 620, scale=2.0, grid=True)\nshow_image(crop, '带 0-1000 坐标尺的床头柜区域')\nprint('crop size:', crop.size)"
}
```

示例 2 — 基于像素颜色/亮度阈值提取轮廓并批量输出多个几何：

```json
{
  "code": "gray = image.convert('L')\nmask = gray.point(lambda p: 255 if p < 80 else 0)\npolys = mask_to_polygons(mask, min_area=120, simplify_eps=2.5)\nshow_image(mask, '阈值掩码预览')\nresult = {'geometries': {'center': {'point': to_px(500, 500)}}}\nif polys:\n    result['geometries']['dark_obj'] = {'polygons': polys}"
}
```

返回 `geometry_ref`（单个）或 `geometry_refs`（批量）后即可在 `upsert_annotation` 中引用：

```json
{"query_id":"q1","targets":[{"label":"目标","geometry_ref":"geom_1"}]}
```

可用变量包括原图 `image`、像素宽高、像素 `bbox`、`annotations/geometries` 快照；可用 PIL 图像处理、坐标转换和几何函数。探索时无需 `result`；命名几何从 `result.geometry_refs` 读取实际引用，多张输出从 `visual_paths[{caption,path}]` 逐张查看，`visual_path` 只指向最后一张。单次最多 6 张预览。

编写图像代码前阅读 [vision-python.md](vision-python.md)：`mask_to_polygons` 最多返回 12 个外轮廓，不返回孔洞，也不携带裁剪原点。带孔区域使用显式 `holes` 或保留孔洞的分割结果；裁剪 mask 先还原到原图大小。代码使用内存图像，文件读写交给宿主工具；现有 AST 过滤并非进程隔离。

如需简单快捷裁切，仍可使用 `crop_zoom`：

```bash
npm run plugin -- tool out/bedroom --name crop_zoom \
  --args '{"bbox":{"xmin":100,"ymin":200,"xmax":500,"ymax":600},"reason":"查看局部边界"}'
```

## 封装的文本分割服务（读取本地 `.env`，不含 SAM）

本插件仅封装**文本分割服务（`run_segment_image` → `/segment/image`），不提供 SAM (`run_sam2`)**。调用时会自动读取项目本地 `.env`（或 `backend/.env`）中的 `SEGMENT_IMAGE_URL`、`SGLANG_URL`、`SGLANG_API_KEY` 与 `SGLANG_TIMEOUT`（也支持用 `--segment-image-url` 临时覆盖；密钥不写入命令日志或会话文件）：

```bash
npm run plugin -- tool out/circuit --name run_segment_image \
  --args '{"text":"电流表","mask_threshold":0.5,"polygon_epsilon":1.0}'
```

**调用后「先看图验收 → 好则保留、不好再修改」工作流**：

1. 工具返回每个实例的 `instance_index`、`geometry_ref`、`bbox`、`mask_area`、`polygon_count`、`hole_count`，并**自动把所有候选轮廓与孔洞渲染叠加到原图，返回本地 `visual_path`**（保存在 `visuals/seg-*.jpg`）。
2. 当前 Agent **先用 `view_image` 打开 `visual_path` 肉眼判断分割质量**：
   - **效果好**（轮廓贴合准确、无多切/漏切/粘连、未包含周围文字标号）→ **直接保留**，将对应 `geometry_ref` 写入 `upsert_annotation`（并可用 `also_query_ids` 一次性绑定该元素的多维表达）；
   - **效果不好**（偏位、粘连、切错、漏掉细小内部部件如接线柱）→ **不要直接采用**，可调整 `text` / `mask_threshold` / `polygon_epsilon` 重新调用 `run_segment_image`，或改用 `run_python`（可从 `geometries[ref]` 读取初版轮廓进行裁切修补，或自写像素/多边形代码）或手动 `vlm_polygon` / `bbox_direct` 精确修正！
3. `instances=[]` 表示服务成功但无匹配目标；配置缺失或 HTTP/服务报错会保留错误，不能替换成 `no_target`。如需通过主 FastAPI 网关（`POST /api/services/segment-image`）转发，可加 `--via-api --api-url http://127.0.0.1:8174/api`。

## 豆包一次性 Grounding 服务（通过主 FastAPI `/api/services/doubao-grounding`）

主 FastAPI（默认 `http://127.0.0.1:8174/api`，可在本地 `.env` 配置 `GROUNDING_API_URL` 或通过 `--api-url` 覆盖）统一提供 `POST /api/services/doubao-grounding`，采用简洁的**多物体行式协议**（`label:caption:[x1,y1,x2,y2]`，找不到目标返回 `NONE`，1000×1000 归一化整数坐标）：

```bash
# 单句多目标（如“电流表的所有接线柱”）或一次传入多个物体描述
npm run plugin -- tool out/circuit --name run_doubao_grounding \
  --args '{"queries":["电流表","电流表的所有接线柱","两个灯泡","开关S₁的刀片"]}'

# 也可直接传 prompt 字符串
npm run plugin -- tool out/circuit --name run_doubao_grounding \
  --args '{"prompt":"所有的接线柱"}'
```

调用后，插件返回原始 `raw_text`（逐行 `label:caption:[x1,y1,x2,y2]` 或 `NONE`）、带 `geometry_ref`（`doubao_1`、`doubao_2`...）的 `detections[]`，并把叠加预览图保存到 `visuals/doubao-*.jpg`（返回 `visual_path`）供当前 Agent 肉眼验收：**定位准确可直接保留对应 `geometry_ref` 写入 `upsert_annotation`；偏位或不够精细时，改用 `run_segment_image`、`run_python` 或手动几何修正**。

## 看图、自检与完成

```bash
npm run plugin -- tool out/bedroom --name render_and_verify --args '{}'
```

当前 Agent 阅读诊断，用看图工具打开返回的 `visual_path`，检查 Query 与几何。若需修正，回到 `upsert_annotation`，再渲染并查看。没有问题后才确认，使用**此次渲染实际返回**的 revision，不要照抄示例数字：

`review` 的 `richness` 提供 `element_count`、`positive_expression_count`、`shared_element_count`、`expressions_per_element` 和降序 `expression_counts`。最后两个值统计每个图元收到的表达关联，跨多个目标的 Query 会对各目标分别计数；拒识不计入正向表达。诊断中的表达/图元比使用正向 Query 数除以去重图元数，与关联均值口径不同。

当前叠加图按 Query 逐条绘制，共享几何可能重叠、标签可能相互遮挡。结合规划文本、`bound_query_ids`、会话中各 Query 的目标和导出关联逐条核对；需要细查时用 Python 显示局部或在 Studio 检查，不把最后一个可见标签当成全部绑定的证明。

```bash
npm run plugin -- tool out/bedroom --name confirm_visual_review \
  --args '{"preview_revision":5,"summary":"已逐条检查当前叠加图：目标范围与部件正确，拒识确实不存在，无待修项。"}'

npm run plugin -- tool out/bedroom --name finish --args '{"summary":"已完成标注与当前版本看图自检"}'
npm run plugin -- review out/bedroom
# 导出完整数据集（平台导入 project.json，ZIP 用于数据集交付）
npm run plugin -- export out/bedroom --status done

# 仅在用户要求上传时，推送至其指定后端
npm run plugin -- upload out/bedroom --api-url http://127.0.0.1:8174/api --merge-remote --status done
```

`confirm_visual_review` 不看图，只记录当前 Agent 的确认。`finish` 在描述、Query 覆盖、规则校验或最新预览确认缺失时拒绝结束。导出默认生成项目、标注、原分辨率二值 PNG masks、描述、数据集 ZIP，以及单图的轨迹/预览。`--no-masks` 或 `--no-zip` 可跳过本次对应生成；ZIP 中仅包含当前标注引用的数据集文件，不含轨迹和预览。

`review` 返回 JSON 中的缺失项和诊断。`0` 表示当前会话满足完成条件；`2` 表示未完成、参数/文件错误或仍需复核。已生成文件不等于完成。未完成时只有显式 `export --allow-partial` 才导出部分结果，交付时需说明限制。

`export/merge` 默认 `annotating`；只有完整会话才能用 `--status done`。`--allow-partial` 不会放宽完成状态要求，部分结果应保持 `annotating`。

## 多图和恢复

由当前 Agent 对用户指定的每张图分别执行 `init → 看图 → 各工具 → 自检确认 → finish`；用不同输出目录保存会话，再合并：

```bash
npm run plugin -- merge out/image-1 out/image-2 \
  --output-dir out/combined --project-name "标注项目"
```

合并输入应覆盖全部预期图片；未完成会话默认拒绝合并，接受部分结果时显式传 `--allow-partial`。继续已有会话时 `review` 后执行剩余工具，不重新调用 `init`。此入口不会启动额外的推理模型或后台代理循环。

合并目录包含数据集及 `review.json`；逐图 `trace.json` 和叠加图留在原会话目录，合并不会复制这些文件。

## 上传项目

`upload` 接受会话目录、`session.json`、导出的 `project.json` 或包含该文件的目录。若目录同时有会话和项目，优先检查会话当前版本。`--api-url` 可为服务器根地址、`/api` 或 `/api/projects/grounding`。旧参数 `/api/project` 也会解析到指代项目接口。

```bash
npm run plugin -- upload out/combined \
  --api-url http://127.0.0.1:8174/api --merge-remote
```

上传会话默认 `annotating`，项目文件默认保留文件中各图像的状态；显式 `--status` 覆盖传入图像。未完成会话需要 `--allow-partial`，且只能上传为 `annotating`。项目 JSON 只做数据结构校验，不替代原会话的看图确认。

`--merge-remote` 先 GET 当前项目，保留未提及的图像，替换同 ID 图像并追加新图；GET 报错时停止。省略此选项则 PUT 替换整个远端项目。仅在用户要求推送时执行，先核对其指定的目标地址与上传范围；更新插件和本地导出本身不触发上传。
