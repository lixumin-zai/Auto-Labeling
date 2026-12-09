# 当前 Agent 调用本地工具

以下示例在 Grounding Studio 仓库根目录运行。安装到 Codex 缓存后，使用所加载技能的 `scripts/run.py` 绝对路径，并传 `--project-root /path/to/mask-labeling`。`npm run plugin --` 只是仓库内的脚本快捷入口。

## 环境与初始化

```bash
npm run plugin -- check --project-root .

npm run plugin -- init frontend/public/images/bedroom.jpg \
  --output-dir out/bedroom --query-types basic_category,part,no_target
```

`check` 只检查本地依赖和工具项目，不请求模型，不要求 `REFDET_*`。可选分割配置仅报告当前进程环境的存在性，不检查 `.env`；选择分割工具时才加载文件配置。需要项目 Python 依赖，默认使用 `backend/.venv/bin/python`（Windows 为 `backend/.venv/Scripts/python.exe`），不存在时使用启动脚本的 Python；可用 `--python` 指定解释器。`--project-root` 或 `GROUNDING_STUDIO_ROOT` 指定项目，源码工作区可自动发现。依赖安装见项目 README。

`init` 只载入一张图片，保存 `session.json` 并返回图片路径，不产生任何语义标注。当前 Agent 应先用 `view_image` 或可用的视觉工具打开原图。默认 `max_queries=10`，允许 `1..60`，默认启用全部 9 类；可用 `--project-name` 命名。已有会话不会被覆盖。

## 参数文件

每次 `tool` 从 JSON 文件读取当前 Agent 写好的参数，也支持 `--args '<JSON>'`。复杂对象、几何代码和多行说明优先用文件，避免 shell 转义问题。以下 `description.json`、`queries.json` 等由当前 Agent 根据看图结果生成，不能未经检查套用示例内容。

```bash
npm run plugin -- tool out/bedroom --name save_description --args-file description.json
npm run plugin -- tool out/bedroom --name plan_queries --args-file queries.json
```

`description.json` 示例：

```json
{
  "domain": "室内场景",
  "summary": "根据实际所见填写画面摘要",
  "key_objects": ["床", "床头柜"],
  "text_labels": [],
  "spatial_relations": ["床头柜位于床的一侧"]
}
```

`queries.json` 示例：

```json
{
  "queries": [
    {"query_id": "q1", "query_type": "basic_category", "query": "床"},
    {"query_id": "q2", "query_type": "part", "query": "床的靠背"},
    {"query_id": "q3", "query_type": "no_target", "query": "图中不存在的目标，按原图构造"}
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

点、线必须先在规划中登记相应类型。`vlm_polygon/point/line` 是兼容后端的几何来源标签，这里的坐标由**当前 Agent**提供，不会因此调用另一个 VLM。修正时对同一 Query 再次提交 `upsert_annotation`；任何已有预览确认都会失效。

## 裁剪与几何辅助

```bash
npm run plugin -- tool out/bedroom --name crop_zoom \
  --args '{"bbox":{"xmin":100,"ymin":200,"xmax":500,"ymax":600},"reason":"查看局部边界"}'
```

打开返回的 `visual_path`；局部图仅用于观察，后续标注仍为原图坐标。

```bash
npm run plugin -- tool out/bedroom --name run_python --args-file geometry.json
```

`geometry.json` 的代码由当前 Agent 编写，内部使用原图像素：

```json
{"code":"result = {\"polygon\": ellipse_polygon(width/2, height/2, width/5, height/6)}","label":"规则椭圆"}
```

返回 `geometry_ref` 后引用：

```json
{"query_id":"q1","targets":[{"label":"目标","geometry_ref":"geom_1"}]}
```

可用几何函数见项目 Harness：`ellipse_polygon`、`rounded_rect_polygon`、`regular_polygon`、`arc_points`、`bezier_curve`、`line_intersection`、`bbox_poly`。`result` 支持 `polygon/polygons`、`point` 或 `points + line_kind`；代码沙箱不支持 import、文件、网络和系统调用。

## 可选辅助分割

只有当前 Agent 选用以下工具时才读取分割服务配置并发出对应请求，不加载或调用主语言模型：

```bash
npm run plugin -- tool out/bedroom --name run_sam2 \
  --args '{"bbox":{"xmin":120,"ymin":250,"xmax":850,"ymax":900},"label":"床"}'

npm run plugin -- tool out/bedroom --name run_segment_image --args '{"text":"bed"}'
```

使用项目已有 `SGLANG_URL`、`SAM_SERVICE_URL`、`SEGMENT_IMAGE_URL` 及分割密钥配置；也可为此工具传 `--sam2-url` / `--segment-image-url`。密钥不放入命令或会话文件。SAM2 新接口只支持 bbox，旧服务可支持正负点；文本分割返回多个实例时，由当前 Agent 选符合 Query 的 `geometry_ref`。配置缺失或服务失败时保留错误，不能替换为拒识。

## 看图、自检与完成

```bash
npm run plugin -- tool out/bedroom --name render_and_verify --args '{}'
```

当前 Agent 阅读诊断，用看图工具打开返回的 `visual_path`，检查 Query 与几何。若需修正，回到 `upsert_annotation`，再渲染并查看。没有问题后才确认，使用**此次渲染实际返回**的 revision，不要照抄示例数字：

```bash
npm run plugin -- tool out/bedroom --name confirm_visual_review \
  --args '{"preview_revision":5,"summary":"已逐条检查当前叠加图：目标范围与部件正确，拒识确实不存在，无待修项。"}'

npm run plugin -- tool out/bedroom --name finish --args '{"summary":"已完成标注与当前版本看图自检"}'
npm run plugin -- review out/bedroom
npm run plugin -- export out/bedroom
```

`confirm_visual_review` 不看图，只记录当前 Agent 的确认。`finish` 在描述、Query 覆盖、规则校验或最新预览确认缺失时拒绝结束。导出得到 `project.json/description.txt/trace.json/preview.jpg`；图片状态为 `annotating`，保留给 Studio 的人工审核。

`review` 返回 JSON 中的缺失项和诊断。`0` 表示当前会话满足完成条件；`2` 表示未完成、参数/文件错误或仍需复核。已生成文件不等于完成。未完成时只有显式 `export --allow-partial` 才导出部分结果，交付时需说明限制。

## 多图和恢复

由当前 Agent 对用户指定的每张图分别执行 `init → 看图 → 各工具 → 自检确认 → finish`；用不同输出目录保存会话，再合并：

```bash
npm run plugin -- merge out/image-1 out/image-2 \
  --output-dir out/combined --project-name "标注项目"
```

合并输入应覆盖全部预期图片；未完成会话默认拒绝合并，接受部分结果时显式传 `--allow-partial`。继续已有会话时 `review` 后执行剩余工具，不重新调用 `init`。此入口不会启动额外的推理模型或后台代理循环。
