# Python 视觉处理与几何复用

当前 Agent 编写代码、检查输出并决定下一步。`run_python` 只执行提交的代码；可以仅探索图像，也可以返回一个或多个几何。处理内存中的 `image`，展示使用 `show_image()`；读写文件使用宿主文件工具并遵守当前工作区权限。执行器使用项目现有 AST 与模块限制，不是独立的进程隔离环境。

## 观察、日志与批量几何

```python
show_image(draw_grid(image, step=100), '原图归一化坐标网格')
show_image(crop_norm(100, 200, 450, 650, scale=2.0, grid=True), '局部观察')
print('原图像素尺寸:', width, height)
```

不赋值 `result` 也可以成功，但代码至少要产生几何、日志或视觉输出。返回 `result.stdout`、`result.visual_count` 和顶层 `visual_paths: [{caption,path}, ...]`；`visual_path` 是最后一张的兼容字段。逐张打开与判断有关的输出，不只看最后一张。这里的辅助图不能替代最终 `render_and_verify` 的叠加图确认。

单次最多展示 8 张图（多图可用 PIL 拼成网格图后展示），JPEG 预览最长边 1024；stdout 最多保留 4000 字符，AST 最多 2500 节点。原图与导出 mask 仍保留原始分辨率。代码可用 `Image/ImageDraw/ImageFilter/ImageOps/ImageEnhance/ImageStat/ImageChops`、`math/statistics/colorsys/json/re` 等已有上下文；`np/cv2` 仅在目标 Python 已安装时可用，不默认假设存在。

批量生成命名几何，坐标为原图像素：

```python
result = {
    'geometries': {
        'body': {'polygon': bbox_poly(40, 20, 160, 80)},
        'center': {'point': to_px(500, 500)},
        'edge': {'points': [(40, 20), (160, 20)], 'line_kind': 'segment'},
    }
}
```

从返回的 `result.geometry_refs` 取实际引用，分别提交到预先规划的对应 Query。引用会跨工具调用保存；单个几何可直接使用 `result={'polygon': ...}`，返回 `result.geometry_ref`。`annotations` 和 `geometries` 是已有状态的观察快照，修改它们不会写回会话；所有标注修改都通过 `upsert_annotation`。

## 裁剪与 mask 的坐标

`crop_norm()` 的入参是原图 0–1000 归一化坐标，返回图可能缩放并带网格；它用于观察。几何输出和 `run_python` 中的 `bbox`、`to_px()` 均为原图像素；`to_norm()` 返回归一化 `(x,y)`。提交工具 JSON 时使用显式 `{x,y}`，不要把像素元组直接当归一化坐标。

`run_python` 输出明显越出原图像素范围时会报错，常见原因是把归一化数值直接写入 `result`。先用 `to_px(xn, yn)` 转换；执行器对很小的边界溢出会截回边缘，不能借此代替正确坐标计算。

`mask_to_polygons(mask, threshold=128, min_area=16, simplify_eps=2.0, max_contours=40, max_trace=640)` 将输入 mask 的整个范围映射到原图宽高，**不携带裁剪原点**。处理裁剪区域时，应把未缩放、未加网格的局部 mask 放回原图大小的黑底 mask，再提取轮廓，例如：

```python
# 示例像素位置需根据实际原图调整。
local = image.crop((40, 20, 160, 80)).convert('L')
local_mask = local.point(lambda p: 255 if p < 80 else 0)
full_mask = Image.new('L', image.size, 0)
full_mask.paste(local_mask, (40, 20))
show_image(full_mask, '放回原图坐标后的阈值掩码')
result = {'polygons': mask_to_polygons(full_mask, min_area=50)}
```

该助手接受 PIL 图像或二维 list/tuple，NumPy 数组需先 `.tolist()`；PIL mask 最长边超过 `max_trace`（默认 640，最大 1024）时会降采样描边，结果默认最多保留面积最大的 `max_contours`（默认 40，上限 100）个外轮廓，可覆盖电路图十余个接线柱等细小同类多实例。对极小内部子件（如十几像素宽的接线柱），建议先用 `crop_norm(..., scale=3.0, grid=True)` 放大核对位置。检查全部返回轮廓，不能无依据地只取 `polys[:1]`。

## 孔洞

当前 `mask_to_polygons()` **不返回孔洞**。带孔区域不能把其返回外轮廓直接当作完整 mask。可使用保留孔洞的辅助分割结果，或由当前 Agent 提供明确的外轮廓及对应孔洞：

```python
result = {
    'polygons': [bbox_poly(20, 20, 180, 90)],
    'holes': [[bbox_poly(70, 40, 110, 70)]],
}
```

`holes` 每组对应一个 `polygons` 外轮廓，组内可有多个孔。导出会将外轮廓转为 `add`、孔转为 `subtract`，渲染成白前景、黑背景的二值 PNG。当前 `annotations/geometries` 观察快照省略孔洞字段；复用带孔目标应使用原 `geometry_ref` 或 `reuse_query_id`，不要从快照重新拼出缺孔几何。

## 一物多表与同图元绑定

先挑出图中关键核心元素（含物体内部细粒度子件）并完成一次精确分割/定位，再把围绕同一元素的类别、空间方位、序数、状态、文本指代（如 `小车A`、`电流表的0.6接线柱` 指实体/子件本体；召回文字区域本身请归入独立的 `text` 类别）等多样化表达绑定到同一几何：

- **单次同元绑定（推荐）**：提交该元素的几何时，在 `upsert_annotation` 中直接附带 `also_query_ids`，一次将同一元素的所有同几何表达绑定到同一图元：

```json
{"query_id":"q_car_ref","also_query_ids":["q_car_spatial","q_car_ordinal"],"targets":[{"label":"小车A","geometry_ref":"geom_1"}]}
```

- **后续复用**：对已提交的来源 Query，可用 `reuse_query_id` 复用并绑定到新增表达：

```json
{"query_id":"q_spatial","reuse_query_id":"q_basic","target_index":0}
```

省略 `target_index` 会复制来源的全部兼容目标，索引从 0 开始。复杂关联可在 `targets` 内混合多个来源：

```json
{"query_id":"q_group","targets":[{"reuse_query_id":"q_left"},{"reuse_query_id":"q_right"}]}
```

`also_query_ids` 复制整个目标列表到全部别名，不会按表达自动挑选实例。基础类别召回全部同类时，对单实例的空间/标号表达应先用 `target_index` 选中对应实例，不能直接绑定全部目标。

两种复用都是提交时的几何快照。修正或重新规划来源 Query 不会自动更新其他表达；修正调用再次带上相关 `also_query_ids`，或重新逐条复用，再渲染、查看和确认。几何完全相同的 Query 导出为共享 Studio 图元，不能仅因以前复用过就假设当前仍一致。

默认 `max_queries=36`（范围 `1..80`）是上限，不要求每张图写满。非阻断诊断提示包括：

- `LOW_EXPRESSIONS_PER_ELEMENT`：上限至少 12、启用类型至少 3，且至少有一个图元时，图元平均关联表达数 < 1.8 或完全没有共享图元会触发；只在查看当前状态和显式自检时提示。围绕已有核心图元及重点内部子件补充多维表达。
- `LOW_FINE_GRAINED_COVERAGE`：启用 `part`、上限至少 16 且已标 ≥ 8 条时，若几乎全为宏观整物（物体内部嵌套子图元 < 2 且 `part` 条目 < 2）会触发；提示向核心物体内部下钻排查接线柱、正负极、表盘、指针、刀片、玻璃泡、按钮/拉手等细粒度关键部件。
- `TEXT_REF_MISUSED_FOR_LITERAL_TEXT` / `TEXT_IN_BASIC_CATEGORY`：`text_ref` 或 `basic_category` 中出现 `文本"xxx"` 等文字本身表达时可能触发，提示改归入独立的 `text`（文本）类别。这是措辞检查，不能识别实际是否误框字符；当前 Agent 仍需看图区分实体/子件与字形。

按图像依据和用户范围补充表达，不为消除提示编造点、线、状态、部件或标号。
