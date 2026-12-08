# Grounding Studio

基于 **React 19 + TypeScript + Vite** 的 Referring Segmentation 标注平台。后端使用 **FastAPI + SQLite** 管理数据，并通过适配层调用独立 SAM / SAM 2 服务；不在标注后端加载模型。

## 启动

```bash
# 在项目根目录
npm run setup
npm run dev
```

浏览器打开 http://localhost:5174 。前端可独立工作，所有图像与标注自动存储在浏览器 IndexedDB。

可选数据后端（另一个终端，Python 3.10+）：

```bash
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
backend/.venv/bin/uvicorn main:app --app-dir backend --reload --port 8174
```

Vite 将 `/api` 代理到 `http://127.0.0.1:8174`。在左下角「服务设置」中测试连接、启用后端同步，或手动载入后端项目。SQLite 数据位于 `backend/data/grounding.sqlite3`，可通过 `GROUNDING_DATABASE` 更改。同步当前浏览器项目会更新后端的当前项目；已有远端数据时，请先使用「载入后端项目」。

## 标注操作

- **工具快捷键 1–5**：依次为选择、多边形、画笔、橡皮擦、移动。支持主键盘数字键和小键盘数字键；输入文字时不触发工具切换。
- **多边形 2**：点击添加顶点，Enter 或点击起点闭合；「新建元素」创建独立元素，「追加区域」给当前元素增加不连续区域。
- **选择 1**：点击 mask 或标签选中，直接拖动图片或空白处平移画布；拖动白色节点调整轮廓；Shift + 点击在最近边缘添加节点，Alt + 点击节点删除（至少保留三个节点）。
- **画笔 3 / 橡皮擦 4**：直接补充或擦除所选 mask，`[` / `]` 调整原图像素画笔大小。
- **移动 5 / 空格 / 鼠标中键**：任何工具下都可按住空格或鼠标中键拖动，包括在 mask 节点、标签上开始拖动；松开后继续原来的标注，保留未完成的多边形。滚轮或 `+` / `-` 缩放；`0` 适应画布；`M` 隐藏／显示 Mask。
- **撤销 / 重做**：⌘ / Ctrl + Z、⌘ / Ctrl + Shift + Z。删除元素时保留原描述，未关联的描述可在「描述」页签重新关联。
- **多对多描述**：在元素下添加描述，或在「描述」页签编辑已有描述，勾选一个或多个关联元素。
- **完成检查**：完成图像前检查每个元素都有描述、每条描述都有对应元素。
- **导入**：支持多张 PNG / JPEG / WebP / GIF，或重新导入完整 `project.json`。
- **导出**：完整项目 JSON，或包含 `project.json`、`annotations.json` 和逐元素二值 PNG mask 的 RefSeg ZIP。

项目内含 6 张可交互样例图像；第一张包含 4 个初始标注元素和 6 条描述（包括多元素描述）。样例轮廓用于展示编辑流程，正式使用时请按需求细化。图片来源：Unsplash。

## SAM 接入

设置环境变量后重启后端：

```bash
export SAM_SERVICE_URL=http://127.0.0.1:8001/predict
# 可选，后端向 SAM 服务附带 Bearer Token
export SAM_API_KEY=your-token
backend/.venv/bin/uvicorn main:app --app-dir backend --reload --port 8174
```

也可在前端「服务设置」中填写 SAM 完整服务地址（覆盖环境变量）。前端点击「智能分割」，在原图添加正点（点击）、负点（Alt + 点击或右键）或拖动框选，点击「生成 mask」。返回结果可用相同的多边形／画笔工具继续编辑；可追加到当前元素或创建新元素。

### 请求协议

`POST /api/inference/sam`，后端移除 `service_url` 后转发给独立服务：

```json
{
  "image": "data:image/jpeg;base64,...",
  "image_width": 1600,
  "image_height": 1200,
  "points": [{"x": 1280, "y": 800, "label": 1}],
  "box": null,
  "service_url": "http://127.0.0.1:8001/predict"
}
```

- 坐标基于**原图像素**，左上角为 `(0, 0)`。`label=1` 为正点、`label=0` 为负点。
- `box` 是 `[x1, y1, x2, y2]`，与 `points` 至少提供一项。
- 服务返回一个或多个封闭多边形（至少三个点），坐标同样使用原图像素：

```json
{
  "polygons": [[[1050, 600], [1599, 650], [1599, 1030], [1120, 950]]],
  "score": 0.98
}
```

尚未连接真实模型时，接口返回明确的未配置状态，不生成模拟推理结果。若现有 SAM 返回二值 mask / RLE，在 `backend/main.py` 的 `segment` 适配层转成轮廓后返回即可；SAM 的模型部署与推理由独立服务负责。

### 数据接口

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/api/health` | 数据服务状态、SAM 配置状态 |
| GET | `/api/project` | 读取当前持久化项目 |
| PUT | `/api/project` | 校验并保存完整项目（含图像、元素、描述、关联） |
| POST | `/api/inference/sam` | SAM 点／框提示推理转发 |

交互式 API 文档：http://127.0.0.1:8174/docs 。后续可在相同服务中扩展批量预推理、其他模型适配器与多项目存储。

## 数据结构

```
Project
└── images[]
    ├── elements[]
    │   └── shapes[]  # 有序 add/subtract 的 polygon 或 stroke
    └── expressions[]
        └── elementIds[]  # 描述 → 元素的多对多关系
```

`shapes` 顺序执行：多边形填充或圆头笔画；`add` 增加、`subtract` 擦除。导出的 PNG 将这些编辑合成为原始分辨率的单元素二值 mask；`annotations.json` 保留可编辑原始几何、元素身份和描述关联。`project.json` 嵌入图像，可完整迁移与重新导入。

## 验证

```bash
npm run build
npm run test:api
```

后端测试覆盖 SQLite 持久化、多对多关联、无效引用、提示坐标验证、SAM 请求转发以及无效推理响应。
