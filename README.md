# Grounding Studio

面向 **Referring Detection & Segmentation（RefDet / RefSeg）** 与 **多页细粒度题目框选（Question Detection v1.0）** 的可视化标注与闭环自动标注平台。

- **前端工作台**：`React 19 + TypeScript + Vite`（Optical Lightbox 交互界面），支持 **10 类显式 Query** 标注（点、线、独立文本类别、面级多维区域与无目标拒识）、**多页题目框选工作台**（支持多边形精标、双视图 Macro/Fine 拼图与一键载入 25 类仿真）、多对多关联、图片描述文本管理、Token 成本统计，以及**实时可视化 Agent 执行控制台**。
- **数据与推理后端**：`FastAPI + SQLite + httpx`，提供持久化存储、独立 SAM / SAM 2 分割转发、**Pi-Style 闭环多轮工具调用 Agent Harness**、**5 阶段多页题目框选闭环引擎（含跨页衔接与缺页防误连）**、NDJSON 实时事件流推送及本地高并发批量自动标注入口。

---

## 目录导航

- [快速启动](#快速启动)
- [10 类显式 Query 标注规范](#10-类显式-query-标注规范)
- [前端交互工作台与快捷键](#前端交互工作台与快捷键)
- [闭环自动标注 Agent Harness](#闭环自动标注-agent-harness) → 详见 [docs/agent-harness.md](docs/agent-harness.md)
- [多页题目框选自动标注](#多页题目框选自动标注) → 详见 [docs/question-detection.md](docs/question-detection.md)
- [本地批量自动标注](#本地批量自动标注) → 详见 [docs/agent-harness.md](docs/agent-harness.md#7-单图-cli-与本地批量自动标注)
- [成本统计与图片描述保存](#成本统计与图片描述保存)
- [API 与实时流式协议](#api-与实时流式协议) → 详见 [docs/api-protocol.md](docs/api-protocol.md)
- [数据结构与导出格式](#数据结构与导出格式)
- [验证与测试](#验证与测试)
- [Codex 插件](#codex-插件) → [插件说明与安装](plugins/grounding-studio/README.md)

---

## 系统架构

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  Frontend (React 19 + Vite, :5174)                                      │
│  • 标注画布 (点 / 线[线段·直线·曲线] / 多边形 / 画笔 / 橡皮 / SAM 提示)     │
│  • 10 类 Query 管理面板 + 多页题框工作台 (Macro/Fine 双视图 · 关系检视器)    │
│  • 实时 Agent 控制台 (订阅 NDJSON 流：轮次 / 工具 / 缩略图 / 预算 / 停止)  │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ /api (Vite Proxy -> :8174)
┌───────────────────────────────▼─────────────────────────────────────────┐
│  Backend (FastAPI + SQLite, :8174)                                      │
│  • /api/project                 SQLite 持久化与完整性校验                │
│  • /api/inference/sam           独立 SAM / SAM 2 HTTP 适配转发           │
│  • /api/harness/auto-label*     Pi-Style 闭环 RefDet/RefSeg Agent        │
│    └─ 9 个核心工具：save_description / plan_queries / crop_zoom /        │
│       run_python(沙箱) / run_sam2 / run_segment_image / upsert_annotation /│
│       render_and_verify(看图自检) / finish                               │
│  • /api/question-det/*          5 阶段多页细粒度题目框选闭环引擎         │
│    └─ 13 类多边形 · 8 类关系 · 7 类残缺 · 滑动窗口跨页衔接 · 双视图拼图  │
└───────────────┬──────────────────────────────────┬──────────────────────┘
                │ OpenAI-Compatible API            │ Optional HTTP
     ┌──────────▼───────────┐            ┌─────────▼──────────┐
     │ 多模态大模型 (豆包等) │            │ 独立 SAM / SAM2 服务│
     └──────────────────────┘            └────────────────────┘
```

---

## 快速启动

### 1. 环境准备与依赖安装

```bash
# 1) 安装前端依赖（项目根目录）
npm run setup

# 2) 创建后端虚拟环境并安装依赖（Python 3.10+）
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
```

### 2. 配置环境变量

复制 [backend/.env.example](backend/.env.example) 为项目根目录 `.env`（或 `backend/.env`）并填入模型配置（后端会自动加载两处 `.env`，且不覆盖已有系统环境变量）：

```dotenv
# 多模态模型配置（OpenAI 兼容接口，如豆包 / OpenAI / 内部网关）
REFDET_BASE_URL=https://your-llm-gateway/v1/
REFDET_API_KEY=your-api-key
REFDET_MODEL=doubao-seed-2-1-pro-260915
# 针对豆包 Seed 2.x 思考模型，默认 minimal 以兼顾速度与工具调用准确率
REFDET_REASONING_EFFORT=minimal

# 豆包 Token 计价配置（元 / 百万 Token）
REFDET_PRICE_INPUT_PER_M=4.8
REFDET_PRICE_OUTPUT_PER_M=24.0
REFDET_PRICE_CACHE_HIT_PER_M=1.2
REFDET_CURRENCY=CNY
# 美元计费模型（如 gemini-4-hydrogen）折算人民币汇率，前端统一按 ¥ 展示
USD_TO_CNY_RATE=6.7

# 可选：SGLang 文本分割与 SAM2 bbox 分割，由模型自主选择
SGLANG_URL=http://10.195.0.3:45678
SGLANG_API_KEY=your-sglang-api-key
SGLANG_TIMEOUT=300
# 可选：分别覆盖完整端点；旧版 SAM /predict 仍受支持
SEGMENT_IMAGE_URL=
SAM_SERVICE_URL=
SAM_API_KEY=
```

### 3. 启动前后端

```bash
# 终端 1：启动后端数据与 Agent 服务（默认端口 8174）
backend/.venv/bin/uvicorn main:app --app-dir backend --reload --port 8174

# 终端 2：启动前端开发服务器（默认端口 5174，自动代理 /api -> 127.0.0.1:8174）
npm run dev
```

浏览器打开 `http://localhost:5174` 即可使用：
- 前端无后端时也可独立运行，数据自动保存在浏览器 IndexedDB。
- 点击左下角「服务设置」可测试后端健康状态、启用后端 SQLite 自动同步，或覆盖模型 / SAM2 服务地址（留空则优先使用后端 `.env` 配置）。

---

## 10 类显式 Query 标注规范

平台围绕 **10 种显式 Query 形式**设计（按 **点 / 线 / 文本 / 面级指代 / 拒识** 分层，已移除旧版 `外观属性` 与 `功能与常识推理`，前后端与自动标注系统均自动拦截废弃类别）：

| 分组 | Query 形式 (`key`) | 几何输出类型 | 典型示例 | 标注要点 |
| --- | --- | --- | --- | --- |
| 几何图元 | **点** (`point`) | `point` | 点A、直线l与圆O的交点 | 精确单个点坐标 |
| 几何图元 | **线** (`line`) | `line` (`segment` / `line` / `path`) | 线段AB、直线l、光线传播路径 | 标明线段/直线/曲线并输出有序点列 |
| 文本 | **文本** (`text`) | `region` | 文本"A"、电流表的文本"0.6"、电压表的文本"U" | **与点、线、面同级**：专门召回图中文字/标号/公式区域本身的紧致包围盒 |
| 区域指代 | **基础类别** (`basic_category`) | `region` | 酒精灯、电流表、接线柱、电流表的接线柱 | 覆盖图中（或指定母体内）全部同类物理实体或细粒度子件 |
| 区域指代 | **文本指代** (`text_ref`) | `region` | 小车A、开关S₁、电流表的0.6接线柱、电池组的正极接线柱 | **通过文字/标号定位实体或内部子件本身**（严禁只框字符；文字本身请用 `text` 类别） |
| 区域指代 | **状态** (`state`) | `region` | 点燃的酒精灯、断开的刀开关、向左偏转的电流表指针 | 仅定位满足该物理/通断状态、盛装关系或动作/受力的目标 |
| 区域指代 | **空间与方位** (`spatial`) | `region` | 左边的小球、小车上的方块、灯泡L₂底座左侧的接线柱 | 必须带明确参照物与相对方位（含母体内部相对方位） |
| 区域指代 | **序数** (`ordinal`) | `region` | 从左数第二个试管、最高的那支量筒、电流表从左数第二个接线柱 | 按空间顺序或同类特征对比定位唯一目标（宏观实体或内部子件） |
| 区域指代 | **部件级指代** (`part`) | `region` | 电流表的负接线柱、灯泡L₂的左接线柱、电流表的表盘、开关S₁的刀片 | **仅框/分割物体内部或附着的细粒度子件，严禁包含母体整件** |
| 拒识样本 | **无目标 / 拒识** (`no_target`) | `none` | 绿色的酒精灯、显微镜（图中未出现） | `elementIds` 必须为空数组 `[]` |

后端提供 `GET /api/query-schema` 返回完整的 10 类规范定义。

---

## 前端交互工作台与快捷键

### 画布与几何标注工具

- **快捷键 `1`–`7`**：
  - `1` **选择**：选中元素并拖动节点微调轮廓；`Shift + 点击`在最近边插入节点，`Alt + 点击`删除节点（多边形至少保留 3 个节点）。
  - `2` **区域（多边形）**：依次点击添加顶点，`Enter` 或点击起点闭合；支持「新建元素」与「追加区域」。
  - `3` **点**：点击画布放置精确点标注（适配 `点` 类 Query）。
  - `4` **线**：顶部选项栏可切换 `线段 (segment)` / `直线 (line)` / `曲线 (path)`，`Enter` 结束路径绘制。
  - `5` **画笔** / `6` **橡皮擦**：对所选区域 Mask 直接涂抹补充或擦除，`[` / `]` 调整画笔半径。
  - `7` **移动画布**（或任意工具下按住 `空格` / 鼠标中键拖动）：滚轮或 `+` / `-` 缩放，`0` 适应画布，`M` 显隐图层。
- **交互式 SAM 分割**：点击工具栏 `SAM` 按钮，支持正点（左键）、负点（`Alt + 左键` 或右键）与框选提示，生成的多边形可直接进入节点/画笔编辑。
- **撤销 / 重做与导航**：`⌘/Ctrl + Z`、`⌘/Ctrl + Shift + Z`、`←` / `→` 切换图像、`Delete` 删除选中元素、`⌘/Ctrl + K` 搜索图像、`?` 打开规范与快捷键弹窗。
- **完成前完整性检查**：标记图像完成时，自动检查非拒识 Query 均已关联图元、且所有图元均至少被一条 Query 引用。

### 前端实时 Agent 执行控制台

点击画布顶部工具栏 **「自动标注」** 按钮：
1. **配置参数**：选择启用的 Query 形式、单图最大迭代轮数 (`max_turns`)、单图预算上限 (`max_cost_cny`)、允许模型自主调用的工具开关（`render_and_verify` / `crop_zoom` / `run_python` / `run_sam2` / `run_segment_image` / `vlm_polygon`）与补充指令。
2. **实时运行可视化**：点击「启动闭环 Agent 自动标注」后，通过 `POST /api/harness/auto-label/stream` 实时接收并展示：
   - 顶部 **6 阶段流水线进度条**动态点亮；
   - **深色遥测 HUD**：当前轮次与动作状态、模型名称、运行计时器、实时人民币费用与预算进度条、未命中输入 / 缓存命中（含命中率）/ 输出 Token、已标/规划数量与自检修正次数；
   - **Query 规划进度芯片**：`plan_queries` 完成后即时展示全部 Query，随 `upsert_annotation` 逐条打勾或标记「自检修正」；
   - **逐轮工具调用流**：实时查看模型思考说明、工具执行状态（运行中/成功/报错与自动返工修复）、耗时、`crop_zoom` 局部放大缩略图与 `render_and_verify` 叠加自检预览图（均支持点击全屏放大）；
   - **随时中止**：支持点击「停止运行」立即中断前端流并取消后端任务。
3. **审核并一键应用**：运行结束后，可查看费用明细、工具路由统计、在线编辑生成的图片描述文本或单独导出 `.txt`，回放完整 Agent 轨迹与校验诊断，确认后点击 **「应用标注」** 写入当前图像。

---

## 闭环自动标注 Agent Harness

平台未采用固定死板的单次流水线，而是实现了 **Pi-Style 极简闭环多轮工具调用 Agent**（[backend/harness.py](backend/harness.py)）：

- **自主决策工具**：模型按目标特征自主选择 `run_segment_image`（类别/自然语言定位并分割多个实例）、`run_sam2`（已有 bbox 提取轮廓）、`run_python` 安全几何沙箱、`vlm_polygon`、`bbox_direct`、`vlm_point` 或 `vlm_line`。两个分割接口没有固定调用顺序，所有轮廓与孔洞均保留。
- **局部放大与看图自检**：支持 `crop_zoom` 局部裁切放大看清细节，调用 `render_and_verify` 将当前标注画回原图作为视觉观察回传给模型肉眼核查，发现偏框、漏标或代码报错时在下一轮自主修复。
- **硬护栏与高缓存命中**：多轮对话前缀高度复用，配合豆包前缀缓存机制（实测缓存命中率约 50%–65%，命中单价仅 ¥1.2/百万 Token），同时受最大轮数与单图人民币预算上限严格约束。

详细架构、9 个工具定义、Python 几何沙箱 API 与调优指南请参阅 **[docs/agent-harness.md](docs/agent-harness.md)**。

---

## 多页题目框选自动标注

面向 K-12 教辅、试卷与作业本多页实拍图，平台内置了完整的 **Question Detection v1.0** 标注标准与 5 阶段闭环多页自动标注引擎（[backend/question_det.py](backend/question_det.py)）：

- **多边形优先 + 双字段标识**：支持任意多边形精确贴合（矩形、L 形绕排、绕图手写）；采用 `q_label`（非唯一卷面展示编号，如 `Q1` / `Q2(1)` / `Q5-1`）+ `bind_id`（全局唯一跨栏/跨页/关系绑定键）双字段体系。
- **13 类细粒度区域 × 8 类显式关系 × 7 类残缺状态**：
  - 将大题拆解为 `question_stem` + `sub_question`（`sub_question_of`）；
  - 将公共题干、共用图表与完形填空拆分为 `shared_stem` / `shared_figure` / `shared_table` + 子题绑定（`uses_shared_stem` / `uses_shared_figure`）；
  - 将学生手写解答独立拆类为 `handwritten_answer`（`handwriting_of`），教辅例题与印刷解析拆为 `example_question` + `printed_solution`（`solution_of`）；
  - 完整覆盖并排共用图带、跨栏分离配图、跨多页长题、双页连拍、**缺页断层防误连**及 6 类残缺状态（缺头/缺尾/边缘裁切/缺引用/孤立配图/遮挡模糊）。
- **双视图拼图与前端无缝编辑**：自动输出样例同款 **Macro 总览图**（`overview_grid.jpg`）、**Fine 细粒度多边形图**（`overview_fine_grid.jpg`）、按题拼接裁切图（`crops/`）、`questions.json` 以及可直接导入前端画布微调顶点的 `project.json`。

```bash
# 零费用导出内置 6 页 · 25 类全场景仿真测试集与双视图拼图
npm run question-det -- --simulate --output-dir ./qdet_sim --render-crops

# 对真实多页试卷目录运行 5 阶段闭环自动标注
npm run question-det -- ./my_exam_pages \
  --output-dir ./qdet_out \
  --model doubao-seed-2-1-pro-260915 \
  --max-repair-turns 2 \
  --render-crops
```

画布顶部可切换 **「指代标注」** 和 **「试卷框题」**。同一张图片可保留两套标注与完成状态。点击 **「试卷框题 → 自动框题」** 上传有序页面、查看流式进度和双视图拼图，也可用 **「载入 25 类全场景仿真」** 体验。应用结果会替换整份题框文档，保留项目中的图片和指代标注，可撤销。编辑后选择「校验全文」导出 `questions.json`。完整规则和 CLI/API 参数见 [框题指南](docs/question-detection.md)。

---

## 本地批量自动标注

除 Web 界面单图实时运行外，内置了高并发本地批量脚本 [backend/batch_label.py](backend/batch_label.py)，支持**断点续跑 (`--resume`)**、**并发控制 (`--concurrency`)**、**单图与整批人民币预算护栏**，产物可直接导入前端工作台：

```bash
# 对目录内全部图片批量自动标注（2 并发、支持断点续跑、整批预算上限 ¥10）
npm run batch-label -- ./my_images \
  --output-dir ./batch_out \
  --concurrency 2 \
  --resume \
  --max-cost-per-image 0.5 \
  --max-total-cost 10.0

# 仅先试跑前 5 张图验证效果
npm run batch-label -- frontend/public/images \
  --output-dir ./batch_trial \
  --limit 5 \
  --concurrency 2

# 单图快速 CLI 运行（含轨迹与叠加预览图）
npm run harness -- frontend/public/images/bedroom.jpg \
  --output out/project.json \
  --trace out/trace.json \
  --preview out/preview.jpg
```

批量产物目录包含：
- `project.json`：可直接通过前端「导入」按钮载入复核与微调的完整项目文件；
- `descriptions.txt` 与 `descriptions/*.txt`：汇总及逐图纯文本图像描述；
- `summary.json`：整批成功/续跑/失败数、总费用（¥）、Token 与缓存命中统计、工具路由分布；
- `records/`（断点缓存）、`traces/`（逐轮 Agent 轨迹 JSON）、`previews/`（叠加预览 JPEG）。

完整参数说明见 [docs/agent-harness.md](docs/agent-harness.md#7-单图-cli-与本地批量自动标注)。

---

## 成本统计与图片描述保存

- **多模型可选与统一人民币（¥）成本统计**：
  - 未命中输入费用 = `(prompt_tokens - cached_tokens) / 1e6 × input_per_m`
  - 缓存命中费用 = `cached_tokens / 1e6 × cache_hit_per_m`
  - 输出费用 = `completion_tokens / 1e6 × output_per_m`
  - 内置可选模型（复用同一 `REFDET_BASE_URL` / `REFDET_API_KEY`，前端弹窗与批量 CLI `--model` 均可直接切换）：
    - **`doubao-seed-2-1-pro-260915`**（豆包 Seed 2.1 Pro）：输入 `¥4.8/M`、命中 `¥1.2/M`、输出 `¥24.0/M`。
    - **`gemini-4-hydrogen`**（Gemini 4 Hydrogen，全模态，1M 上下文 / 64K 输出）：美元原价输入 `$1.05/M`、命中 `$0.053/M`、输出 `$5.25/M`，按 `.env` 中 `USD_TO_CNY_RATE`（默认 `6.7`）自动折算为人民币（`¥7.035 / ¥0.3551 / ¥35.175 / 百万tok`）展示。
  - 费用会实时展示在运行 HUD、结果汇总卡片、右侧工作区顶部费用徽章以及「数据概览」整项目统计中，并随 `project.json` / `annotations.json` 持久化保存。
- **图片描述文本**：
  - Agent 首步通过 `save_description` 生成包含学科/场景、画面摘要、关键对象、文本标号、空间关系的纯文本描述并持久化到 `image.description`。
  - 前端右侧面板提供可折叠的图片描述卡片，支持手动编辑、复制与一键下载 `<image>.description.txt`；导出 ZIP 时自动写入 `descriptions/<imageId>.txt` 与汇总 `descriptions.txt`。

---

## API 与实时流式协议

后端提供 18 个核心接口（交互式 Swagger 文档位于 `http://127.0.0.1:8174/docs`）：

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `GET` | `/api/health` | 健康检查、SAM / RefDet 配置状态与当前计价配置 |
| `GET` | `/api/models` | 获取可选多模态模型列表及按汇率折算后的人民币计价 |
| `GET` | `/api/query-schema` | 返回 10 类显式 Query 标注规范定义 |
| `GET` | `/api/services/status` | 返回 `backend/services/` 下外部服务（文本分割 / SAM / 豆包一次性 Grounding）状态 |
| `POST` | `/api/services/segment-image` | 外部文本分割服务网关（`/segment/image`），返回像素+归一化多边形与可选预览图 |
| `POST` | `/api/services/sam` | 外部 SAM / SAM 2 分割服务网关（与 `/api/inference/sam` 兼容） |
| `POST` | `/api/services/doubao-grounding` | **豆包一次性多目标 Grounding 服务**（输入 `prompt` / `queries`，按 `label:caption:[x1,y1,x2,y2]` 或 `NONE` 输出，支持 JSON/纯文本及可视化预览） |
| `GET` | `/api/project` | 读取 SQLite 中保存的当前项目 |
| `PUT` | `/api/project` | 校验并保存完整项目（含图元、Query 关联、描述与成本） |
| `POST` | `/api/inference/sam` | 转发点 / 框提示至独立 SAM / SAM 2 服务并返回可编辑多边形 |
| `POST` | `/api/inference/refdet` | 单次多模态 RefDet 推理（快速基线模式） |
| `POST` | `/api/harness/auto-label` | 运行闭环 Agent Harness，同步返回完整标注、描述、轨迹与成本 |
| `POST` | `/api/harness/auto-label/stream` | **NDJSON 流式接口**，实时推送每轮思考、工具执行、缩略图、成本与最终结果 |
| `GET` | `/api/question-det/schema` | 返回多页题目框选 v1.0 规范（13 类细粒度区域、8 类关系、7 类残缺） |
| `GET` | `/api/question-det/simulation` | 零费用返回内置 6 页 · 25 类全场景仿真测试集与 Macro/Fine 双视图拼图 |
| `POST` | `/api/question-det/validate` | 对多页题目文档执行归一化、确定性校验与可选双视图重渲 |
| `POST` | `/api/question-det/auto-label` | 同步运行 5 阶段多页题目框选自动标注 |
| `POST` | `/api/question-det/auto-label/stream` | **NDJSON 流式接口**，实时推送多页检测、视觉自修与跨页衔接进度及结果 |

完整请求/响应协议、NDJSON 事件列表、SAM2 适配规范及全部环境变量说明请参阅 **[docs/api-protocol.md](docs/api-protocol.md)**。

---

## 数据结构与导出格式

```text
Project (project.json)
├── version: 1
├── name: string
└── images[]
    ├── id, name, src, width, height, status
    ├── description?: string          # 保存的图片描述纯文本
    ├── cost?: CostSummary            # 累计 Token / 缓存命中 / 人民币成本
    ├── elements[]
    │   └── shapes[]                  # polygon | stroke | point | line (segment/line/path)
    └── expressions[]
        ├── id, text, category        # 对应 10 类显式 Query 形式
        └── elementIds[]              # 多对多关联（no_target 拒识类为 []）
```

前端支持导出两种格式：
- **项目 JSON**（`<项目名>-project.json`）：嵌入图像原数据、图元、Query、图片描述与成本，可完整迁移并在任意浏览器重新导入。
- **RefSeg / RefDet 数据集 ZIP**（`<项目名>-refseg.zip`）：包含 `project.json`、`annotations.json`、逐元素原分辨率二值 PNG `masks/<imageId>/<elementId>.png`、以及 `descriptions/<imageId>.txt` 与汇总 `descriptions.txt`。

---

## 验证与测试

```bash
# 前端 TypeScript 类型检查 + Vite 生产构建
npm run build

# 后端全套契约与单元测试（SQLite、Query、两种分割协议、孔洞、重试、计费、闭环 Agent、NDJSON 与多页题目检测 25 类仿真）
npm run test:api

# Codex 插件全套测试（$auto-label 与 $question-det）
npm run test:plugin
```

## Codex 插件

自动标注流程已封装为 [Grounding Studio Codex Plugin](plugins/grounding-studio/README.md)（v0.6.0），内置两个由**当前 Codex Agent 主导**的技能：

- **`$auto-label`**：10 类 Query（点 / 线 / 文本 / 面级指代 / 拒识）与双层多粒度召回 × 一物多表，封装本地 `.env` 文本分割服务（`run_segment_image`，不含 SAM）与 Python 视觉工作台。
- **`$question-det`**：多页细粒度多边形题目框选（13 类区域、8 类关系、7 类残缺、跨页边界对照图、Macro/Fine 双视图拼图验收与导出）。

仓库插件目录位于 `.agents/plugins/marketplace.json`。

```bash
# 1) $auto-label（单图/多粒度 RefDet/RefSeg）
npm run plugin -- check --project-root .
npm run plugin -- init frontend/public/images/bedroom.jpg --output-dir out/plugin-session
npm run plugin -- review out/plugin-session

# 2) $question-det（多页题目框选）
npm run plugin:qdet -- check --project-root .
npm run plugin:qdet -- init ./my_exam_pages --output-dir out/qdet-session --document-name "七下数学"
npm run plugin:qdet -- review out/qdet-session
npm run plugin:qdet -- export out/qdet-session --render-crops --status done

# 插件全套审查测试
npm run test:plugin
```

安装方式、批量参数和调用示例见 [插件 README](plugins/grounding-studio/README.md)。
