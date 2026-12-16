# Grounding Studio

Grounding Studio 提供三套**严格隔离、各司其职**的图像标注与评估工作台及单插件三技能 Codex 工具箱（v0.8.0）。

| 任务工作台 / 技能 | 适用场景 | 组织层级 | 校验与渲染特性 | 主要交付文件 |
| --- | --- | --- | --- | --- |
| **[指代标注](http://localhost:5174/#/grounding)** / `$auto-label` | 自然场景、实验器材、电路图、UI 的 10 类显式 Query（点 / 线 / 独立文本 / 面级指代 / 内部细粒度部件 / 拒识）与像素分割 | 多项目 × 多图库（支持搜索、筛选、目录上传、多选批量后台标注） | 子进程隔离 Python 沙箱、几何与语义确定性审计、防遮挡标签与高密度分层对比图、可选独立裁判 VLM | `project.json`、`annotations.json`、原分辨率 `masks/`、`*-refseg.zip` |
| **[试卷框题](http://localhost:5174/#/question-det)** / `$question-det` | 试卷、教辅、练习册多页细粒度多边形题目框选（13 类区域、8 类关系、7 类残缺定标、跨页衔接与缺页防护） | **整套试卷（Exam Set）× 有序多页**（拖拽调序、PDF 拆页、Macro/Fine 双视图） | 0–1000 标尺巡检与局部放大、同题子区域重叠与页码跳号审计、像素漏框/过度留白/边缘裁切审计、独立 Stage-2 复核 | `project.json`、`questions.json`、Macro/Fine 总览拼图、`*-questions.zip` |
| **[自动评估](http://localhost:5174/#/auto-eval)** / `$auto-eval` | 对指代标注与试卷框题结果进行**严格只读独立盲审质检**、GT 基准评测、A/B 回归对比、多层级指标量化与根因诊断 | **多层级自适应**（指代：`object→query→image→project→batch`；试卷：`region→entity→relation→page→exam_set→batch`） | 6 类高信噪比视觉取证图、6 维评分 + 64 项缺陷编码 + 6 类工程根因 + S0 硬红线一票否决 + 自检诚实度校准 | `eval_report.json`、`eval_report.md`、`eval_dashboard.html`、`fix_plan.json`、分层 CSV |

两项任务在前后端服务设置、多工作区存储与单插件双技能层面完全解耦；均支持后台异步任务队列（关闭弹窗或切换页面不中断执行）与本地文件存储（可插拔 `AssetStore` 接口，后续可平滑对接独立文件服务器/对象存储）。

## 快速启动

建议使用 Node.js 20+ 与 Python 3.10+：

```bash
npm run setup
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
```

分别启动后端和前端：

```bash
backend/.venv/bin/uvicorn main:app --app-dir backend --reload --port 8174
npm run dev
```

打开 [http://localhost:5174/](http://localhost:5174/)，通过顶栏一键切换「指代标注」与「试卷框题」工作台。后端健康检查见 `/api/health`，接口文档见 `/docs`。

本次飞书图片集的 20 张图片、三方案 60 份结果已接入顶栏「[批测对比](http://localhost:5174/#/batch-results)」。支持同图三列标注对比、指代高亮、自动评分与证据、检验修复轨迹，以及跳转编辑和评估报告。数据导入与接口说明见 [批测结果接入](docs/benchmark-results.md)。

## 本地存储与文件服务器扩展设计

- **多项目 / 多套卷管理**：所有项目与试卷套均保存在本地 SQLite（`workspaces` 表，`GET/POST/PUT/DELETE /api/workspaces`），浏览器 IndexedDB 作为离线兜底。
- **独立图像资源库（`AssetStore`）**：上传或保存的图片自动按 SHA-256 去重落盘到 `backend/data/assets/`（可用 `GROUNDING_ASSETS_DIR` 自定义），前端缩略图按需请求 `/api/assets/<id>/thumb`，告别几十 MB 整包 Base64 传输；导出便携 `project.json` 或 ZIP 时再自动内联。后续只需实现 `backend/core/storage.py` 中的 `AssetStore` 协议即可无缝切换为远程文件服务器或 S3/OSS。
- **后台异步任务队列（`JobManager`）**：单图/批量指代标注与整套试卷自动框题通过 `/api/jobs/grounding`、`/api/jobs/question-det` 异步执行，支持实时日志流、取消与一键应用结果。

## 接入模型与环境变量

参考 [backend/.env.example](backend/.env.example)，在仓库根目录或 `backend/` 下配置 `.env`：

| 配置项 | 用途 |
| --- | --- |
| `REFDET_BASE_URL` / `REFDET_API_KEY` / `REFDET_MODEL` | 指代标注 OpenAI 兼容多模态模型（默认 `doubao-seed-2-1-pro-260915`） |
| `REFDET_VERIFIER_MODEL` | 可选：指代标注独立视觉裁判模型 |
| `QDET_BASE_URL` / `QDET_API_KEY` / `QDET_MODEL` | 可选：试卷框题专用模型配置（留空继承 `REFDET_*`） |
| `QDET_VERIFIER_MODEL` | 可选：试卷框题 Stage-2 独立视觉复核/自修模型 |
| `SGLANG_URL` / `SEGMENT_IMAGE_URL` / `SAM_SERVICE_URL` | 仅指代标注使用：文本分割与 SAM2 框提示分割服务 |
| `VISION_PYTHON_TIMEOUT_SEC` | 视觉 Python 子进程隔离沙箱超时（默认 `15` 秒） |
| `GROUNDING_DATABASE` / `GROUNDING_ASSETS_DIR` | SQLite 路径与本地图像资源存储目录 |

## 单插件三技能 Codex 插件（v0.8.0）

安装单一插件 `grounding-studio` 即可按任务路由使用 `$auto-label`、`$question-det` 与 `$auto-eval` 三个完全隔离的技能：

```bash
codex plugin marketplace add .
codex plugin add grounding-studio@grounding-studio-local
```

验证三个技能环境：

```bash
npm run plugin -- check --project-root .
npm run plugin:qdet -- check --project-root .
npm run plugin:eval -- check --project-root .
```

详细任务路由表与命令示例见 [plugins/grounding-studio/README.md](plugins/grounding-studio/README.md)。

## 代码结构与测试验证

| 目录 | 职责 |
| --- | --- |
| `frontend/src/features/grounding/` | 指代标注工作台（多项目、图库批量操作、10 类 Query 编辑器） |
| `frontend/src/features/question-det/` | 试卷框题工作台（套卷 Exam Set 管理器、多页拖拽调序、关系编辑、像素校验） |
| `frontend/src/components/` | 统一防遮挡高性能画布、任务中心抽屉、任务隔离设置与导出弹窗 |
| `backend/core/` | 共享几何、防遮挡渲染、EXIF/图像读取、可插拔 `AssetStore` + SQLite、异步 `JobManager`、隔离 Python 沙箱 |
| `backend/harness.py` / `backend/question_det.py` | 各自独立的指代标注引擎与 5 阶段多页框题引擎 |
| `plugins/grounding-studio/` | 单插件双技能（`$auto-label` + `$question-det`） |

```bash
npm run build
npm run test:api
npm run test:plugin
```
