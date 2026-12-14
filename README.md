# Grounding Studio

Grounding Studio 提供两个独立的图片标注工作台。浏览器负责绘制、复核和本地保存，FastAPI 提供项目同步、模型推理和校验。两项任务共用一套前后端服务，各自维护项目、图片列表、历史记录、进度和服务设置。

| 工作台 | 适用场景 | 操作与规范 | 主要交付文件 |
| --- | --- | --- | --- |
| [指代标注](http://localhost:5174/#/grounding) | 给图片中的实例、文字、点和线建立自然语言关联 | [指代标注指南](docs/grounding.md) | `annotations.json`、可选二值掩码 |
| [试卷框题](http://localhost:5174/#/question-det) | 按页标注题目、子题、公共材料和跨页关系 | [框题指南](docs/question-detection.md) | `questions.json`、有序页面和关系 |

两个工作台都能导出嵌入原图的 `project.json` 供继续编辑。需要在两个任务中使用同一张图片时，分别导入即可。

## 快速启动

在项目根目录执行以下命令。建议使用 Node.js 20 或更高版本、Python 3.10 或更高版本。下文的虚拟环境路径适用于 macOS 和 Linux。

```bash
npm run setup
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
```

分别在两个终端启动后端和前端。

```bash
backend/.venv/bin/uvicorn main:app --app-dir backend --reload --port 8174
```

```bash
npm run dev
```

打开 [本地工作台](http://localhost:5174/)，通过画布顶部切换任务。Vite 将 `/api` 代理到 `127.0.0.1:8174`。可通过 [健康检查](http://127.0.0.1:8174/api/health) 和 [OpenAPI](http://127.0.0.1:8174/docs) 核对后端。

### 无模型体验

- 仅启动前端即可绘制指代图元、编辑题框轮廓、导入图片和保存项目 JSON。指代工作台提供室内图片，框题工作台提供数学练习卷。
- 启动后端即可在「试卷框题 → 自动框题」载入六页仿真试卷，检查跨页关系和双视图。分类配置、全文校验、题框 ZIP 和 SQLite 同步也需要后端。
- 命令行可直接生成仿真结果，无需模型密钥。

```bash
npm run question-det -- --simulate --output-dir ./qdet_sim --render-crops
```

### 接入模型

参考 [环境变量示例](backend/.env.example)，在仓库根目录或 `backend/` 下配置 `.env`，保存后重启后端。已有系统环境变量优先。两项任务可以使用同一模型服务，也可在各自「服务设置」中覆盖模型地址与名称。

| 配置项 | 用途 |
| --- | --- |
| `REFDET_BASE_URL`、`REFDET_API_KEY`、`REFDET_MODEL` | OpenAI 兼容多模态模型。指代自动标注需要工具调用能力，框题需要结构化输出 |
| `SGLANG_URL` 或 `SAM_SERVICE_URL`、`SEGMENT_IMAGE_URL` | 指代任务可选的框提示分割和文本分割 |
| `GROUNDING_DATABASE` | SQLite 文件路径，默认 `backend/data/grounding.sqlite3` |
| `CORS_ORIGINS` | 允许跨域访问的前端来源 |

模型调用会将图像及相关上下文发送到配置的服务。浏览器服务设置保存在本机，公共设备建议使用后端环境变量配置密钥。预算和计价说明见 [自动标注引擎](docs/agent-harness.md)，完整环境变量见 [API 协议](docs/api-protocol.md)。

## Codex 插件安装与更新

安装一次 Grounding Studio 插件即可使用 `$auto-label`（指代标注）和 `$question-det`（试卷框题）。插件复用本仓库的 Python 后端。先按[快速启动](#快速启动)安装后端依赖，再在仓库根目录执行以下命令。

### 首次安装

```bash
codex plugin marketplace add .
codex plugin add grounding-studio@grounding-studio-local
codex plugin list --marketplace grounding-studio-local
```

列表中应显示 `installed, enabled`。打开新的 Codex 会话，输入 `$auto-label` 或 `$question-det` 选择对应技能。如果从其他目录启动 Codex，可以先在仓库根目录执行 `export GROUNDING_STUDIO_ROOT="$PWD"`，再从同一终端启动 Codex。

### 更新插件

从远端获取新版时，先在仓库根目录执行 `git pull --ff-only`。如果已经在本地修改了插件，直接执行以下命令即可刷新 Codex 缓存，即使插件版本号没有变化。

```bash
codex plugin add grounding-studio@grounding-studio-local
codex plugin list --marketplace grounding-studio-local
```

核对列表中的版本和 `SOURCE` 路径，然后新建会话加载更新。若本次更新修改了 `backend/requirements.txt`，请重新执行 `backend/.venv/bin/pip install -r backend/requirements.txt`。

### 检查两个技能的运行环境

```bash
npm run plugin -- check
npm run plugin:qdet -- check --project-root .
```

指代标注返回 `"ready": true`、试卷框题返回 `"ok": true` 表示本地依赖检查通过。更多用法见[插件指南](plugins/grounding-studio/README.md)。

## 项目保存与迁移

浏览器在当前站点的 IndexedDB 中按任务保存项目。切换任务可保留当前图片和撤销历史，刷新后从最近一次本地保存恢复项目。开启同步后，编辑会写入该任务在 SQLite 中的当前项目。首次连接已有服务时，请先「载入后端项目」核对内容，再保存同步设置。项目接口采用整份替换，多人协作前请约定写入顺序并留存 JSON。

旧版的浏览器项目和 SQLite `current` 仍保留。旧混合项目可以在两个工作台分别导入，各自取用匹配的数据。迁移步骤、备份与回滚见 [项目管理指南](docs/projects.md)。

## 开发与验证

| 目录 | 主要职责 |
| --- | --- |
| `frontend/src/` | React 工作台、画布、任务状态和导出 |
| `backend/main.py` | FastAPI、SQLite、请求校验与 NDJSON 流 |
| `backend/harness.py`、`backend/services/` | 指代标注工具调用、图像处理与分割适配 |
| `backend/question_det.py` | 试卷区域、实体关系、跨页校验与渲染 |
| `plugins/grounding-studio/` | [Codex 插件](plugins/grounding-studio/README.md) 中的 `$auto-label` 和 `$question-det` |

```bash
npm run build
npm run test:api
npm run test:plugin
```

手工验收时，在两个工作台分别导入不同图片，切换后撤销一次，刷新并检查各自的数据。导出两个 ZIP，复核任务字段、标注文件和项目回导结果。项目管理指南附有详细验收表。
