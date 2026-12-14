# Grounding Studio Codex Plugin

两个技能各自管理会话和导出目录。项目入口、输出文件和上传地址如下。

| 技能 | 运行入口 | 主要产物 | 上传接口 |
| --- | --- | --- | --- |
| [指代标注](skills/auto-label/SKILL.md) | `npm run plugin -- check` | `project.json`、`annotations.json`、掩码 | `/api/projects/grounding` |
| [试卷框题](skills/question-det/SKILL.md) | `npm run plugin:qdet -- check` | `project.json`、`questions.json`、预览拼图 | `/api/projects/question-det` |

上传前请核对服务器、任务和备份。框题的 `--merge-remote` 会保留未重复的远端图片，整份题框文档由本次上传替换。不同试卷请分别保存项目文件。两个工作台的数据迁移见[项目管理指南](../../docs/projects.md)。

**当前 Codex Agent 是主模型。** 加载 `$auto-label` 后，由当前 Agent 直接看图、写图像描述、规划 Query、定位目标、选择工具、查看叠加结果并修正。插件把这套流程及本地工具带到当前会话，不另行启动语言模型代理。

流程采用**10 类显式 Query（点 / 线 / 文本 / 面级多维指代 / 拒识）+ 双层多粒度（宏观核心主体 + 物体内部细粒度关键子件）× 一物多表**，通过 `also_query_ids` 一次绑定共享几何。本地工具封装**读取本地 `.env` 的文本分割服务（`run_segment_image`，不含 SAM）**——调用后自动输出叠加预览图供当前 Agent 肉眼验收（好则保留 `geometry_ref`，不好再调参重试或用 `run_python`/手动几何修正），同时提供 Python 视觉处理、规则校验和数据集导出。默认 Query 上限为 36（范围 `1..80`）。

## 结构与运行方式

```text
grounding-studio/
├── plugin.json                      # Agent Plugins 标准入口，版本 0.6.0
├── .codex-plugin/plugin.json         # Codex 兼容入口
├── assets/icon.svg
└── skills/
    ├── auto-label/                  # $auto-label：10 类 Query 多粒度 RefDet/RefSeg
    │   ├── SKILL.md                 # 当前 Agent 的标注流程
    │   ├── agents/openai.yaml
    │   ├── references/workflow.md   # 类别、坐标、状态与完成规则
    │   ├── references/commands.md   # 工具参数和 JSON 示例
    │   ├── references/vision-python.md
    │   └── scripts/run.py           # 持久化本地工具入口
    └── question-det/                # $question-det：多页细粒度多边形题目框选
        ├── SKILL.md                 # 当前 Agent 的多页题框标注流程
        ├── agents/openai.yaml
        ├── references/spec.md       # 13 类区域、8 类关系、7 类残缺与全工具参数示例
        └── scripts/run.py           # 多页持久化会话、校验、Macro/Fine 渲染与导出 CLI
```

```text
当前 Codex Agent（理解、规划、工具选择、自检、修正）
    ↕ 逐次提交参数 / 实际打开原图与叠加图
本地工具（状态、几何、裁剪、渲染、校验、导出）
    ↕ 按需调用（自动读本地 .env，返回预览图验收：好保留 / 不好修改）
文本分割服务（/segment/image，不含 SAM）
```

插件不调用项目原有的大模型 Agent 循环，不需要 `REFDET_BASE_URL/REFDET_API_KEY` 或 `--model`。项目的 Web 自动标注及 `harness/batch-label` 命令仍属于独立功能。兼容后端的 `vlm_polygon/point/line` 标签仅表示当前 Agent 提交的直接几何。

本插件需要本地 Grounding Studio 项目和后端 Python 依赖；脚本复用其中的确定性工具实现。插件包不含业务后端、模型权重或密钥。

## 安装

仓库 `.agents/plugins/marketplace.json` 注册 `grounding-studio-local` 本地来源。可在 Codex 插件目录选择此来源安装，或在支持的 CLI 中执行：

```bash
# 在本仓库根目录运行
codex plugin marketplace add .
codex plugin add grounding-studio@grounding-studio-local
```

安装后在新聊天选择 Grounding Studio 并调用 `$auto-label`。插件会复制到 Codex 缓存，使用时提供项目绝对路径或设置 `GROUNDING_STUDIO_ROOT`。更新本地插件后刷新来源、重新加载插件/新聊天，按客户端提示重启。仓库创建插件本身不会自动修改用户安装配置。

版本 `0.5.0` 新增与点/线/面同级的独立「文本 (`text`)」类别，强化物体内部细粒度子件召回（如接线柱、表盘、指针、正负极、刀片等），**移除插件内 SAM 并封装读取本地 `.env` 的文本分割服务（`run_segment_image`）**，调用后自动回传叠加预览图供模型判断保留或修改。`check` 会核对后端 `also_query_ids` 与 `text` 类别支持，并汇报本地 `.env` 文本分割配置状态（不泄露密钥）。已有会话保留其 Query 上限。

## 使用

```text
使用 $auto-label，由你直接标注 /data/physics 中的图片。
Grounding Studio 项目在 /path/to/mask-labeling，输出到 /data/labels。
先选核心元素，再围绕每个元素生成多条有依据的表达，用 also_query_ids 一次绑定。
文本指代标实体本身；只有显式 文本"xxx"（basic_category）才标文字区域。
逐图查看原图与最新叠加预览，修正相关表达后保存会话并合并项目。
```

本仓库工具入口：

```bash
npm run plugin -- check --project-root .
npm run plugin -- init frontend/public/images/bedroom.jpg --output-dir out/bedroom
```

`init` 只建立会话。随后当前 Agent 通过 `tool --name ... --args-file ...` 提交自己写的描述、规划、几何和自检确认，整个语义流程在当前聊天中完成：

```text
save_description → 核心元素与多种表达规划 → 按需定位/分割 → 批量绑定表达
    → render_and_verify → 当前 Agent 实际看图 → 修正或 confirm_visual_review
    → finish → export
```

```bash
npm run plugin -- review out/bedroom
npm run plugin -- export out/bedroom --status done
npm run plugin -- merge out/image-1 out/image-2 --output-dir out/combined --status done
# 用户要求上传时，将项目合并到指定后端（未提及的远端图像保留）
npm run plugin -- upload out/combined --api-url http://127.0.0.1:8174/api --merge-remote
```

详细参数见 [commands.md](skills/auto-label/references/commands.md)，流程规范见 [workflow.md](skills/auto-label/references/workflow.md)。Python 视觉输出、裁剪 mask 坐标、孔洞限制及 `reuse_query_id` 的快照语义见 [vision-python.md](skills/auto-label/references/vision-python.md)。

常规复杂场景可覆盖 3–6 个宏观核心主体并主动下钻到物体内部关键细粒度子件（如接线柱、正负极、表盘、指针、刀片、按钮/拉手等），兼顾细粒度同类集合召回与重点目标一物多表；按用户范围和总上限取舍，不强凑数量。`text_ref` 如“小车A”“电流表的0.6接线柱”指实体/子件本身；召回文字区域本身必须归入与点/线/面同级的独立 `text`（文本）类别（如 `文本"A"`、`电流表的文本"0.6"`）。`also_query_ids` 绑定完整目标集合；多实例类别与单实例表达应通过 `target_index` 分开关联。

每次修改标注会使旧预览确认失效，必须重新渲染和看图。工具只能记录当前 Agent 的确认，不能自动证明语义正确。`export` / `merge` 输出 `project.json`、`annotations.json`、原分辨率二值 PNG masks、描述和数据集 ZIP；平台界面导入使用 `project.json`，ZIP 用于数据集交付。单图目录保留轨迹与预览，合并目录的 `review.json` 引用原会话；ZIP 不包含轨迹或叠加图。

完整会话可用 `--status done` 标记完成；部分结果只能保留 `annotating`。`upload` 仅在用户要求上传时执行，支持会话、项目文件或导出目录。项目文件默认保留自身状态，会话默认 `annotating`，显式 `--status` 覆盖传入图像的状态。`--merge-remote` 保留未提及的图像并替换同 ID 图像，省略则替换远端整个项目。

当前 Agent 的 Token 与费用属于当前会话，脚本没有精确 usage，不生成虚构的零费用或按图预算。辅助服务的成本依据其实际计费。

## 验证

```bash
npm run test:plugin
```

## 多页题目框选技能 (`$question-det`, v0.6.0)

除 `$auto-label` 外，插件现新增 `$question-det` 技能（`skills/question-det/`），用于多页教辅/试卷的多边形细粒度题目框选（`q_label` + `bind_id` 双字段、小题拆分、分离配图、公共题干/完形拆框绑定、手写解答拆类、例题与印刷解析、跨页衔接与缺页防误连、残缺题定标及 Macro/Fine 双视图拼图导出）：

```bash
npm run plugin:qdet -- check --project-root .
npm run plugin:qdet -- init ./my_exam_pages --output-dir out/qdet_session --document-name "七下数学"
npm run plugin:qdet -- review out/qdet_session
npm run plugin:qdet -- export out/qdet_session --render-crops --status done
```

测试使用临时合成图片与模拟 HTTP，验证主模型调用被阻止、视觉输出、共享几何、看图确认、二值 masks/孔洞、ZIP 与上传合并；不连接实际模型或平台。包格式依据 [Codex 插件构建指南](https://developers.openai.com/codex/plugins/build) 与 [Agent Plugins manifest schema](https://agent-plugins.org/schemas/1.0.0/plugin.schema.json)。
