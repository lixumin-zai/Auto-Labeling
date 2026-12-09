# Grounding Studio Codex Plugin

**当前 Codex Agent 是主模型。** 加载 `$auto-label` 后，由当前 Agent 直接看图、写图像描述、规划 Query、定位目标、选择工具、查看叠加结果并修正。插件把这套流程及本地工具带到当前会话，不另行启动语言模型代理。

本地工具负责持久化、裁剪、几何计算、规则校验、叠加渲染及 Studio 项目导出。SAM2 / 文本分割是可选辅助能力，目标解释与最终检查由当前 Agent 完成。

## 结构与运行方式

```text
grounding-studio/
├── plugin.json                      # Agent Plugins 标准入口，版本 0.2.0
├── .codex-plugin/plugin.json         # Codex 兼容入口
├── assets/icon.svg
└── skills/auto-label/
    ├── SKILL.md                     # 当前 Agent 的标注流程
    ├── agents/openai.yaml
    ├── references/workflow.md       # 类别、坐标、状态与完成规则
    ├── references/commands.md       # 工具参数和 JSON 示例
    └── scripts/run.py               # 持久化本地工具入口
```

```text
当前 Codex Agent（理解、规划、工具选择、自检、修正）
    ↕ 逐次提交参数 / 实际打开原图与叠加图
本地工具（状态、几何、裁剪、渲染、校验、导出）
    ↕ 按需调用
SAM2 等辅助分割服务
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

版本 `0.2.0` 将原先的 `single/batch` 外部模型调用入口替换为当前 Agent 的逐步工具入口；旧的模型、预算与轮次参数不适用于本插件。

## 使用

```text
使用 $auto-label，由你直接标注 /data/physics 中的图片。
Grounding Studio 项目在 /path/to/mask-labeling，输出到 /data/labels。
仅使用 point、line、part、text_ref、no_target。
逐图查看原图与最新叠加预览，修正后保存会话并合并项目。
```

本仓库工具入口：

```bash
npm run plugin -- check --project-root .
npm run plugin -- init frontend/public/images/bedroom.jpg --output-dir out/bedroom
```

`init` 只建立会话。随后当前 Agent 通过 `tool --name ... --args-file ...` 提交自己写的描述、规划、几何和自检确认，整个语义流程在当前聊天中完成：

```text
save_description → plan_queries → 按需定位/分割 → upsert_annotation
    → render_and_verify → 当前 Agent 实际看图 → 修正或 confirm_visual_review
    → finish → export
```

```bash
npm run plugin -- review out/bedroom
npm run plugin -- export out/bedroom
npm run plugin -- merge out/image-1 out/image-2 --output-dir out/combined
```

详细参数、工具 JSON、裁剪/分割、看图确认与部分结果导出见 [commands.md](skills/auto-label/references/commands.md)，类别和坐标规范见 [workflow.md](skills/auto-label/references/workflow.md)。

每次修改标注会使旧预览确认失效，必须重新渲染和看图。工具只能记录当前 Agent 的检查确认，不能自动证明语义正确。产物为 Studio `project.json`、描述、当前 Agent 工具轨迹和叠加图；状态保留 `annotating`，人工审核后可从 Studio 导出训练 ZIP。

当前 Agent 的 Token 与费用属于当前会话，脚本没有精确 usage，不生成虚构的零费用或按图预算。辅助服务的成本依据其实际计费。

## 验证

```bash
npm run test:plugin
```

测试使用临时合成图片和本地工具，验证外部语言模型调用被阻止、状态持久化、坐标与项目导出、看图确认随版本失效和未完成结果处理。包格式依据 [Codex 插件构建指南](https://developers.openai.com/codex/plugins/build) 与 [Agent Plugins manifest schema](https://agent-plugins.org/schemas/1.0.0/plugin.schema.json)。
