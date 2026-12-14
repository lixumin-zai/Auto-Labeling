# 项目管理与旧数据迁移

[项目首页](../README.md) · [指代标注](grounding.md) · [试卷框题](question-detection.md) · [API 协议](api-protocol.md)

## 项目边界与套卷层级（v1.1 升级）

两个工作台按任务彻底隔离，仅挂载当前激活任务的工作台与服务设置，互不共享项目状态或模型配置：

- **指代标注（`#/grounding`）**：支持在后端管理多个独立指代项目（`GET/POST/PUT/DELETE /api/workspaces?task=grounding`），每个项目下管理多张图像、搜索筛选与多选批量后台标注。
- **试卷框题（`#/question-det`）**：严格按**「套卷（Exam Set）」层级**组织（`GET/POST/PUT/DELETE /api/workspaces?task=question-det`），每套试卷包含多张有序页面（支持拖拽或按钮调序、PDF 拆页、印刷页码、版面类型、Macro/Fine 双视图及整套结构+像素校验）。

| 项目属性 | 指代标注 | 试卷框题 |
| --- | --- | --- |
| 浏览器入口 | `/#/grounding` | `/#/question-det` |
| `project.json` 的 `task` | `grounding` | `question-det` |
| 组织层级 | 多项目 × 多张图 | **多套卷（Exam Set）× 有序多页** |
| 标注内容 | `images[].elements` 与 `images[].expressions` | `questionDocument.pages[].regions`、实体与关系 |
| 完成状态 | `images[].status` | `questionDocument.pages[].review_status` |
| 多工作区同步 | `/api/workspaces?task=grounding`（兼容 `/api/projects/grounding`） | `/api/workspaces?task=question-det`（兼容 `/api/projects/question-det`） |
| 图像存储 | 本地 `AssetStore`（`/api/assets/<id>` + `/thumb` 缩略图，可平滑替换远程文件服务器） | 同左（导出便携 JSON/ZIP 时自动内联） |
| 后台异步任务 | `POST /api/jobs/grounding` | `POST /api/jobs/question-det` |
| Codex 插件技能 | `$auto-label` | `$question-det` |

`project.json` 是可继续编辑的项目文件，版本号为 `1`。前端导出时会嵌入原图。`annotations.json` 和 `questions.json` 面向下游使用，恢复编辑时请选择 ZIP 内的 `project.json`。

## 本地保存与远端同步

1. 浏览器按站点保存数据。在同一标签页内切换会保留两份撤销历史。刷新后重新从 IndexedDB 读取项目，历史记录仅在当前会话内保留。关闭或刷新前请等保存提示结束。
2. 进入当前任务的「服务设置」，确认后端地址和模型配置。服务设置按任务保存。首次切换时可以沿用原有设置，之后可分别修改。
3. 若服务器已有项目，先导出本地 JSON 作为备份，再点「载入后端项目」。核对项目名、页数和标注，再开启自动同步并保存设置。已有远端内容会被本次项目整体替换。
4. SQLite 中每项任务有一个独立的当前项目。同一任务有多人或多个标签页同时写入时，最后一次保存生效。需要保留多个版本时，请按日期分别导出 JSON。

浏览器使用 `grounding-studio-v1` 数据库中的 `projects` 对象仓库。两个项目使用各自的 `task` 值作为键。后端使用 `projects` 表，行键同样是 `task`。本地和远端都保留旧键 `current`。

## 从旧版迁移

先备份旧项目。旧版后端仍可通过以下只读命令取出原项目。请给输出文件选择一个未使用的名称。

```bash
curl --fail --show-error http://127.0.0.1:8174/api/project --output legacy-project.json
```

| 旧项目内容 | 操作与结果 |
| --- | --- |
| 只有指代图元和 Query | 在指代工作台导入。保留图片、图元、关联、描述、成本和原完成状态 |
| `questionProjection` 为 `true` | 在框题工作台导入。读取原始 `questionDocument`，去掉旧编辑器生成的兼容投影 |
| 同时有真实指代标注与 `questionDocument` | 在两个工作台各导入一次。各保留一份原图和对应的标注。旧汇总成本只随指代项目保留，避免重复统计 |
| 已有明确的 `task` | 在匹配的工作台导入。跨任务导入会提示切换，保留当前项目 |

旧浏览器项目在对应的新任务键尚无数据时自动读取。打开就绪后可先核对并导出独立 JSON，再开始编辑。应用不会删除旧记录。新接口没有项目时会返回 `404`，从旧服务器迁移需要用上面的备份导入。需要回退时，可用旧版客户端载入旧项目或迁移前的备份。新工作台修改不会同步回旧记录。

## 交付验收

- 在两个工作台分别导入不同图片。给其中一个项目改名并撤销，检查另一项目的图片数与名称保持不变。
- 切换后刷新两个入口。核对画布、右侧检查器、题框或图元数量以及完成状态。
- 两个任务分别同步一次并重新载入。用相反任务的 JSON 测试导入，确认系统拒绝错误文件。
- 指代 ZIP 应有 `annotations.json`，勾选掩码时应有 `masks/`。框题 ZIP 应有 `questions.json`，检查跨页片段与公共材料关系。两者都有 `project.json`。

## 常见问题

| 现象 | 排查方法 |
| --- | --- |
| 换了端口后项目看起来消失 | 回到原协议、主机和端口。先导出项目，再到新站点导入 |
| 提示仅本地保存 | 检查后端健康接口、地址和跨域配置。确认后端版本支持 `/api/projects/{task}` |
| 本地保存失败 | 先导出项目 JSON，再检查浏览器空间、隐私模式与站点存储权限 |
| 框题 ZIP 导出失败 | 检查是否已创建题框文档、后端是否可达，再执行「校验全文」。可随时保存 JSON 草稿 |
