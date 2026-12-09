---
name: auto-label
description: 由当前 Codex Agent 直接执行图像描述、Query 规划、RefDet / RefSeg 标注、看图自检和导出，使用持久化本地工具保存与修改几何，按需使用 SAM2 等辅助分割。适用于单图、图片目录和已有标注会话续作；当前 Agent 是主模型，不另行启动大模型代理。
---

# 当前 Agent 主导的自动标注

你就是本流程的主模型：直接看图、描述内容、规划 Query、决定几何与工具、查看结果并修正。Python 入口只执行你提交的一次工具操作，不替你生成语义或循环推理。使用本技能目录的 `scripts/run.py` 的绝对路径调用工具；不要调用项目的 `harness.py` / `batch_label.py` CLI、RefDet 推理接口或自动标注 API 来代替当前任务。

## 准备

1. 确定图片、输出目录、启用的 Query 类型和已有会话。用 `--project-root` 或 `GROUNDING_STUDIO_ROOT` 指向 Grounding Studio 项目；源码工作区可自动发现。安装缓存中只有插件，不能假设其父目录有后端。
2. 阅读 [workflow.md](references/workflow.md) 的类别、坐标和完成规则；调用参数与工具 JSON 示例见 [commands.md](references/commands.md)。
3. `check` 检查本地依赖。主模型来自当前会话，不需要 `REFDET_BASE_URL`、`REFDET_API_KEY`、`--model` 或按图片另设大模型预算。只有选择辅助分割工具时才读取对应服务配置。
4. 每张图片用 `init` 建立独立会话。打开返回的原图路径，用当前环境的看图工具（如 `view_image`）实际查看图片；不要仅根据文件名推测内容。已有会话先 `review` 再继续；不要覆盖原会话。

## 逐步执行

通过 `tool <会话目录> --name <工具名> --args-file <JSON文件>` 提交你自己决定的参数。JSON 文件可用现有文件工具写入；相对路径按调用目录解析。

同一会话的工具调用必须串行，等待上一次写入完成再执行下一次；会话文件采用读取后写回的方式，不支持同一会话的并发修改。

1. `save_description`：你根据所见内容写入摘要、对象、标号与空间关系。
2. `plan_queries`：你生成适用的 Query、类别和稳定 ID。只使用启用的 9 类；避免强凑无依据的关系。
3. 按需 `crop_zoom` 放大并打开局部图，`run_python` 生成规则几何，或使用 `run_sam2` / `run_segment_image` 辅助分割。选择合适实例，使用返回的 `geometry_ref` 或直接坐标提交 `upsert_annotation`。拒识也要显式提交 `targets: []`。
4. `render_and_verify`：读取诊断并打开返回的叠加图，逐条检查 Query 的偏位、漏标、部件范围、孔洞和拒识。发现问题就修正标注，再渲染并看图。
5. 只有实际查看最新叠加图且确认无待修问题后，调用 `confirm_visual_review`，提交该次返回的 `preview_revision` 与具体检查结论。这个记录是你的确认，不是脚本自动识别图像；禁止未看图就确认。
6. `finish`：要求描述、规划、所有 Query 的显式标注、无确定性错误、最新预览与对应确认均齐备。标注或规划修改会让旧确认失效，需要重新渲染和检查。
7. `export` 保存可导入 Studio 的项目、描述、轨迹和预览。`review` 复核完成状态；目录任务由你逐图执行同一流程，最后用 `merge` 合并所有预期会话，报告遗漏。

这些步骤是当前会话中的工具交互。不要通过其他语言模型、无头 Codex 子进程或后端 Agent 循环代做图像理解和自检。SAM2 等只提供辅助几何，Query 解释、工具选择和最终判断仍由你完成。

## 关键约定

- 类型仅为 `point,line,basic_category,text_ref,state,spatial,ordinal,part,no_target`；`part` 只选部件，`no_target` 为确实不存在的合理目标。服务失败不能当拒识。
- 工具坐标为原图 `0–1000` 归一化显式 `{x,y}` / `{xmin,ymin,xmax,ymax}`；Python 几何代码内部与导出 Studio 图元为原图像素。裁剪只用于观察。
- 工具报错时检查原因并修正，保留已有进度；遵守用户给定范围和尝试限制。无法完成时用显式 `--allow-partial` 导出并说明缺口，不把部分结果说成完成。
- 脚本无法读取当前 Agent 的精确 Token 或人民币费用，不能填造零费用。若用户问成本，说明计费来自当前会话和实际使用的辅助服务，工具没有精确账单。

## 交付

给出项目 JSON、描述、轨迹、叠加预览的路径，说明图片/Query 覆盖、修正和待复核项。自动项目状态为 `annotating`，在 Studio 人工复核后标记完成并导出训练 ZIP。只要求制定规范或检查会话时，执行相应本地动作，不自行开始标注。
