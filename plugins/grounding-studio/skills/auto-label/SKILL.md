---
name: auto-label
description: 由当前 Codex Agent 直接看图、精选核心元素、规划多种 Query 表达并一次绑定共享图元，使用 Python 视觉工具完成 RefDet / RefSeg 标注、自检及 masks/ZIP 导出。适用于单图、目录和会话续作；区分借文字定位实体与文字区域召回，可选辅助分割。
---

# 当前 Agent 主导的自动标注

你就是本流程的主模型：直接看图、描述内容、规划 Query、决定几何与工具、查看结果并修正。Python 入口只执行你提交的一次工具操作，不替你生成语义或循环推理。使用本技能目录的 `scripts/run.py` 的绝对路径调用工具；不要调用项目的 `harness.py` / `batch_label.py` CLI、RefDet 推理接口或自动标注 API 来代替当前任务。

## 准备

1. 确定图片、输出目录、启用的 Query 类型和已有会话。用 `--project-root` 或 `GROUNDING_STUDIO_ROOT` 指向 Grounding Studio 项目；源码工作区可自动发现。安装缓存中只有插件，不能假设其父目录有后端。
2. 阅读 [workflow.md](references/workflow.md) 的类别、坐标和完成规则；调用参数见 [commands.md](references/commands.md)。选择 Python 图像处理时再读 [vision-python.md](references/vision-python.md)，注意裁剪坐标、孔洞与输出限制。
3. `check` 检查本地依赖。主模型来自当前会话，不需要 `REFDET_BASE_URL`、`REFDET_API_KEY`、`--model` 或按图片另设大模型预算。只有选择辅助分割工具时才读取对应服务配置。
4. 每张图片用 `init` 建立独立会话。打开返回的原图路径，用当前环境的看图工具（如 `view_image`）实际查看图片；不要仅根据文件名推测内容。已有会话先 `review` 再继续；不要覆盖原会话。

## 逐步执行

通过 `tool <会话目录> --name <工具名> --args-file <JSON文件>` 提交你自己决定的参数。JSON 文件可用现有文件工具写入；相对路径按调用目录解析。

同一会话的工具调用必须串行，等待上一次写入完成再执行下一次；会话文件采用读取后写回的方式，不支持同一会话的并发修改。

1. `save_description`：你根据所见内容写入摘要、对象、标号与空间关系。
2. `plan_queries`：先精选少量核心元素，再为每个元素写多种表述，避免不断拆出仅有一条表达的碎元素。常规复杂场景参考 3–7 个核心物体/部件、每个 3–6 条有图像依据的类别、方位、序数、状态或标号表达；默认总上限 24。这些数量是规划参考，遵守用户范围与上限；点、线、部件和拒识只在启用且适用时补充。
3. **自主决定处理方法**：可灵活编写 `run_python` 操作内存原图，裁图、增强、测量或批量生成几何，再逐张打开 `visual_paths` 检查；也可选快捷裁剪或辅助分割。对目标集合完全相同的已规划表达，优先在 `upsert_annotation` 中用 `also_query_ids` 一次绑定；只选来源中的一个实例时用 `reuse_query_id` + `target_index`。批量绑定会整体覆盖相关 Query 的目标集合，几何类型须一致。绑定是快照，修正时再次带上全部受影响的 Query。拒识显式提交 `targets: []`。
4. `render_and_verify`：读取诊断并打开叠加图，检查偏位、漏标、部件、孔洞、文本指代边界和多表达覆盖。结合 `review` 的表达/图元统计、Query 映射核查；共享轮廓在当前渲染器中可能重叠，图上单个可见标签不能证明全部表达正确。发现问题就修正或补充，再渲染并看图。
5. 只有实际查看最新叠加图且确认无待修问题后，调用 `confirm_visual_review`，提交该次返回的 `preview_revision` 与具体检查结论。这个记录是你的确认，不是脚本自动识别图像；禁止未看图就确认。
6. `finish`：要求描述、规划、所有 Query 的显式标注、无确定性错误、最新预览与对应确认均齐备。标注或规划修改会让旧确认失效，需要重新渲染和检查。
7. `review` 复核后，用 `export` / `merge` 生成 `project.json`、`annotations.json`、原分辨率二值 PNG masks、描述和 `*-refseg.zip` 数据包；完整会话可显式用 `--status done` 标记终稿。平台导入使用 `project.json`，ZIP 用于数据集交付。仅当用户要求推送到指定后端时调用 `upload`；`--merge-remote` 保留其他图像并替换同 ID 图像，省略则替换整个远端项目。

这些步骤是当前会话中的工具交互。不要通过其他语言模型、无头 Codex 子进程或后端 Agent 循环代做图像理解和自检。SAM2 等只提供辅助几何，Query 解释、工具选择和最终判断仍由你完成。

## 关键约定

- 类型仅为 `point,line,basic_category,text_ref,state,spatial,ordinal,part,no_target`：**`text_ref`（如「小车A」）指代的是实体对象本身（A仅用于定位具体小车，严禁只框字符A），只有显式加了 `文本"xxx"`（归入 `basic_category`）时才召回文字本身**；`part` 只选部件；`no_target` 为确实不存在的合理目标，服务失败不能当拒识。
- 工具坐标为原图 `0–1000` 归一化显式 `{x,y}` / `{xmin,ymin,xmax,ymax}`；Python 几何代码内部与导出 Studio 图元为原图像素。裁剪只用于观察。
- 工具报错时检查原因并修正，保留已有进度；遵守用户给定范围和尝试限制。无法完成时用显式 `--allow-partial` 导出并说明缺口，不把部分结果说成完成。
- 脚本无法读取当前 Agent 的精确 Token 或人民币费用，不能填造零费用。若用户问成本，说明计费来自当前会话和实际使用的辅助服务，工具没有精确账单。

## 交付

给出数据集 ZIP、项目、标注、masks 和描述的路径，说明图片/Query 覆盖、共享图元、修正与待复核项。单图导出目录含 `trace.json` 和当前 `preview.jpg`；合并目录含 `review.json`，逐图轨迹与预览保留在原会话。ZIP 包含数据集文件，不包含会话轨迹和预览。只要求规范、检查或本地导出时，执行相应动作。
