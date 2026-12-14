---
name: auto-label
description: 仅用于通用/实验/图文场景的 10 类显式 Query（点、线、文本、面级指代、内部细粒度部件、拒识）多粒度标注与像素掩码导出；由当前 Agent 直接看图、文本分割验收、Python 视觉精修与防遮挡叠图自检完成（多页试卷/教辅题目框选请改用 $question-det）。
---

# 当前 Agent 主导的多粒度指代精标（`$auto-label`）

## 任务路由边界（必读）

- **使用 `$auto-label` 的场景**：自然图像、理化生实验器材、电路图、工业/医疗/UI 图表中的**目标定位、部件细分、点/线/文本指代、一物多表、二值掩码（masks）与 RefDet/RefSeg 数据集导出**。
- **严禁使用 `$auto-label` 的场景**：如果用户的任务是**试卷、练习册、作业本、教辅页面的题目框选、小题拆分、分离配图、公共题干、手写解答拆类或跨页衔接**，**立即切换到 `$question-det` 技能**，不要用 `$auto-label` 勉强框题，也不要混用两套脚本或 `project.json` 结构。

你就是本流程的主模型：直接看图、描述内容、规划 Query、决定几何与工具、查看结果并修正。Python 入口只执行你提交的一次工具操作，不替你生成语义或循环推理。使用本技能目录的 `scripts/run.py` 的绝对路径调用工具；不要调用项目的 `harness.py` / `batch_label.py` CLI、RefDet 推理接口或自动标注 API 来代替当前任务。

## 准备

1. 确定图片、输出目录、启用的 Query 类型和已有会话。用 `--project-root` 或 `GROUNDING_STUDIO_ROOT` 指向 Grounding Studio 项目；源码工作区可自动发现。安装缓存中只有插件，不能假设其父目录有后端。
2. 阅读 [workflow.md](references/workflow.md) 的类别、坐标和完成规则；调用参数见 [commands.md](references/commands.md)。选择 Python 图像处理时再读 [vision-python.md](references/vision-python.md)，注意裁剪坐标、孔洞与输出限制。
3. `check` 检查本地依赖并**自动读取本地 `.env` 中的文本分割服务参数**（`SEGMENT_IMAGE_URL` / `SGLANG_URL` / `SGLANG_TIMEOUT`，仅返回是否已配置与安全地址，绝不泄露密钥，也不读取 `REFDET_*` 或 SAM 配置）。主模型来自当前会话，不需要 `REFDET_BASE_URL`、`REFDET_API_KEY` 或 `--model`。本插件**仅封装文本分割（`run_segment_image`），不含 SAM (`run_sam2`)**。
4. 每张图片用 `init` 建立独立会话。打开返回的原图路径，用当前环境的看图工具（如 `view_image`）实际查看图片；不要仅根据文件名推测内容。已有会话先 `review` 再继续；不要覆盖原会话。

## 逐步执行

通过 `tool <会话目录> --name <工具名> --args-file <JSON文件>` 提交你自己决定的参数。JSON 文件可用现有文件工具写入；相对路径按调用目录解析。

同一会话的工具调用必须串行，等待上一次写入完成再执行下一次；会话文件采用读取后写回的方式，不支持同一会话的并发修改。

1. `save_description`：你根据所见内容写入摘要、宏观关键对象（`key_objects`）、**物体内部细粒度关键子件（`fine_grained_parts`，如接线柱、正负极、表盘、指针、刀片、玻璃泡、按钮、拉手、灯芯等）**、标号与空间关系。
2. `plan_queries`：**双层多粒度分层规划 + 一物多表**——严禁只停留在宏观整物层级遗漏物体内部细小关键件！
   - **宏观核心主体**（3–6 个）：用自然多样的表述覆盖同类集合及每个核心主体的 2–4 条不同维度表达（避免每条生硬重复长模板词）；
   - **物体内部细粒度关键子件（主动下钻）**：逐一排查每个主体内部具有连接、交互、读数、开关或结构意义的细小部件（如电路图中的**接线柱** `-`/`0.6`/`3`/左右接线柱、电池正负极、表盘、指针、开关刀片、玻璃泡等），既做**细粒度同类集合召回**（如 `图中的所有接线柱`、`电流表的接线柱`），也对重点子件做**多维度单指代一物多表**（如 `电流表的0.6接线柱` + `电流表从左数第二个接线柱` + `电流表表盘正下方的中间接线柱`）；
   - 默认总上限 `36`（允许 `1..80`），覆盖 **10 类显式 Query（点 / 线 / 文本 / 面级指代 / 拒识）**：图中需召回文字/标号区域本身时使用独立的 `text`（文本）类别；点、线和拒识在启用且适用时补充。
3. **自主决定处理方法（文本分割先验验收 + Python 视觉工作台）**：
   - **文本分割（`run_segment_image`，自动读本地 `.env` 或走 FastAPI `--via-api`，不含 SAM）**：若 `check` 报告 `text_segmentation_configured=true`，对需要精细轮廓的目标可先调用 `run_segment_image(text=目标描述)`；工具会自动生成叠加预览图并返回 `visual_path`。**务必打开 `visual_path` 肉眼验收**：
     - **效果好**（轮廓贴合、无粘连、未误含文字标号）→ **直接保留**，将对应 `geometry_ref` 写入 `upsert_annotation`（并配合 `also_query_ids` 一次绑定多维表达）；
     - **效果不好**（偏位、漏切、粘连、多切或漏掉细小内部部件）→ **不要勉强采用**，改为调整 `text` / `mask_threshold` / `polygon_epsilon` 重试，或改用 `run_python`（读取 `geometries[ref]` 精修或自写像素/阈值代码）或手动 `vlm_polygon` / `bbox_direct` 修改！
   - **豆包一次性 Grounding（`run_doubao_grounding`，调用主 FastAPI `/api/services/doubao-grounding`）**：当主 FastAPI 服务已启动时，可按需调用 `run_doubao_grounding` 对一组 Query 或整图做一次快速定位并生成叠加预览图（`visual_path`），同样遵循「看图验收 → 准确则保留 `geometry_ref`，偏位则用 `run_python` / `run_segment_image` / 手动几何修正」。
   - **局部像素工具**。小部件和低对比边界先用 `inspect_region` 放大、增强并加原图网格。颜色或明暗可分时用 `extract_region` 提取候选，用 `seed` 排除相邻同色物。掩码有小缝或噪点时用 `refine_mask` 生成新候选。逐张打开 `visual_paths`，对照原图检查截断、误选和内部孔洞后再绑定 `geometry_ref`。参数见 `references/commands.md`。
   - **Python 视觉工作台（`run_python`）** 在子进程隔离沙箱中执行，可用于自定义像素分析和测量。简单裁切可用 `crop_zoom`。
   - **批量绑定**：对目标集合完全相同的已规划表达，优先在 `upsert_annotation` 中用 `also_query_ids` 一次绑定；只选来源中的一个实例时用 `reuse_query_id` + `target_index`。拒识显式提交 `targets: []`。
4. `render_and_verify`：读取确定性诊断（覆盖越界顶点、自交多边形、孔洞拓扑、部件尺寸/包含、文字 vs 实体混淆、空间方位反向、拒识自相矛盾、高对比度文字空框等）并打开防遮挡标签叠加图；当目标较密集（≥10）时同时打开返回的**分层对比图**（左宏观 / 右细粒度+文本+点线）逐项核查。结合 `review` 的 `richness` 核查；发现问题立即修正并重新渲染。
5. 只有实际查看最新叠加图（及分层对比图）且确认无待修问题后，调用 `confirm_visual_review`，提交该次返回的 `preview_revision` 与具体检查结论（可选 `checked_items` 清单）。禁止未看图就确认。
6. `finish`：要求描述、规划、所有 Query 的显式标注、无确定性错误、最新预览与对应确认均齐备。标注或规划修改会让旧确认失效，需要重新渲染和检查。
7. `review` 复核后，用 `export` / `merge` 生成 `project.json`、`annotations.json`、原分辨率二值 PNG masks、描述和 `*-refseg.zip` 数据包；完整会话可显式用 `--status done` 标记终稿。平台导入使用 `project.json`，ZIP 用于数据集交付。仅当用户要求推送到指定后端时调用 `upload`。

## 关键约定

- 10 类显式 Query：`point`（点）、`line`（线）、`text`（文本，与点/线/面同级，专门召回文字/标号区域本身，如 `文本"A"`、`电流表的文本"0.6"`）、面级区域指代（`basic_category`、`text_ref`、`state`、`spatial`、`ordinal`、`part`）及 `no_target`（拒识）。**`text_ref` 指代物理实体或内部子件本身，严禁只框字符；召回文字区域本身必须使用独立的 `text` 类别**。
- 工具坐标为原图 `0–1000` 归一化显式 `{x,y}` / `{xmin,ymin,xmax,ymax}`；Python 几何代码内部与导出 Studio 图元为原图像素。裁剪只用于观察。
- 工具报错时检查原因并修正，保留已有进度；无法完成时用显式 `--allow-partial` 导出并说明缺口，不把部分结果说成完成。
- 脚本无法读取当前 Agent 的精确 Token 或人民币费用，不能填造零费用。

## 交付

给出数据集 ZIP、项目、标注、masks 和描述的路径，说明图片/Query 覆盖、共享图元、修正与待复核项。单图导出目录含 `trace.json` 和当前 `preview.jpg`；合并目录含 `review.json`，逐图轨迹与预览保留在原会话。ZIP 包含数据集文件，不包含会话轨迹和预览。
