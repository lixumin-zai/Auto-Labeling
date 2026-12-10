# 当前 Agent 标注流程规范

主模型是加载此技能的当前 Codex Agent。图像理解、描述、Query 生成、定位决策和看图自检由当前 Agent 完成；本地 Python 只保存状态、执行几何计算、调用可选分割服务、渲染、校验和导出。

## 执行边界

本地工具复用 Grounding Studio 后端的确定性工具实现，不调用 `AutoLabelHarness.arun/from_env`、`RefDetAgent` 或聊天补全 API。项目 Web 自动标注及 `npm run harness / batch-label` 是另一个执行模式，不属于此插件入口。

本插件仅封装**文本分割服务（`run_segment_image` → `/segment/image`，不含 SAM / `run_sam2`）**，自动读取项目本地 `.env` 中的 `SEGMENT_IMAGE_URL` / `SGLANG_URL` / `SGLANG_API_KEY` / `SGLANG_TIMEOUT`。每次调用会返回候选掩码的叠加预览图（`visual_path`），由当前 Agent 肉眼验收：**轮廓贴合准确则直接保留 `geometry_ref` 写入标注；若效果不好则调参重试，或改用 `run_python` / 手动几何修正**。主模型不需要 REFDET 网关、API key、模型 ID、额外轮次循环或按图推理预算。

## 状态流程

```text
当前 Agent 查看原图
    ↓
保存自己写的描述 + 规划 Query
    ↓
按需裁剪观察 / 几何计算 / 辅助分割 → 写入或覆盖标注
    ↓                                       ↑
规则校验 + 生成叠加图 → 当前 Agent 看图 → 发现问题
    ↓ 检查通过
确认最新预览 revision → finish → export
```

每次工具调用读写同一 `session.json`，几何引用、描述、规划、标注、修正计数与工具事件均持久化。会话的 `primary_model` 为 `current_agent`，事件注明操作者，不存储私有推理过程。

| 动作 | 当前 Agent 的职责 | 本地工具的职责 |
| --- | --- | --- |
| `init` | 选择图片、类别和输出目录，随后实际看图 | 载入并规范 EXIF 图像，建立会话，不生成标注 |
| `save_description` | 写摘要、宏观关键对象、**内部细粒度子件（`fine_grained_parts`）**、标号与关系 | 保存结构化描述与纯文本 |
| `plan_queries` | **双层多粒度规划**：宏观核心主体 + 物体内部细粒度关键子件（集合召回 + 重点子件一物多表） | 按启用类别和总数上限登记 |
| `crop_zoom` | 可选快捷局部裁切 | 裁剪放大，返回本地文件路径（需要坐标尺/图像增强时优先用 `run_python`） |
| `run_python` | **自主编写 Python 视觉与几何代码**（处理原图像素、画坐标网格、对比度/阈值轮廓提取、测量排序、批量几何、调用 `show_image()`） | 在项目视觉执行器中运行，返回 `stdout`、`visual_paths` 与 `geometry_ref`/`geometry_refs` |
| `run_segment_image` | 按目标类别/描述调用本地 `.env` 文本分割服务，**打开返回的 `visual_path` 验收质量：好则保留 `geometry_ref`，不好则调参重试或用 `run_python`/手动几何修正** | 自动读本地 `.env` 调 `/segment/image`，保存含孔洞多边形引用并生成叠加预览图 |
| `upsert_annotation` | 用 `also_query_ids` 一次绑定目标集合相同的表达；用 `reuse_query_id` 选择已有目标 | 整体写入/覆盖全部绑定 Query，失败时整体回滚，返回 `bound_query_ids` |
| `render_and_verify` | 读取诊断并实际查看叠加图 | 规则校验，输出预览路径和 `preview_revision` |
| `confirm_visual_review` | 看过最新图后写具体检查结论 | 校验 revision 并记录确认，不能代替看图 |
| `finish` | 确认可以交付 | 检查所有条件，不满足则拒绝完成 |
| `review / export / merge / upload` | 核对覆盖范围、导出平台终稿数据集或直传平台 | 复核状态、导出 `project.json`/`annotations.json`/`masks/`/`*-refseg.zip`，或 `PUT /api/project` 上传平台 |

普通工具不能修改已经完成的会话。需要重新标注时创建新会话，避免把已确认产物与后续修改混在一起。

## 10 类 Query（点 / 线 / 文本 / 面级指代 / 拒识）

| key | 几何 | 标注要求 |
| --- | --- | --- |
| `point` | point | 明确顶点、交点、中心点或标注点 |
| `line` | line | 至少 2 个有序点；`segment/line/path` 表示线段、直线和路径 |
| `text` | region | **与点、线、面同级的独立文本类别**：专门召回图中的文字、字符、数字、标号、公式区域本身（如 `文本"A"`、`电流表的文本"0.6"`、`文本"乙"`），仅框选文字最小紧致包围盒 |
| `basic_category` | region | 物体或内部同类细粒度子件的全量召回（如「电流表」「图中的所有接线柱」「电流表的接线柱」）；召回文字本身请用独立的 `text` 类别 |
| `text_ref` | region | **通过图中文字/标号/正负号定位的具体实体或内部子件本身**（如「小车A」标小车、「电流表的0.6接线柱」标接线柱实体，严禁只框字符 A 或 0.6） |
| `state` | region | 满足指定动作、通断/物理状态或受力状态的对象或内部部件 |
| `spatial` | region | 含明确参照物与相对方位（含母体内部相对方位，如「灯泡L₂底座左侧的接线柱」） |
| `ordinal` | region | 按空间顺序或同类比较明确定位宏观目标或内部有序子件（如「电流表从左数第二个接线柱」） |
| `part` | region | 物体内部或附着的细粒度功能子件/局部组件（如接线柱、正负极、表盘、指针、刀片、玻璃泡、按钮、拉手等），严禁包含母体整件 |
| `no_target` | none | 图中确实不存在的合理目标；显式 `targets: []`，导出 `elementIds: []` |

不使用已废弃的“外观属性”“功能与常识推理”类别。**核心原则是「双层多粒度（宏观主体 + 内部细粒度关键子件）× 一物多表」**：
- **宏观层**：精选 3–6 个核心主体，用自然多样的表述（避免僵硬重复同一套长词模板）覆盖同类集合及每件 2–4 条不同维度表达；
- **物体内部细粒度层（严禁遗漏）**：逐一向核心物体内部钻取关键连接件、交互件、读数件或子结构（如电路图中的**接线柱** `-`/`0.6`/`3`/左右接线柱、电池正负极、表盘、指针、刀片、玻璃泡；机械/实验图中的灯芯、液面、刻度、轮子、支点；UI/自然图中的按钮、拉手、旋钮等），兼顾**细粒度同类集合召回**（如 `图中的所有接线柱`、`电流表的接线柱`）与**重点细粒度单件的一物多表**（`part` + `text_ref` + `spatial` + `ordinal`）。
- 用 `also_query_ids` / `reuse_query_id` / 同一 `geometry_ref` 绑定共享几何，点、线和拒识在已启用且适用时补充。分割报错或无法识别不能转换成 `no_target`。

默认上限 `36`（允许 `1..80`）为规划上限与参考，丰富度与细粒度诊断均为非阻断 warning，不强制凑满上限或所有类型。`also_query_ids` 和 `reuse_query_id` 均保存提交时的目标快照；之后仅修正来源不会传播到其他表达。修正时重新提交受影响的全部 ID。批量绑定要求几何类型相同且语义对应同一个**完整目标集合**，不能把全部同类实例绑定给一个单实例表达；完整语义与视觉代码限制见 [vision-python.md](vision-python.md)。

## 坐标与 Mask

| 场合 | 坐标约定 |
| --- | --- |
| 插件工具 JSON | 原图 `0–1000` 归一化 `{x,y}` / `{xmin,ymin,xmax,ymax}` |
| `run_python` 代码内部 | 原图像素 `(x,y)`，注入 `width/height` 和像素 `bbox` 元组 |
| Studio 输出 | 原图像素 `{x,y}` |

`x_px = x_norm × width / 1000`，`y_px = y_norm × height / 1000`。x 从左向右，y 从上向下。框必须满足 `0 ≤ xmin < xmax ≤ 1000` 和 y 对应条件；裁剪观察后仍提交原图坐标。旧 RefDet 基线数组 `[y,x]` 不用于此插件的直接几何入参。

辅助分割结果保留多个外轮廓和孔洞；最终 Studio 区域按 `add/subtract` 表达，不只取首个轮廓。区域有效面积默认至少 `16px²`，点在图内，线至少 2 点。`part` 占全图超过 75% 会提示 warning；即使没有 warning，也要由当前 Agent 检查是否误框整件。

Python `mask_to_polygons()` 与辅助分割不同：它仅返回外轮廓，忽略孔洞。带孔区域需提供显式 `holes`；裁剪 mask 需先恢复原图坐标，不能直接将缩放局部图当作原图 mask。

## 完成条件

`finish` 要求：

1. 描述摘要非空，有有效 Query 规划。
2. 每条规划 Query 均显式写入标注，包含拒识条目；非拒识至少有一个有效目标。
3. 最终确定性规则检查无 error，不静默丢弃失败 Query；warnings 留给当前 Agent 结合图像判断。
4. 当前内容版本生成了叠加图，当前 Agent 对该 `preview_revision` 提交过非空看图检查结论。

修改描述、规划或标注后，旧预览和确认会失效，需要重新渲染并看图。只生成预览不能自动获得确认；工具记录不能证明 Agent 的感知正确，最终结论由实际看图的当前 Agent 承担。不要把确认步骤写进无人查看图像的批处理脚本。

`review.richness` 报告去重图元数、正向表达数、共享图元数、每图元表达关联数，以及 **`nested_child_count`、`part_query_count`、`text_query_count`**。`LOW_EXPRESSIONS_PER_ELEMENT` 提醒已有图元的表达偏少，`LOW_FINE_GRAINED_COVERAGE` 提醒标注仅停留在宏观整物层级、可能遗漏物体内部的关键细粒度子件，`TEXT_REF_MISUSED_FOR_LITERAL_TEXT` / `TEXT_IN_BASIC_CATEGORY` 提醒文字区域 Query 应归入独立的 `text`（文本）类别；均不阻断结束，也不能证明目标几何正确。叠加渲染会将较小的内部细粒度区域绘制在宏观母体上层，便于肉眼核对嵌套部件。

`review` 返回当前版本是否完成及缺失项，退出码 `2` 表示需要继续处理。未完成会话默认不能作为完成结果导出；用户接受部分结果时，`export --allow-partial` 保留可用标注并明确披露缺口，状态保持 `annotating`，不能再用 `--status done`。合并和会话上传遵守相同规则；合并时核对全部预期图片。

## 批量与恢复

当前 Agent 遍历用户给定的图片目录或清单，每张图创建独立会话并实际查看原图与自检图；用 `merge` 合并最终项目。脚本没有会替你做图像理解的 `single/batch` 推理命令。恢复任务先 `review` 已有会话，再继续未完成步骤；`init` 不覆盖现有会话。

遵守用户给出的图片范围、Query 上限与尝试限制；`max_queries` 的工具范围为 `1..80`（默认 `36`）。模型 Token 和费用属于当前 Codex 会话，脚本无法获取精确 usage，不编造预算、缓存命中率或零费用。辅助服务失败时保留进度，由当前 Agent 决定修正提示或改用直接几何。

## 产物与平台上传导出

`session.json` 保存状态，`trace.json` 保存当前 Agent 的工具事件；`export` 与 `merge` 默认一键输出**可直接上传平台的最终数据集**：

- **`<项目名>-refseg.zip`**：RefSeg / RefDet 数据集归档，内置 `project.json`、`annotations.json`、masks、描述和 `README.txt`，使用与前端数据集导出相同的结构。原分辨率二值 masks 由后端渲染，不承诺与浏览器抗锯齿像素逐点相同。
- **`project.json`**：Studio `version:1` 便携项目（含嵌入原图、多对多关联与描述），可直接通过前端「导入」按钮上传，或运行 `upload --api-url http://127.0.0.1:8174/api [--merge-remote]` 推送到平台后端 `PUT /api/project`。
- **`annotations.json` + `masks/` + `descriptions/`**：解包后的标准标注文件、原分辨率二值 PNG mask（`add`/`subtract` 孔洞完整渲染）与图像描述纯文本。
- **`--status done`**：默认保留 `annotating` 以便复核，确认终稿可直接传 `--status done`。

平台界面导入使用 `project.json`，ZIP 用于数据集交付。单图目录额外保留工具轨迹与当前叠加图，合并目录保存 `review.json`，逐图轨迹/预览仍在原会话；ZIP 不包含这些审查文件。重复导出时以本次返回的 ZIP 和 `annotations.json` 引用为准，目录中可能存在旧导出遗留的未引用文件。

仅在用户明确要求推送时执行 `upload`。输入可为会话、项目文件或导出目录；默认保留项目文件状态，会话则默认 `annotating`，显式 `--status` 覆盖传入图像。`--merge-remote` 保留其他远端图像并替换同 ID 图像，省略则替换整个远端项目。直接上传项目文件只能验证结构，不能重新证明原会话的视觉检查。

维护时核对目标项目 `backend/harness.py` 中的工具实现、`backend/segmentation.py` 与 `frontend/src/model.ts`。当前桥接依赖这些本地接口；不能将旧版外部模型 Agent 的 trace 当作本插件当前会话的看图确认。
