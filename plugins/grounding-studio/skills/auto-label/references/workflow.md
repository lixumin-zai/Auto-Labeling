# 当前 Agent 标注流程规范

主模型是加载此技能的当前 Codex Agent。图像理解、描述、Query 生成、定位决策和看图自检由当前 Agent 完成；本地 Python 只保存状态、执行几何计算、调用可选分割服务、渲染、校验和导出。

## 执行边界

本地工具复用 Grounding Studio 后端的确定性工具实现，不调用 `AutoLabelHarness.arun/from_env`、`RefDetAgent` 或聊天补全 API。项目 Web 自动标注及 `npm run harness / batch-label` 是另一个执行模式，不属于此插件入口。

可选 `run_sam2` / `run_segment_image` 使用已配置的辅助分割模型；其结果由当前 Agent 选择和检查。它们没有固定先后顺序，也不承担 Query 规划或语义自检。主模型不需要 REFDET 网关、API key、模型 ID、额外轮次循环或按图推理预算。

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
| `save_description` | 写摘要、关键对象、文本标号、关系 | 保存结构化描述与纯文本 |
| `plan_queries` | 选适用类型、文本和稳定 `query_id` | 按启用类别和数量上限登记 |
| `crop_zoom` | 选局部并查看返回图 | 裁剪放大，返回本地文件路径 |
| `run_python` | 写规则几何代码 | 在现有 AST 几何沙箱执行，结果赋给 `result` |
| `run_sam2` | 提供框或服务支持的点提示 | 调用辅助分割服务，保存几何引用 |
| `run_segment_image` | 提供目标描述并从结果中选择实例 | 调用文本分割，保留多个轮廓和孔洞 |
| `upsert_annotation` | 提供目标几何；重复 ID 表示修正 | 写入或覆盖 Query 标注 |
| `render_and_verify` | 读取诊断并实际查看叠加图 | 规则校验，输出预览路径和 `preview_revision` |
| `confirm_visual_review` | 看过最新图后写具体检查结论 | 校验 revision 并记录确认，不能代替看图 |
| `finish` | 确认可以交付 | 检查所有条件，不满足则拒绝完成 |
| `review / export / merge` | 核对覆盖范围并交付 | 复核状态、导出或合并项目 |

普通工具不能修改已经完成的会话。需要重新标注时创建新会话，避免把已确认产物与后续修改混在一起。

## 9 类 Query

| key | 几何 | 标注要求 |
| --- | --- | --- |
| `point` | point | 明确顶点、交点、中心点或标注点 |
| `line` | line | 至少 2 个有序点；`segment/line/path` 表示线段、直线和路径 |
| `basic_category` | region | 覆盖该类所有匹配实例，文本可用最小包围区域 |
| `text_ref` | region | 文字/编号对应的对象，如“小球 A”，不能默认只框字符 A |
| `state` | region | 满足指定动作、物理状态或受力状态的对象 |
| `spatial` | region | 含明确参照物与相对方位，目标满足该关系 |
| `ordinal` | region | 按空间顺序或同类比较明确定位目标 |
| `part` | region | 仅部件，不包含整件物体 |
| `no_target` | none | 图中确实不存在的合理目标；显式 `targets: []`，导出 `elementIds: []` |

不使用已废弃的“外观属性”“功能与常识推理”类别。不强凑图中不适用的类别；启用拒识时可构造合理负例。分割报错、超时或无法识别不能转换成 `no_target`。

## 坐标与 Mask

| 场合 | 坐标约定 |
| --- | --- |
| 插件工具 JSON | 原图 `0–1000` 归一化 `{x,y}` / `{xmin,ymin,xmax,ymax}` |
| `run_python` 代码内部 | 原图像素 `(x,y)`，注入 `width/height` 和像素 `bbox` 元组 |
| Studio 输出 | 原图像素 `{x,y}` |

`x_px = x_norm × width / 1000`，`y_px = y_norm × height / 1000`。x 从左向右，y 从上向下。框必须满足 `0 ≤ xmin < xmax ≤ 1000` 和 y 对应条件；裁剪观察后仍提交原图坐标。旧 RefDet 基线数组 `[y,x]` 不用于此插件的直接几何入参。

辅助分割结果保留多个外轮廓和孔洞；最终 Studio 区域按 `add/subtract` 表达，不只取首个轮廓。区域有效面积默认至少 `16px²`，点在图内，线至少 2 点。`part` 占全图超过 75% 会提示 warning；即使没有 warning，也要由当前 Agent 检查是否误框整件。

## 完成条件

`finish` 要求：

1. 描述摘要非空，有有效 Query 规划。
2. 每条规划 Query 均显式写入标注，包含拒识条目；非拒识至少有一个有效目标。
3. 最终确定性规则检查无 error，不静默丢弃失败 Query；warnings 留给当前 Agent 结合图像判断。
4. 当前内容版本生成了叠加图，当前 Agent 对该 `preview_revision` 提交过非空看图检查结论。

修改描述、规划或标注后，旧预览和确认会失效，需要重新渲染并看图。只生成预览不能自动获得确认；工具记录不能证明 Agent 的感知正确，最终结论由实际看图的当前 Agent 承担。不要把确认步骤写进无人查看图像的批处理脚本。

`review` 返回当前版本是否完成及缺失项，退出码 `2` 表示需要继续处理。未完成会话默认不能作为完成结果导出；用户接受部分结果时，`export --allow-partial` 保留可用标注并明确披露缺口。合并时必须传入全部预期会话并核对数量，不能只合并成功项后宣称整批完整。

## 批量与恢复

当前 Agent 遍历用户给定的图片目录或清单，每张图创建独立会话并实际查看原图与自检图；用 `merge` 合并最终项目。脚本没有会替你做图像理解的 `single/batch` 推理命令。恢复任务先 `review` 已有会话，再继续未完成步骤；`init` 不覆盖现有会话。

遵守用户给出的图片范围、Query 上限与尝试限制；`max_queries` 的工具范围为 `1..60`。模型 Token 和费用属于当前 Codex 会话，脚本无法获取精确 usage，不编造预算、缓存命中率或零费用。辅助服务失败时保留进度，由当前 Agent 决定修正提示或改用直接几何。

## 产物与导出

`session.json` 保存状态，`trace.json` 保存当前 Agent 的工具事件；`description.txt`、`preview.jpg` 和 `project.json` 用于交付。图像记录包含 `description/elements/expressions`，状态为 `annotating`；费用字段在不可获取时省略。

`project.json` 为 Studio `version:1` 格式，Query 与元素多对多关联。导入后检查图元类型、无孤立图元、非拒识均有关联、孔洞与标号准确，再标记完成并从前端导出 RefSeg / RefDet ZIP 和 PNG masks。插件不会自动把项目写入线上服务。

维护时核对目标项目 `backend/harness.py` 中的工具实现、`backend/segmentation.py` 与 `frontend/src/model.ts`。当前桥接依赖这些本地接口；不能将旧版外部模型 Agent 的 trace 当作本插件当前会话的看图确认。
