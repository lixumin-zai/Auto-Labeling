# 多页题目框选自动标注规范与流水线（Question Detection v1.0）

[项目首页](../README.md) · [项目管理与迁移](projects.md) · [接口协议](api-protocol.md) · [指代标注](grounding.md)

打开 [试卷框题工作台](http://localhost:5174/#/question-det)。每个项目保存一份有序试卷，题目可以跨页、跨栏，也可以关联公共材料。交付时以整份文档为单位核对区域和关系。

## 第一次框题

1. 在示例练习卷上按 `2` 绘制第一题，按 `Enter` 闭合。用 `1` 选中题框，拖动顶点调整边界。按住 `Shift` 加点，按住 `Alt` 删点。
2. 启动后端后，在右侧检查器核对题号、区域类别和完整性。要体验自动结果，打开「自动框题」，载入六页仿真并查看总览和细粒度拼图。仿真无需模型密钥。
3. 处理真实试卷时，按阅读顺序排列页图。检查第一道题是否缺头、最后一道题是否缺尾，以及缺页两侧是否存在错误续接。按整份试卷应用结果。
4. 先核对总览中的题目数量和顺序，再对照细粒度图检查片段、配图与公共材料。编辑后执行「校验全文」。保存项目草稿用 JSON，交付用校验通过的 ZIP。

---

## 目录导航

- [1. 核心设计原则](#1-核心设计原则)
- [2. 标注体系定义（13 类区域 × 8 类关系 × 7 类残缺）](#2-标注体系定义13-类区域--8-类关系--7-类残缺)
- [3. 几何规范、排号规则与排除白名单](#3-几何规范排号规则与排除白名单)
- [4. 全场景边界矩阵（8 大类 × 25 种细分场景）](#4-全场景边界矩阵8-大类--25-种细分场景)
- [5. 确定性校验规则清单](#5-确定性校验规则清单)
- [6. 数据结构与 Grounding Studio 兼容映射](#6-数据结构与-grounding-studio-兼容映射)
- [7. 五阶段闭环多页自动标注架构](#7-五阶段闭环多页自动标注架构)
- [8. 双视图拼图渲染与按题拼接裁切](#8-双视图拼图渲染与按题拼接裁切)
- [9. CLI、API、前端与 Codex Plugin 使用指南](#9-cliapi前端与-codex-plugin-使用指南)
- [10. 25 类全场景仿真与自动化验收](#10-25-类全场景仿真与自动化验收)

---

## 1. 核心设计原则

1. **多边形优先（Polygon-First）**：
   - 所有标注区域均以归一化 `0..1000`（`polygon_norm`）与原图像素（`polygon_px`）双坐标的多边形表示（最少 3 顶点；轴对齐矩形即 4 顶点多边形）。
   - 对倾斜拍摄、绕避版面插框的 **L 形绕排题干**、以及**绕过几何图的弯曲手写解答**，直接使用任意非凸多边形精确贴合，同时自动派生紧致外接框 `bbox_norm` / `bbox_px`。
2. **双字段标识体系（`q_label` + `bind_id`）**：
   - **`q_label`（非全局唯一展示编号）**：贴合卷面与单页直观阅读习惯，如 `Q1`、`Q2`、`Q2(1)`、`Q5-1`、`Q5-2`、`M1`、`H2`、`E1`、`E1-解`，允许在不同页或不同板块（如 `刷基础 1..7` → `刷提升 1..6`）重置。
   - **`bind_id`（全文档全局唯一绑定 ID）**：如 `bind_p0_q2`、`bind_p0_q2_1`、`bind_cp_q8`、`bind_cp_m2`、`bind_p0_hw2`；跨栏、分离配图、跨页碎片严格共享同一个 `bind_id`，并作为全文档 `relations[]` 关系图的唯一锚点。
   - **`parent_bind_id` 与 `root_bind_id`**：
     - `parent_bind_id` 表示直接父归属（如 `sub_question → question_stem`、`handwritten_answer → 具体题目/小题`、`printed_solution → example_question`、`figure → 题目/小题`）；
     - `root_bind_id` 指向顶层逻辑归属实体（`shared_*` 与 `printed_solution` 保持独立 `root_bind_id`，其余子题/手写沿父链继承至大题 `root_bind_id`），支持 $O(1)$ 同题配色与 Macro 洁净聚合。
3. **细粒度拆解 + 显式关系图**：
   - **大题下的小题拆成独立题目记录**：大题公共引导题干标为 `question_stem`，各小题 `(1)(2)(3)` 拆为 `sub_question`，通过 `sub_question_of` 保留父子归属。
   - **公共题干、共用图表与完形填空多框拆分 + 关系绑定**：阅读材料、案例材料、共用图表、完形短文拆分为独立多边形框（跨栏/跨页拆 `-1/-2`），各子题或完形小题通过 `uses_shared_stem` / `uses_shared_figure` 显式关联。
   - **手写解答独立拆类并绑定**：手写填空、括号选择、证明计算过程与辅助线作图拆出为 `handwritten_answer`，通过 `handwriting_of` 精准绑定至所答的大题或小题。
   - **例题与印刷解析独立拆类并绑定**：教辅例题标为 `example_question`，配套印刷解析/答案标为 `printed_solution`，通过 `solution_of` 关联。
4. **双视图输出（Macro 样例同款 + Fine 细粒度）**：
   - **Macro 总览图（`overview_grid.jpg`）**：按 `root_bind_id` 在洁净无冲突区域聚合，输出与实拍样例一致的多页拼接图（`Page i (WxH)` 顶栏、同题同色、右上角 `Q1` / `Q5-1` / `Q5-2` / `M1 [→Q6,Q7]` / `→P2` / `[残]` 胶囊标签）。
   - **Fine 细粒度图（`overview_fine_grid.jpg`）**：逐一绘制全部细粒度多边形、类别标签与同页关系连线，直观审查小题、配图、公共题干、手写解答与例题解析的拆分精度。

---

## 2. 标注体系定义（13 类区域 × 8 类关系 × 7 类残缺）

### 2.1 13 类细粒度区域类别（`RegionCategory`）

可通过 `GET /api/question-det/schema` 实时获取完整定义：

| `category` | 中文名称 | 短标签 | 分组 | 边框样式 | 语义说明与典型关联 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `question` | 独立题目 | `题` | `question` | 实线 | 无拆分子小题的完整单题正文/选项（或主块） |
| `question_stem` | 大题引导题干 | `题干` | `question` | 实线 | 包含多个小题 `(1)(2)(3)` 的大题公共引导题干与已知条件 |
| `sub_question` | 小题 | `小题` | `question` | 实线 | 大题下的 `(1)(2)(3)`、`①②③`，或完形/阅读独立小题（`sub_question_of` / `uses_shared_stem`） |
| `continuation` | 续接文本 | `续` | `question` | 实线 | 跨栏或跨页延续的正文/选项续段（`continuation_of` / `part_of`） |
| `options` | 独立选项区 | `选项` | `question` | 实线 | 与题干分离排版（跨栏/绕图）的 A/B/C/D 选项块 |
| `figure` | 独立/分离配图 | `图` | `auxiliary` | 实线 | 题目配图（尤其并排共用图带、跨栏分离图及含图题 `(第X题图)` 的独立图，`figure_of`） |
| `table` | 独立/分离表格 | `表` | `auxiliary` | 实线 | 独立排布或跨栏/跨页分离的题目数据表（`figure_of`） |
| `shared_stem` | 公共题干/材料 | `公干` | `material` | 虚线 | 多题共享的阅读短文、完形短文、案例材料或共同物理/数学前提条件 |
| `shared_figure` | 共用配图 | `公图` | `material` | 虚线 | 多题共用配图，如 `(第4~5题图)`、共用地图/电路图 |
| `shared_table` | 共用表格 | `公表` | `material` | 虚线 | 多题共用统计表或实验数据表 |
| `handwritten_answer` | 手写解答 | `手写` | `handwriting` | 点线 | 学生手写填空、括号答案、证明过程或辅助线，绑定到所答的最小题目，排除教师批改符号（`handwriting_of`） |
| `example_question` | 例题/典例 | `例题` | `example` | 实线 | 教辅中的 `【例1】` / `典例精析` 题干 |
| `printed_solution` | 印刷解析/答案 | `解析` | `example` | 虚线 | 例题配套的印刷体 `【解析】` / `【解答】` / `【答案】` / `【思路点拨】`（`solution_of`） |

### 2.2 8 类显式关系类型（`RelationType`）

| `type` | 中文名称 | 方向 (`source_bind_id → target_bind_id`) | 说明 |
| :--- | :--- | :--- | :--- |
| `part_of` | 同实体碎片 | 碎片 → 主实体 | 同实体跨栏/跨页/分离块归属 |
| `continuation_of` | 跨栏/跨页续接 | 前段实体 → 续接实体（附 `source_region_id` / `target_region_id`） | 跨栏/跨页前后文顺序衔接，合并跨页时自动标记 `cross_page: true` |
| `sub_question_of` | 小题归属 | `sub_question` → `question_stem` / 父题 | 小题 `(1)(2)(3)` 归属大题，合并导出单题时自动拼接大题题干 |
| `uses_shared_stem` | 引用公共题干 | 题目/小题/完形项 → `shared_stem` | 支持跨页引用与一题引用多个嵌套公共材料 |
| `uses_shared_figure` | 引用共用图表 | 题目/小题 → `shared_figure` / `shared_table` | 多题共享同一图/表，零重复叠框 |
| `figure_of` | 配图归属 | 独立 `figure` / `table` → 所属题目或具体小题 | 显式绑定独立配图/表格与题干/小题 |
| `handwriting_of` | 手写解答归属 | `handwritten_answer` → 所属题目或具体小题 | 将学生手写解答精准挂接到对应大题或具体某一小题 |
| `solution_of` | 印刷解析归属 | `printed_solution` → `example_question` | 将印刷解析/答案与例题题干区分并保持配对 |

### 2.3 7 类残缺状态机（`CompletenessStatus`）

| 状态值 | 中文标签 | 视觉提示 | 典型触发条件 |
| :--- | :--- | :--- | :--- |
| `complete` | 完整 | 常规实线/虚线 | 题干、必要配图/公共材料与结尾在当前序列中完整闭合 |
| `incomplete_head` | 残缺·缺头 | 点线 + `[残]` | 序列首页顶部无主序号残段（缺上一页），或中间缺页断层后的页顶残头 |
| `incomplete_tail` | 残缺·缺尾 | 点线 + `[残]` | 序列末页底部未完起题（缺下一页），或中间缺页断层前的页底残尾 |
| `incomplete_cropped` | 残缺·边缘裁切 | 点线 + `[残]` | 拍照过近/歪斜导致四边被图像边界切掉（附 `clipped_edges`） |
| `incomplete_missing_ref` | 残缺·缺引用 | 点线 + `[残]` | 题干明确提及「如图」「结合材料一」但全序列无对应图/材料（附 `missing_refs`） |
| `incomplete_orphan_figure` | 残缺·孤立配图 | 点线 + `[残]` | 存在 `(第25题图)` 等配图，但全序列缺少对应题目正文 |
| `incomplete_occluded` | 残缺·遮挡/模糊 | 点线 + `[残]` | 手指、笔、折角、强反光或严重模糊导致局部文字/图形不可读 |

---

## 3. 几何规范、排号规则与排除白名单

### 3.1 紧致包络与多边形冲突准则

- **印刷边界紧致**：完整覆盖题号、年份/出处标签（如 `[2024 河南郑州期末]`、`[较难]`）、题干、选项、内嵌表格及图题 caption（如 `(第4题图)`、`图(1)`），留 `2–4px` 防切笔画，**严禁囊括题目下方大片空白答题留白**。
- **允许重叠 vs 禁止重叠**：
  - **允许**：`handwritten_answer` 覆盖在自身归属题目/小题的填空括号或几何图上；同 `root_bind_id` 下的细粒度子块内嵌于父容器内。
  - **严格禁止（`FOREIGN_OVERLAP` 错误）**：不同 `root_bind_id` 的印刷区域发生面积占比 $> 8\%$（校验层）或 $> 3\%$（Macro 聚合层）的重叠（例如画大矩形合并文本与配图时误吞邻题的并排配图）。
- **Macro 洁净合框算法（`build_macro_boxes`）**：
  - 同页、同 `root_bind_id`、同栏的细粒度区域（含大题题干 + 小题 + 题内配图 + 关联手写，当 `macro_include_handwriting=true` 时），**当且仅当**其外接矩形不与任何异题区域发生 $>3\%$ 冲突且垂直间距 $\le 160/1000$ 时才合并为单个 Macro 框；否则自动保持拆分为 `-1 / -2`。
  - 单区域本身为非矩形多边形（如 L 形绕排题干）时，Macro 视图原样保留其多边形轮廓。
  - `printed_solution` 与 `shared_material` 在 Macro 视图始终保持独立成框，绝不吞并进例题或子题。

### 3.2 碎片 `-1 / -2` 排序规则（`fragment_order_rule`）

支持三种策略，默认为贴合实拍教辅样例的 **`reference_hybrid`**：

| 策略值 | 行为说明 |
| :--- | :--- |
| `reference_hybrid`（默认） | **同栏内拆分**按自上而下空间顺序（如并排图带上方 `(第7题图)` 为 `Q7-1`，下方正文为 `Q7-2`）；**跨栏/跨页分离配图**按逻辑主从优先（如右栏顶正文为 `Q5-1`，左栏底 `(第5题图)` 为 `Q5-2`）；跨栏/跨页续接文本按阅读先后排序 |
| `logical_first` | 无论是否同栏，一律正文/续接文本在前（`-1, -2`），所有分离配图/表格排在后 |
| `spatial` | 纯按 `(page_index, column_index, y1, x1)` 空间阅读序编号 |

### 3.3 配色与跨页/公共材料标签规范

- **全局同题同色 + 页内图染色**：同一 `root_bind_id` 跨栏、跨分离配图、跨多页严格保持同一颜色；同页视觉邻接（外扩 `60/1000` 相交）的不同实体通过图染色分配不同高对比度颜色（12 色题目色板 + 4 色公共材料深青/靛蓝色板 + 琥珀色手写 + 岩灰色印刷解析）。
- **跨页提示**：跨页实体在 Macro 标签自动追加页间指向，如 `Q8-1 →P2`、`Q8-2 ←P1 →P3`、`Q8-3 ←P2`。
- **公共材料提示**：公共材料首框自动追加引用范围，如 `M1 [→Q6,Q7]`、`M2-1 →P3 [→Q11-Q13]`、`M4 [→C1-C3]`。

### 3.4 严格排除白名单（严禁框选）

- 页眉、书名、章名、章节标题（`7.1.2 两条直线垂直`）
- 板块条与栏目头（`刷基础`、`刷提升`、`刷素养`、`刷易错`、`走向重高`、`典例精析`）
- 知识点小标题与纯结构题型导语（`知识点1 垂直的定义`、`一、选择题（本题共10小题，每小题3分）`）
- 二维码与教学角标（`电子版微课` QR、`看视频讲解` QR、`建议用时`、`答案P2`）
- 纯知识梳理卡片与旁注插框（`知识梳理`、`概念卡片`、`易错警示`）
- 页脚、页码、励志语、装订密封线、姓名/班级/考号栏、得分表
- 物理成像噪声：纸背反面透字、阴影、折痕、水印、单页拍摄中缝露出的相邻页 5%–10% 残字
- 整页《参考答案与解析》：标记该页 `layout_type: "non_question"`，`regions: []`

---

## 4. 全场景边界矩阵（8 大类 × 25 种细分场景）

| 编号 | 场景类别 | 典型版面形态 | 细粒度标注与关系处理标准 |
| :--- | :--- | :--- | :--- |
| **A1** | 标准单框题 | 选择/填空/判断，单栏内连续排布 | 1 个 `question` 多边形；若有手写答案则拆出 `handwritten_answer` + `handwriting_of` |
| **A2** | 多小题大题 | `2. 已知... (1)... (2)... (3)...` | 大题头标 `question_stem`，各小题拆为 `sub_question` + `sub_question_of`；同 `root_bind_id` |
| **A3** | 题内多图/内嵌表 | 题内含 `图(1) 图(2)`、统计表、2×2 子图 | 独立配图/表可拆为 `figure`/`table` + `figure_of`（Macro 无冲突时自动合框） |
| **B1** | 同页双/三栏跨栏续接 | 左栏底起题、右栏顶续接（A3 试卷可跨 3 栏） | 共享同一 `bind_id`，拆为 `question/question_stem` + `continuation`，`Q3-1` / `Q3-2` 同色 |
| **B2** | 并排共用图带 | `(第1题图)` 与 `(第2题图)` 同行并列夹在两题之间 | 两题各自拆为正文 + `figure`；同栏内按空间序（`Q1-1/Q1-2` 与 `Q2-1/Q2-2`），零重叠 |
| **B3** | 跨栏分离配图 | 右栏顶第 3 题正文 + 左栏底 `(第3题图)` | 同 `bind_id` 同色；按 `reference_hybrid` 正文 `Q3-1`、分离图 `Q3-2` |
| **B4** | 无题号标注分离配图 | 分离图无 `(第X题图)` 仅写 `图2` 或无标题 | 依据题干几何字母/元件标号与图形元素语义匹配绑定 `figure_of` |
| **B5** | L 形绕排 / 题内嵌异物 | 题目文字绕过右侧 `易错警示` 插框呈 L 形 | 直接使用非凸多边形（如 8 顶点 L 形）精准贴合，避开异物框 |
| **B6** | 通栏 + 分栏混排 | 上半页通栏跨页续段/阅读材料，下半页双栏排题 | 标记 `layout_type: "mixed"`，按分区计算阅读顺序与跨区关联 |
| **C1** | 标准双页跨页题 | Page $p$ 末栏未完，Page $p+1$ 首栏顶部续接 | 滑动窗口视觉核验后合并同一 `bind_id`，`is_cross_page: true`，两页同色带 `→P` / `←P` |
| **C2** | 跨 3 页及以上长题 | 综合探究题横跨 Page 1 → Page 2 → Page 3 | 链式归并同一 `bind_id`，标记 `Q8-1 →P2`、`Q8-2 ←P1 →P3`、`Q8-3 ←P2` |
| **C3** | 跨页分离配图/表 | 前页末句「图见下页」，配图/表格排在下一页顶 | 跨页归并至同一 `bind_id`，下页框 `category: "figure" / "table"` |
| **C4** | 跨页公共题干/材料 | 阅读材料跨 Page 2–3（`M2-1/M2-2`），子题跨两页 | 公共材料跨页合并 `M2`，两页全部子题通过 `uses_shared_stem` 跨页指向 `M2` |
| **C5** | 一图双页连拍（对开页） | 单张照片拍下书本左右两页（带中缝） | 标记 `layout_type: "double_spread"`，按左页→右页扫描，跨中缝续题同色拆 `Q20-1/Q20-2` |
| **C6** | **序列缺页断层（防误连）** | 漏拍第 7 页（直接由印刷第 6 页跳到第 8 页） | **严禁强行拼接！** 经印刷页码跳号 + 语义断层判定后分别标 `incomplete_tail` 与 `incomplete_head` |
| **D1** | 一材多题（阅读/材料） | 「阅读下面材料，完成 11~13 题」+ Q11~Q13 | 材料拆框标 `shared_stem (M2)`，Q11~Q13 各自成框并建 `uses_shared_stem` |
| **D2** | 多题共用一图/一表 | `(第6~7题共用图)`、共用地图/电路图 | 共用图标 `shared_figure (M1)`，Q6、Q7 分别建 `uses_shared_figure`，零重复叠框 |
| **D3** | 嵌套公共材料 | 大材料 `M2` 供 11~13 题，附表 `M3` 供 11~12 题 | 支持一题在 `shared_material_bind_ids` 中同时关联 `["bind_cp_m2", "bind_p2_m3"]` |
| **D4** | 完形填空 / 七选五 | 完形短文 + 独立编号选项行 `1. A B C D ...` | 短文标 `shared_stem (M4)`，每个选项行拆为 `sub_question (C1..Cn)` 并建 `uses_shared_stem` |
| **D5** | 题型导语 vs 真公共题干 | `一、选择题（每题3分）` vs `3~4题均取 g=10m/s²` | 纯结构导语排除；含共享解题条件的导语标为 `shared_stem` 并绑定范围题目 |
| **E1** | 首页顶部残缺（缺头） | 第 0 页顶部起于半句或 `C. D.` | 保留可见区域并标 `completeness: "incomplete_head"` |
| **E2** | 末页底部残缺（缺尾） | 末页底部起题未完（缺后续页） | 保留可见区域并标 `completeness: "incomplete_tail"` |
| **E3** | 边缘裁切残缺 | 图像四边切掉题干/选项/配图 | 标 `completeness: "incomplete_cropped"` + `clipped_edges: ["left"|"right"|"top"|"bottom"]` |
| **E4** | 缺引用图/缺公共材料 | 题干写「如图」但全序列缺失对应配图 | 标 `completeness: "incomplete_missing_ref"` + `missing_refs: ["figure"|"shared_material"]` |
| **E5** | 孤立无主配图 | 出现 `(第25题图)` 但全序列无第 25 题正文 | 单独成框标 `completeness: "incomplete_orphan_figure"`，保留 `printed_no: "25"` |
| **E6** | 遮挡/模糊/折角 | 手指、笔、折角或重度反光遮挡 | 框出完整物理范围并标 `completeness: "incomplete_occluded"` |
| **F1** | 手写解答独立拆类 | 括号选项、题下证明、绕图手写辅助线 | 单独标 `handwritten_answer`（支持 L 形等任意多边形）+ `handwriting_of` |
| **F2** | 例题与印刷解析 | `【例1】` + `【解析】...【答案】...` | 拆为 `example_question` + `printed_solution` + `solution_of` |
| **F3** | 透字/旋转/非题目答案页 | 背面透字、EXIF 旋转、整页《参考答案》 | EXIF 自动纠偏、透字忽略；纯答案页标 `layout_type: "non_question"` 输出 0 框 |

---

## 5. 确定性校验规则清单

`validate_question_document(doc)` 在零额外模型成本下执行全文档校验（亦可通过 `POST /api/question-det/validate` 随时调用）：

| 诊断码 (`code`) | 级别 | 触发条件 | 修复建议 |
| :--- | :--- | :--- | :--- |
| `INVALID_POLYGON` | `error` | 顶点 $< 3$、含非法数值或归一化面积 $< 25$ | 修正顶点坐标或删除无效碎片 |
| `FOREIGN_OVERLAP` | `error` | 不同 `root_bind_id` 的印刷区域重叠占较小框面积 $> 8\%$（自动豁免手写覆盖自身归属题） | 拆分为无重叠多边形或收紧边界 |
| `DUPLICATE_REGION` | `error` | 同页同类别两区域 $\text{IoU} > 0.80$ | 删除重复框 |
| `FIGURE_CAPTION_MISMATCH` | `error` | 配图 `figure_caption` 提取 `第(\d+)题图` 与归属实体 `printed_no` 不一致 | 重绑 `bind_id` 或修正图题 |
| `DANGLING_RELATION` | `error` | `relations[]` 的 `source_bind_id` 或 `target_bind_id` 不存在于 `entities[]` | 补齐实体或清理悬空关系 |
| `EDGE_CLIP_CANDIDATE` | `warning` | 非手写完整框距图像边 $\le 3/1000$ | 核查是否拍照裁切，若被截断改为 `incomplete_cropped` |
| `SUB_QUESTION_UNLINKED` | `warning` | `sub_question` 缺少 `sub_question_of` / `uses_shared_stem` 关联 | 绑定至所属 `question_stem` 或 `shared_stem` |
| `HANDWRITING_UNLINKED` | `warning` | `handwritten_answer` 缺少 `handwriting_of` 关联 | 绑定至对应的题目或具体小题 |
| `SOLUTION_UNLINKED` | `warning` | `printed_solution` 缺少 `solution_of` 关联 | 绑定至对应 `example_question` |
| `SHARED_MATERIAL_UNUSED` | `warning` | `shared_stem`/`shared_figure`/`shared_table` 未被任何题目引用 | 补充引用关系或核查是否误标为公共材料 |
| `ORPHAN_FIGURE_UNFLAGGED` | `warning` | 无父实体的纯配图/表格实体仍标 `complete` | 关联至所属题目或标为 `incomplete_orphan_figure` |
| `UNSTITCHED_CROSS_PAGE_BOUNDARY` | `warning` | 前页尾 `ends_incomplete=true` 且后页头 `starts_mid_sentence=true`，但既未跨页合并也未标残缺 | 执行跨页核验：连续则合并，缺页断层则分别标 `incomplete_tail` / `incomplete_head` |

---

## 6. 数据结构与 Grounding Studio 兼容映射

### 6.1 `questions.json` 完整结构示例

```json
{
  "schema_version": "1.0",
  "document_id": "sim_25_scenarios_v1",
  "document_name": "七年级数学第七章",
  "policy": {
    "split_sub_questions": true,
    "split_handwriting": true,
    "include_examples": true,
    "include_printed_solutions": true,
    "split_shared_materials": true,
    "split_cloze_items": true,
    "enable_cross_page": true,
    "fragment_order_rule": "reference_hybrid",
    "macro_include_handwriting": true
  },
  "pages": [
    {
      "page_index": 0,
      "image_id": "page-00",
      "image_name": "page_0.jpg",
      "width": 780,
      "height": 1200,
      "printed_page_no": "3",
      "layout_type": "double_column",
      "column_splits_norm": [500],
      "section_titles": ["知识点1 垂直的定义"],
      "regions": [
        {
          "region_id": "p0_r04",
          "page_index": 0,
          "q_label": "Q2",
          "bind_id": "bind_p0_q2",
          "root_bind_id": "bind_p0_q2",
          "parent_bind_id": null,
          "category": "question_stem",
          "geometry_type": "polygon",
          "polygon_norm": [[35, 310], [480, 310], [480, 365], [35, 365]],
          "polygon_px": [[27.3, 372.0], [374.4, 372.0], [374.4, 438.0], [27.3, 438.0]],
          "bbox_norm": [35, 310, 480, 365],
          "bbox_px": [27.3, 372.0, 374.4, 438.0],
          "part_index": 1,
          "part_total": 1,
          "column_index": 0,
          "printed_no": "2",
          "completeness": "complete",
          "color": "#16a34a"
        },
        {
          "region_id": "p0_r08",
          "page_index": 0,
          "q_label": "H2",
          "bind_id": "bind_p0_hw2",
          "root_bind_id": "bind_p0_q2",
          "parent_bind_id": "bind_p0_q2",
          "category": "handwritten_answer",
          "geometry_type": "polygon",
          "polygon_norm": [[42, 470], [305, 470], [305, 610], [460, 610], [460, 668], [42, 668]],
          "completeness": "complete",
          "color": "#16a34a"
        }
      ]
    }
  ],
  "entities": [
    {
      "bind_id": "bind_p0_q2",
      "root_bind_id": "bind_p0_q2",
      "q_label": "Q2",
      "entity_kind": "question",
      "primary_category": "question_stem",
      "printed_no": "2",
      "color": "#16a34a",
      "page_indices": [0],
      "is_cross_page": false,
      "sub_question_bind_ids": ["bind_p0_q2_1", "bind_p0_q2_2"],
      "shared_material_bind_ids": [],
      "handwriting_bind_ids": ["bind_p0_hw2"],
      "figure_region_ids": ["p0_r07"]
    }
  ],
  "relations": [
    {
      "relation_id": "sim_rel_002",
      "type": "sub_question_of",
      "source_bind_id": "bind_p0_q2_1",
      "target_bind_id": "bind_p0_q2",
      "cross_page": false
    },
    {
      "relation_id": "sim_rel_005",
      "type": "handwriting_of",
      "source_bind_id": "bind_p0_hw2",
      "target_bind_id": "bind_p0_q2",
      "cross_page": false,
      "note": "绕图多边形手写证明过程"
    }
  ],
  "macro_boxes": [
    {
      "box_id": "m_bind_p0_q2_1",
      "page_index": 0,
      "root_bind_id": "bind_p0_q2",
      "q_label": "Q2",
      "display_tag": "Q2",
      "entity_kind": "question",
      "part_index": 1,
      "part_total": 1,
      "border_style": "solid",
      "color": "#16a34a",
      "region_ids": ["p0_r04", "p0_r05", "p0_r06", "p0_r07", "p0_r08"]
    }
  ]
}
```

### 6.2 与 Grounding Studio `project.json (version: 1)` 的无缝映射

`to_studio_project(doc, images)` 会自动将多页标注转换为前端完全可编辑的标准项目文件：
- 项目使用 `task: "question-det"`。`images[]` 保存图像、分辨率和成本，`elements` 与 `expressions` 保持为空数组。
- `questionDocument.pages[]` 按 `image_id` 关联原图，`review_status` 记录框题进度。画布从 `regions` 动态绘制题框。编辑后的草稿以 `polygon_norm` 和关系为准，校验时重建实体、颜色、碎片编号与总览框。
- 旧版 `questionProjection: true` 文件可直接在框题工作台导入。保存时使用独立项目结构。同步地址为 `/api/projects/question-det`。

---

## 7. 五阶段闭环多页自动标注架构

核心实现位于 [backend/question_det.py](../backend/question_det.py) 的 `QuestionDetectionHarness`：

```text
[多页有序图像输入 (目录 / 清单 / 前端多页上传)]
                    │
                    ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 0: 多页摄取与版面先验                                   │
│ • EXIF 自动摆正与尺寸读取                                     │
│ • 纯 Pillow 灰度竖向墨迹投影 → 估算单/双/三栏线与双页对开中缝 │
└───────────────────────────────┬─────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 1: 单页细粒度多边形检测 (asyncio.Semaphore 并发)        │
│ • 调用多模态 VLM（豆包 Seed 2.1 Pro / Gemini 4 Hydrogen）     │
│ • 输出 13 类细粒度多边形、页内分组、关系边、印刷页码、首尾句摘要 │
└───────────────────────────────┬─────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 2: 确定性校验 + 视觉闭环自检修复 (每页最多 1–3 轮)      │
│ • 零成本校验：重叠/重复/图题正则/悬空关系/触边检查            │
│ • 叠加编号渲染回原图 + 错误区域高清放大裁图 → VLM 增量返修    │
│   (update / add / delete / rebind)，遇预算上限自动止损        │
└───────────────────────────────┬─────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 3: 滑动窗口跨页衔接与公共题干追踪 (Page p ↔ Page p+1)   │
│ • 公共题干数字范围作用域自动匹配（如「完成 10~13 题」）        │
│ • 触发跨页信号时拼接「前页底 42% | 后页顶 42%」左右视觉对照图  │
│ • 核验印刷页码与语义连贯性：真实跨页则合并，缺页跳号则标残缺   │
└───────────────────────────────┬─────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 4: 全局完整性审计 · 双视图渲染 · 多格式导出              │
│ • 首页残头 / 末页残尾 / 孤立图 / 缺引用自动定标               │
│ • 图染色 + Macro 洁净合框 → 输出 overview_grid.jpg /          │
│   overview_fine_grid.jpg / crops/ / questions.json / project  │
└─────────────────────────────────────────────────────────────┘
```

---

## 8. 双视图拼图渲染与按题拼接裁切

- **`overview_grid.jpg`（Macro 样例同款视图）**：多页最多 3 列自动排布，每页顶部居中 `Page i (WxH)`，彩色半透明多边形 + 右上角实心胶囊标签，底栏附全文档统计与图例（虚线=公共题干/解析、点线/`[残]`=残缺题、`→P/←P`=跨页）。
- **`overview_fine_grid.jpg`（Fine 细粒度视图）**：逐个渲染全部 13 类细粒度多边形与 `{q_label}·{短标签}` 徽标，并在同页绘制分离配图、手写解答、公共题干与印刷解析的关联连线。
- **`crops/<bind_id>.jpg`（按题拼接裁切图）**：对每道逻辑题目自动按「关联公共题干/共用图表 → 大题题干 → 各小题 → 关联手写解答」顺序跨栏、跨页纵向拼接为单张自包含长图，便于直接人工抽检或送下游 OCR / 解题模型。

---

## 9. CLI、API、前端与 Codex Plugin 使用指南

### 9.1 多页 CLI（`npm run question-det`）

脚本位于 [backend/batch_question_det.py](../backend/batch_question_det.py)：

```bash
# 示例 1：零费用导出内置 6 页 · 25 类全场景仿真包（含拼图与单题拼接裁切）
npm run question-det -- --simulate --output-dir ./qdet_sim --render-crops

# 示例 2：对真实多页试卷目录运行 5 阶段闭环标注
npm run question-det -- /path/to/exam_pages \
  --output-dir ./qdet_out \
  --document-name "七下数学第七章" \
  --model doubao-seed-2-1-pro-260915 \
  --concurrency 2 \
  --max-repair-turns 2 \
  --max-cost 3.0 \
  --render-crops
```

#### CLI 全部参数

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `input`（位置参数） | 可选（与 `--simulate` 二选一） | 有序图片目录（自然排序）、单图路径或 `.txt` 路径清单 |
| `--simulate` | `false` | 零费用运行并导出内置 6 页 25 类全场景仿真测试集 |
| `-o`, `--output-dir` | `qdet_output` | 产物输出目录 |
| `--document-name` | 目录名 | 写入导出文件的文档名称 |
| `--model` / `--base-url` / `--api-key` | 读取 `.env` | 覆盖多模态模型与网关配置 |
| `-c`, `--concurrency` | `2` | Stage 1 单页检测并发数 |
| `--limit` | `0` | 仅处理前 N 页（`0` 为全部） |
| `--max-repair-turns` | `1` | Stage 2 单页最大视觉自检修复轮数（`0..3`） |
| `--max-cost` | `3.0` | 整篇文档人民币预算硬上限（¥） |
| `--render-crops` | `false` | 为每道逻辑题导出跨栏/跨页/含公共题干的拼接长图到 `crops/` |
| `--always-verify-boundaries` | `false` | 强制对每一对相邻页均执行跨页视觉核查 |
| `--fragment-order-rule` | `reference_hybrid` | 碎片排号规则：`reference_hybrid` / `logical_first` / `spatial` |
| `--no-split-sub-questions` / `--no-split-handwriting` / `--macro-exclude-handwriting` | 均启用 | 按需关闭小题拆分、手写拆类或 Macro 合入关联手写 |
| `--no-examples` / `--no-solutions` / `--no-shared-materials` / `--no-split-cloze` / `--no-cross-page` | 均启用 | 按需关闭例题、印刷解析、公共材料、完形拆分或跨页衔接 |
| `--instruction` | `""` | 追加给每页检测的领域补充提示 |

#### CLI 产物目录结构

```text
qdet_out/
├── questions.json             # 完整多页文档结构（pages / regions / entities / relations / macro_boxes）
├── project.json               # Grounding Studio v1 可直接导入前端画布精修多边形
├── validation_report.json     # 确定性校验诊断明细
├── summary.json               # 统计摘要、各阶段耗时、跨页决策与人民币成本账单
├── overview_grid.jpg          # 样例同款多页总览拼图 (Macro)
├── overview_fine_grid.jpg     # 全量细粒度多边形与关系总览拼图 (Fine)
├── pages/
│   ├── page_00_macro.jpg      # 逐页高清 Macro 叠加图
│   └── page_00_fine.jpg       # 逐页高清 Fine 细粒度叠加图
└── crops/                     # (--render-crops) 按逻辑题拼接的自包含单题长图
    └── bind_p2_q11.jpg
```

### 9.2 FastAPI 后端接口

详见 [docs/api-protocol.md](api-protocol.md#3-多页题目框选接口-apiquestion-det)：
- `GET /api/question-det/schema` — 获取 13 类区域、8 类关系、7 类残缺与策略默认值
- `GET /api/question-det/simulation` — 零费用返回 6 页 25 类仿真完整结果与双视图拼图
- `POST /api/question-det/validate` — 对编辑后的 `QuestionDetectionDocument` 执行归一化、校验与重渲
- `POST /api/question-det/auto-label` — 同步执行 5 阶段多页题目检测
- `POST /api/question-det/auto-label/stream` — **NDJSON 实时流式**推送 5 阶段进度、费用与最终结果

### 9.3 前端交互工作台（「试卷框题」）

启动前后端后，点击画布顶部 **「试卷框题 → 自动框题」**。
1. **多页序列管理**：勾选当前项目页面或点击「添加页面」批量上传本地有序页图，支持 `↑ / ↓` 调整页序。
2. **细粒度策略开关**：一键切换小题拆分、手写拆类、公共题干/完形拆框、例题与解析分类、跨页防误连、碎片排号规则、模型、自检轮数与预算上限。
3. **两种运行方式**：
   - 点击 **「启动多页闭环题框标注」**：订阅 `/api/question-det/auto-label/stream` 实时点亮 5 阶段进度条、显示逐页与跨页日志、人民币费用并支持随时停止；
   - 点击右上角 **「载入 25 类全场景仿真」**：零费用即刻预览 6 页全场景双视图拼图与关系树。
4. **应用结果**。确认双视图、关系与校验结果后，点击「应用到题框图层」。新页按文档顺序加入。若已有题框，重新应用会替换整份题框文档，未选页的旧题框也会移除，可撤销。
5. **人工修订**。按 `2` 绘制多边形，按 Enter 完成。通过右侧检查器修改题号、类别或完整性，点击同题片段跳转。连续填空、选项和步骤序号不单独拆题。完形有独立选项时，按完形策略决定是否拆分并引用同一短文。
6. **保存和交付**。JSON 项目支持离线保存草稿。校验全文通过后，可在检查器导出 `questions.json`。浏览器按整份试卷导出 `<项目名>-questions.zip`，导出时调用后端重新校验。压缩包包含嵌入原图的 `project.json`、`questions.json` 和 `README.txt`。拼图与单题裁切可通过 CLI 获取。

### 9.4 Codex Plugin 当前 Agent 主导模式（`$question-det`）

插件位于 [plugins/grounding-studio/skills/question-det/](../plugins/grounding-studio/skills/question-det/SKILL.md)，由当前 Codex/Agent 直接看多页原图与双视图拼图完成标注，本地脚本不调用任何外部大模型。完整工具参数与 JSON 示例见 [spec.md](../plugins/grounding-studio/skills/question-det/references/spec.md)：

```bash
npm run plugin:qdet -- check --project-root .
npm run plugin:qdet -- init ./my_exam_pages --output-dir ./qdet_session --document-name "七下数学"
# 当前 Agent 通过 tool 逐步提交 set_page_meta / upsert_page_regions / upsert_relations /
# render_boundary_strip / link_cross_page / render_and_verify / confirm_visual_review / finish
npm run plugin:qdet -- review ./qdet_session
npm run plugin:qdet -- export ./qdet_session --render-crops --status done
```

---

## 10. 25 类全场景仿真与自动化验收

```bash
# 运行全部后端测试（含 test_question_det.py 的 25 类仿真、对抗校验、模拟 VLM 5 阶段闭环与 FastAPI 契约测试）
npm run test:api

# 运行全部插件测试（含 $auto-label 与 $question-det 端到端会话流、强制看图确认护栏与导出校验）
npm run test:plugin

# 前端 TypeScript 类型检查 + Vite 生产构建
npm run build
```
