"""Standardized Error Taxonomy (64 codes), 6-Dimension Rubric Specs, Root Causes, and Quality Gate Rules."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

EvalTask = Literal["grounding", "question-det"]
Severity = Literal["S0", "S1", "S2", "S3"]
RootCauseCode = Literal[
    "RC-PROMPT",
    "RC-TOOL-ROUTE",
    "RC-PERCEPTION",
    "RC-RELATION",
    "RC-SELF-CHECK",
    "RC-DATA-NOISE",
]


@dataclass(frozen=True)
class DefectSpec:
    code: str
    task: EvalTask
    group: str
    group_label: str
    name: str
    default_severity: Severity
    dimension: str
    default_root_cause: RootCauseCode
    veto_eligible: bool
    description: str
    suggested_operation: str


@dataclass(frozen=True)
class DimensionSpec:
    key: str
    label: str
    label_en: str
    weight_ref_free: float
    weight_gt: float
    alpha_l1_ref_free: float
    beta_gt: float
    beta_l1_gt: float
    beta_l2_gt: float
    description: str


ROOT_CAUSE_SPECS: dict[RootCauseCode, dict[str, str]] = {
    "RC-PROMPT": {
        "label": "规范理解与提示词偏差",
        "description": "对标注规范边界理解不足（如忽略内部细粒度子件、未拆小题、误把结构导语当公共材料、text/text_ref 混用）。",
        "system_action": "在对应 SKILL.md / System Prompt 中补充边界正反例与强约束检查条目。",
    },
    "RC-TOOL-ROUTE": {
        "label": "工具路由与验收失误",
        "description": "未选用合适精标工具（如未调用 inspect_page/crop_zoom/extract_region），或盲目采纳低质量分割/定位输出未精修。",
        "system_action": "收紧工具路由规则与分割验收门槛，对小目标和密集区默认触发放大与像素精修。",
    },
    "RC-PERCEPTION": {
        "label": "视觉感知与坐标精度误差",
        "description": "模型在已看图条件下仍发生坐标漂移、切字、小目标漏看、字符误读或空间方位颠倒。",
        "system_action": "增加标尺网格密度、启用局部对比度增强裁图、或评估升级更高阶视觉模型。",
    },
    "RC-RELATION": {
        "label": "跨区/跨页逻辑推理失误",
        "description": "单框定位基本准确，但在分离配图匹配、公共材料作用域、手写归属、跨页续接或缺页判定上出错。",
        "system_action": "强化跨页对照图印刷页码标注、图题号与作用域正则结构化校验。",
    },
    "RC-SELF-CHECK": {
        "label": "标注自检与确认机制失效",
        "description": "预览图或像素信号已可发现明显缺陷，但原标注 Agent 未拦住且在 visual_ack/conclusion 中宣称无问题。",
        "system_action": "将该类高频漏网错误沉淀为 L1 确定性规则，并在上线前启用独立 $auto-eval 闸门。",
    },
    "RC-DATA-NOISE": {
        "label": "输入图像客观质量受限",
        "description": "原图存在严重反光、模糊、折角遮挡、拍摄截断或极端透字，导致客观可读性不足。",
        "system_action": "按规范定标残缺状态（incomplete_occluded/cropped）或路由至人工复审池。",
    },
}

SEVERITY_PENALTIES: dict[Severity, float] = {
    "S0": 12.0,
    "S1": 4.0,
    "S2": 1.0,
    "S3": 0.0,
}

SEVERITY_ORDER: dict[Severity, int] = {
    "S0": 4,
    "S1": 3,
    "S2": 2,
    "S3": 1,
}

GROUNDING_DIMENSIONS: tuple[DimensionSpec, ...] = (
    DimensionSpec(
        key="D1_localization_geometry",
        label="定位与几何准确性",
        label_en="Localization & Geometry",
        weight_ref_free=0.25,
        weight_gt=0.30,
        alpha_l1_ref_free=0.45,
        beta_gt=0.65,
        beta_l1_gt=0.20,
        beta_l2_gt=0.15,
        description="目标是否指代正确、点/线/多边形/孔洞拓扑是否合法、是否存在错位或漂移。",
    ),
    DimensionSpec(
        key="D2_boundary_mask_fidelity",
        label="边界贴合与掩码质量",
        label_en="Boundary & Mask Fidelity",
        weight_ref_free=0.20,
        weight_gt=0.25,
        alpha_l1_ref_free=0.45,
        beta_gt=0.65,
        beta_l1_gt=0.20,
        beta_l2_gt=0.15,
        description="轮廓边缘梯度贴合度、是否偷懒画粗矩形、孔洞与遮挡抠除、Mask PNG 渲染一致性。",
    ),
    DimensionSpec(
        key="D3_semantic_taxonomy",
        label="语义忠实度与类别合规",
        label_en="Semantic & Taxonomy Fidelity",
        weight_ref_free=0.20,
        weight_gt=0.15,
        alpha_l1_ref_free=0.40,
        beta_gt=0.50,
        beta_l1_gt=0.25,
        beta_l2_gt=0.25,
        description="10 类 Query 归类合规性、text 与 text_ref 边界、part 严禁含母体、方位/序数/状态/拒识真值。",
    ),
    DimensionSpec(
        key="D4_recall_granularity",
        label="召回完整度与多粒度深度",
        label_en="Recall & Multi-Granularity",
        weight_ref_free=0.15,
        weight_gt=0.15,
        alpha_l1_ref_free=0.45,
        beta_gt=0.55,
        beta_l1_gt=0.25,
        beta_l2_gt=0.20,
        description="宏观核心主体覆盖率、物体内部细粒度关键子件下钻深度、同类集合全量召回与图述质量。",
    ),
    DimensionSpec(
        key="D5_multi_expr_cohesion",
        label="一物多表与数据组织质量",
        label_en="Multi-Expression & Cohesion",
        weight_ref_free=0.10,
        weight_gt=0.10,
        alpha_l1_ref_free=0.65,
        beta_gt=0.30,
        beta_l1_gt=0.50,
        beta_l2_gt=0.20,
        description="共享图元复用度、多维自然表达多样性、零重复克隆图元与严格集合一致绑定。",
    ),
    DimensionSpec(
        key="D6_process_audit_integrity",
        label="过程规范与自检诚实度",
        label_en="Process & Audit Integrity",
        weight_ref_free=0.10,
        weight_gt=0.05,
        alpha_l1_ref_free=0.60,
        beta_gt=0.10,
        beta_l1_gt=0.60,
        beta_l2_gt=0.30,
        description="工具路由合理性、preview/confirm 版本一致、自检诚实度校准与导出产物契约完整度。",
    ),
)

QDET_DIMENSIONS: tuple[DimensionSpec, ...] = (
    DimensionSpec(
        key="D1_recall_exclusion_purity",
        label="题目检出与白名单洁净度",
        label_en="Recall & Exclusion Purity",
        weight_ref_free=0.22,
        weight_gt=0.25,
        alpha_l1_ref_free=0.45,
        beta_gt=0.65,
        beta_l1_gt=0.20,
        beta_l2_gt=0.15,
        description="题目/小题/配图/公共材料/手写/解析全量召回，以及排除白名单（页眉/页脚/导语/二维码/批改/残字/答案页）零误框。",
    ),
    DimensionSpec(
        key="D2_polygon_tightness_conflict",
        label="多边形边界精度与零冲突",
        label_en="Polygon Tightness & Conflict",
        weight_ref_free=0.22,
        weight_gt=0.25,
        alpha_l1_ref_free=0.50,
        beta_gt=0.60,
        beta_l1_gt=0.25,
        beta_l2_gt=0.15,
        description="印刷字符紧致贴合（无切字、无大片答题留白）、L 形与倾斜多边形贴合度、零异题重叠/子题重叠/自交。",
    ),
    DimensionSpec(
        key="D3_category_granularity",
        label="13 类细粒度分类与拆解精度",
        label_en="13-Class Granularity & Split",
        weight_ref_free=0.16,
        weight_gt=0.16,
        alpha_l1_ref_free=0.35,
        beta_gt=0.65,
        beta_l1_gt=0.15,
        beta_l2_gt=0.20,
        description="大题引导题干与小题拆解、公共材料与完形拆分、手写独立拆类、例题与印刷解析分离及 13 类归类准确性。",
    ),
    DimensionSpec(
        key="D4_relation_graph_binding",
        label="8 类结构关系与标识一致性",
        label_en="Relation Graph & Binding",
        weight_ref_free=0.16,
        weight_gt=0.16,
        alpha_l1_ref_free=0.50,
        beta_gt=0.60,
        beta_l1_gt=0.25,
        beta_l2_gt=0.15,
        description="bind_id/root_bind_id 闭环、图题号一致、小题/配图/手写/公共材料/解析关系绑定准确与碎片排号合规。",
    ),
    DimensionSpec(
        key="D5_cross_page_completeness",
        label="跨页衔接、防误连与残缺定标",
        label_en="Cross-Page & Completeness",
        weight_ref_free=0.14,
        weight_gt=0.13,
        alpha_l1_ref_free=0.50,
        beta_gt=0.55,
        beta_l1_gt=0.25,
        beta_l2_gt=0.20,
        description="真实跨页续题/配图/公共材料合并、缺页跳号严禁误连红线、7 类残缺定标与辅助字段完备度。",
    ),
    DimensionSpec(
        key="D6_metadata_process_integrity",
        label="版面元数据、渲染与过程诚实度",
        label_en="Metadata, Visuals & Process",
        weight_ref_free=0.10,
        weight_gt=0.05,
        alpha_l1_ref_free=0.60,
        beta_gt=0.15,
        beta_l1_gt=0.55,
        beta_l2_gt=0.30,
        description="印刷页码、分栏类型、阅读序单调性、Macro 洁净合框、导出包契约完整度与原标注自检诚实度。",
    ),
)

DIMENSIONS_BY_TASK: dict[EvalTask, tuple[DimensionSpec, ...]] = {
    "grounding": GROUNDING_DIMENSIONS,
    "question-det": QDET_DIMENSIONS,
}

# ---------------------------------------------------------------------------
# 64 Standardized Error Taxonomy Codes (32 Grounding + 32 Question-Det)
# ---------------------------------------------------------------------------

GROUNDING_TAXONOMY: tuple[DefectSpec, ...] = (
    # Localization (5)
    DefectSpec("G-LOC-01", "grounding", "G-LOC", "定位准确", "目标完全错位", "S1", "D1_localization_geometry", "RC-PERCEPTION", True, "指向画面中的错误物体或纯背景区域。", "re-localize"),
    DefectSpec("G-LOC-02", "grounding", "G-LOC", "定位准确", "多实例漏选", "S1", "D1_localization_geometry", "RC-PERCEPTION", False, "同类集合 Query 未覆盖画面全部符合条件的实例。", "add_missing_instance"),
    DefectSpec("G-LOC-03", "grounding", "G-LOC", "定位准确", "多实例多选/误混", "S1", "D1_localization_geometry", "RC-PERCEPTION", False, "单实例 Query 绑了多个目标或集合混入无关异类。", "remove_spurious_instance"),
    DefectSpec("G-LOC-04", "grounding", "G-LOC", "定位准确", "点定位偏移", "S2", "D1_localization_geometry", "RC-PERCEPTION", False, "point 类坐标明显偏离目标顶点、交点或中心点。", "adjust_point"),
    DefectSpec("G-LOC-05", "grounding", "G-LOC", "定位准确", "线路径断连或偏移", "S2", "D1_localization_geometry", "RC-PERCEPTION", False, "line 类点列未贴合真实线段/路径或 line_kind 误判。", "adjust_line"),
    # Boundary & Mask (6)
    DefectSpec("G-BND-01", "grounding", "G-BND", "边界与掩码", "轮廓大面积溢出或欠切", "S1", "D2_boundary_mask_fidelity", "RC-TOOL-ROUTE", False, "多边形/掩码多含大片背景或切掉目标主体超过 15%。", "refine_polygon"),
    DefectSpec("G-BND-02", "grounding", "G-BND", "边界与掩码", "相邻同色/紧贴物体粘连", "S1", "D2_boundary_mask_fidelity", "RC-TOOL-ROUTE", False, "两个相邻实例轮廓融合未分离。", "split_polygon"),
    DefectSpec("G-BND-03", "grounding", "G-BND", "边界与掩码", "粗矩形滥用替代精细轮廓", "S2", "D2_boundary_mask_fidelity", "RC-TOOL-ROUTE", False, "对明显不规则物体偷懒使用轴对齐矩形致大量背景混入。", "refine_polygon"),
    DefectSpec("G-BND-04", "grounding", "G-BND", "边界与掩码", "内部孔洞或遮挡物未扣除", "S2", "D2_boundary_mask_fidelity", "RC-TOOL-ROUTE", False, "环形镂空或前景遮挡物未通过 subtract 孔洞扣除。", "add_hole_subtract"),
    DefectSpec("G-BND-05", "grounding", "G-BND", "边界与掩码", "轮廓毛刺/锯齿/局部偏位", "S2", "D2_boundary_mask_fidelity", "RC-PERCEPTION", False, "边缘存在局部 5-12px 偏移、锯齿噪点或欠采样。", "refine_mask"),
    DefectSpec("G-BND-06", "grounding", "G-BND", "边界与掩码", "非法几何拓扑", "S0", "D1_localization_geometry", "RC-TOOL-ROUTE", True, "顶点越界、多边形自相交、非法孔洞、空目标或面积过小。", "fix_geometry_topology"),
    # Semantic (5)
    DefectSpec("G-SEM-01", "grounding", "G-SEM", "语义真值", "空间方位事实错误", "S1", "D3_semantic_taxonomy", "RC-PERCEPTION", False, "左右/上下/前后/邻接方位表述与画面几何事实矛盾。", "fix_expression_or_target"),
    DefectSpec("G-SEM-02", "grounding", "G-SEM", "语义真值", "序数/比较级事实错误", "S1", "D3_semantic_taxonomy", "RC-PERCEPTION", False, "从左数第 k 个、最高/最大等序数排序与实际位置/尺度相反。", "fix_expression_or_target"),
    DefectSpec("G-SEM-03", "grounding", "G-SEM", "语义真值", "物理/动作状态事实错误", "S1", "D3_semantic_taxonomy", "RC-PERCEPTION", False, "state 表述的通断、点燃、运动或盛装状态与画面不符。", "fix_expression_or_target"),
    DefectSpec("G-SEM-04", "grounding", "G-SEM", "语义真值", "文本标号读取错误", "S1", "D3_semantic_taxonomy", "RC-PERCEPTION", False, "图中字符/数字/下标标号 OCR 误读（如 L1 误作 L2）。", "fix_expression_text"),
    DefectSpec("G-SEM-05", "grounding", "G-SEM", "语义真值", "指代表达歧义不唯一", "S2", "D3_semantic_taxonomy", "RC-PROMPT", False, "单实例表述在画面中存在多个完全等价的候选实体。", "disambiguate_expression"),
    # Category & Taxonomy (4)
    DefectSpec("G-CAT-01", "grounding", "G-CAT", "类别合规", "text_ref 误框字符本身", "S1", "D3_semantic_taxonomy", "RC-PROMPT", True, "文本指代未框物理实体/子件本体，而是仅框了文字标号。", "rebind_entity_not_text"),
    DefectSpec("G-CAT-02", "grounding", "G-CAT", "类别合规", "纯文字框误归其他类别", "S2", "D3_semantic_taxonomy", "RC-PROMPT", False, "召回文字/字符区域本身未归入独立的 text 类别。", "reclassify_query"),
    DefectSpec("G-CAT-03", "grounding", "G-CAT", "类别合规", "part 误框母体整件", "S1", "D3_semantic_taxonomy", "RC-PROMPT", False, "部件级指代面积接近或覆盖母体整物而非内部局部子件。", "shrink_to_part"),
    DefectSpec("G-CAT-04", "grounding", "G-CAT", "类别合规", "废弃类别或几何类型不匹配", "S0", "D3_semantic_taxonomy", "RC-PROMPT", True, "使用已废弃旧类别，或 Query 类别与几何类型不兼容。", "reclassify_query"),
    # Rejection / No-Target (4)
    DefectSpec("G-NEG-01", "grounding", "G-NEG", "拒识质量", "误拒识（图中实际存在）", "S0", "D3_semantic_taxonomy", "RC-PERCEPTION", True, "标为 no_target 的目标实际上在画面中明确可见。", "convert_to_positive_or_replace"),
    DefectSpec("G-NEG-02", "grounding", "G-NEG", "拒识质量", "工具失败伪装拒识", "S0", "D6_process_audit_integrity", "RC-TOOL-ROUTE", True, "因分割报错或定位困难而违规将真实目标改为 no_target。", "re-localize"),
    DefectSpec("G-NEG-03", "grounding", "G-NEG", "拒识质量", "拒识非空或与正向冲突", "S0", "D3_semantic_taxonomy", "RC-PROMPT", True, "no_target 绑定了非空目标或与正向 Query 文本完全矛盾。", "fix_no_target_conflict"),
    DefectSpec("G-NEG-04", "grounding", "G-NEG", "拒识质量", "拒识样本脱离场景不合理", "S3", "D3_semantic_taxonomy", "RC-PROMPT", False, "负样本与当前场景域毫无关联，缺乏困难负例价值。", "improve_negative_query"),
    # Coverage & Granularity (4)
    DefectSpec("G-COV-01", "grounding", "G-COV", "覆盖与多粒度", "核心宏观主体漏标", "S1", "D4_recall_granularity", "RC-PERCEPTION", False, "画面中主要显著对象完全未被任何 Query 覆盖。", "add_missing_query"),
    DefectSpec("G-COV-02", "grounding", "G-COV", "覆盖与多粒度", "物体内部细粒度子件缺失", "S2", "D4_recall_granularity", "RC-PROMPT", False, "仅停留于宏观整物层，遗漏接线柱/指针/表盘/按钮等关键内件。", "add_fine_grained_parts"),
    DefectSpec("G-COV-03", "grounding", "G-COV", "覆盖与多粒度", "关键文本标号漏标", "S2", "D4_recall_granularity", "RC-PROMPT", False, "图中关键文字/标号既未做 text 召回也未充分融入 text_ref。", "add_text_query"),
    DefectSpec("G-COV-04", "grounding", "G-COV", "覆盖与多粒度", "图像描述遗漏或存在幻觉", "S2", "D4_recall_granularity", "RC-PERCEPTION", False, "description.txt 编造不存在物体或遗漏核心场景要素。", "fix_description"),
    # Multi-Expression & Binding (3)
    DefectSpec("G-REL-01", "grounding", "G-REL", "一物多表绑定", "共享绑定张冠李戴", "S0", "D5_multi_expr_cohesion", "RC-TOOL-ROUTE", True, "also_query_ids 将多实例集合误绑定给单实例表达或绑定错对象。", "fix_shared_binding"),
    DefectSpec("G-REL-02", "grounding", "G-REL", "一物多表绑定", "重复克隆近似图元未复用", "S2", "D5_multi_expr_cohesion", "RC-TOOL-ROUTE", False, "同一物理目标被重复绘制为多个 IoU>0.90 的独立图元。", "deduplicate_elements"),
    DefectSpec("G-REL-03", "grounding", "G-REL", "一物多表绑定", "一物多表稀疏或句式模板化", "S3", "D5_multi_expr_cohesion", "RC-PROMPT", False, "平均每图元表达数过低，或正向表述重复僵硬长模板。", "enrich_expressions"),
    # Process & Artifact (1)
    DefectSpec("G-PRO-01", "grounding", "G-PRO", "过程与契约", "视觉伪确认/产物缺失/状态违规", "S0", "D6_process_audit_integrity", "RC-SELF-CHECK", True, "Mask 文件缺失损坏、未完成强标 done、或存在明显错误仍确认无问题。", "reverify_and_reexport"),
)

QDET_TAXONOMY: tuple[DefectSpec, ...] = (
    # Recall (5)
    DefectSpec("Q-REC-01", "question-det", "Q-REC", "题目检出", "漏框整道独立题目/例题", "S0", "D1_recall_exclusion_purity", "RC-PERCEPTION", True, "页面可见印刷题目或例题完全未被任何框覆盖。", "add_missing_question"),
    DefectSpec("Q-REC-02", "question-det", "Q-REC", "题目检出", "漏框大题引导题干或小题", "S1", "D1_recall_exclusion_purity", "RC-PERCEPTION", False, "多小题大题漏掉部分 (1)(2)(3) 小题或引导题干。", "add_missing_sub_question"),
    DefectSpec("Q-REC-03", "question-det", "Q-REC", "题目检出", "漏框独立/分离配图或表格", "S1", "D1_recall_exclusion_purity", "RC-PERCEPTION", False, "题目配套的分离配图或数据表未被框选。", "add_missing_figure"),
    DefectSpec("Q-REC-04", "question-det", "Q-REC", "题目检出", "漏框公共材料或完形短文", "S1", "D1_recall_exclusion_purity", "RC-PERCEPTION", False, "多题共享阅读材料、共用图或完形短文漏框。", "add_missing_shared_material"),
    DefectSpec("Q-REC-05", "question-det", "Q-REC", "题目检出", "漏框学生手写解答或印刷解析", "S2", "D1_recall_exclusion_purity", "RC-PERCEPTION", False, "开启对应策略时漏框明显手写解答或例题印刷解析。", "add_missing_aux_region"),
    # Exclusion Whitelist (4)
    DefectSpec("Q-EXC-01", "question-det", "Q-EXC", "白名单洁净", "误框页眉/页脚/页码/装订线/二维码", "S1", "D1_recall_exclusion_purity", "RC-PROMPT", False, "版面装饰、页码、密封线或二维码被误标为题框。", "delete_whitelist_fp"),
    DefectSpec("Q-EXC-02", "question-det", "Q-EXC", "白名单洁净", "误框板块头/纯结构导语/知识卡片", "S1", "D1_recall_exclusion_purity", "RC-PROMPT", False, "刷基础/大题纯结构导语/知识点卡片被误标为题目或公共题干。", "delete_whitelist_fp"),
    DefectSpec("Q-EXC-03", "question-det", "Q-EXC", "白名单洁净", "误框批改符号/透字/相邻页残条", "S1", "D1_recall_exclusion_purity", "RC-PERCEPTION", False, "教师红笔批改、纸背透字、阴影或中缝相邻页残字被误框。", "delete_whitelist_fp"),
    DefectSpec("Q-EXC-04", "question-det", "Q-EXC", "白名单洁净", "纯参考答案页误标为题目页", "S0", "D1_recall_exclusion_purity", "RC-PROMPT", True, "整页《参考答案与解析》未标为 non_question 且输出题框。", "set_non_question_page"),
    # Geometry & Conflict (6)
    DefectSpec("Q-GEO-01", "question-det", "Q-GEO", "几何与冲突", "多边形边缘切字或切图", "S1", "D2_polygon_tightness_conflict", "RC-PERCEPTION", False, "多边形边线压在密集印刷笔画上，截断题号、选项或配图。", "expand_boundary"),
    DefectSpec("Q-GEO-02", "question-det", "Q-GEO", "几何与冲突", "框入大片空白答题留白", "S1", "D2_polygon_tightness_conflict", "RC-PROMPT", False, "题目底部或周边包含大块无墨迹空白答题区域。", "tighten_boundary"),
    DefectSpec("Q-GEO-03", "question-det", "Q-GEO", "几何与冲突", "异题框重叠/吞并邻题区域", "S0", "D2_polygon_tightness_conflict", "RC-PERCEPTION", True, "不同 root_bind_id 的印刷框重叠超过 8%（如大矩形吞并邻题配图）。", "resolve_foreign_overlap"),
    DefectSpec("Q-GEO-04", "question-det", "Q-GEO", "几何与冲突", "同大题子区域重叠", "S1", "D2_polygon_tightness_conflict", "RC-PERCEPTION", False, "同大题内题干与小题或相邻小题之间重叠超过 15%。", "resolve_sub_overlap"),
    DefectSpec("Q-GEO-05", "question-det", "Q-GEO", "几何与冲突", "非法/自交/重复多边形", "S0", "D2_polygon_tightness_conflict", "RC-TOOL-ROUTE", True, "顶点不足 3 个、边线自相交、面积过小、越界或同页同类别重复框。", "fix_polygon_topology"),
    DefectSpec("Q-GEO-06", "question-det", "Q-GEO", "几何与冲突", "绕排或倾斜未用贴合多边形", "S2", "D2_polygon_tightness_conflict", "RC-TOOL-ROUTE", False, "L 形绕排题干、倾斜拍摄或绕图手写未用非凸/贴合多边形导致多余留白或避让粗糙。", "convert_to_fitted_polygon"),
    # 13-Class Granularity (5)
    DefectSpec("Q-CAT-01", "question-det", "Q-CAT", "13 类拆解", "多小题大题未按策略拆解", "S1", "D3_category_granularity", "RC-PROMPT", False, "存在明显 (1)(2)(3) 小题却整块标为 question 未拆 question_stem+sub_question。", "split_sub_questions"),
    DefectSpec("Q-CAT-02", "question-det", "Q-CAT", "13 类拆解", "公共材料/共用图未独立拆类", "S1", "D3_category_granularity", "RC-PROMPT", False, "多题共用阅读材料或共用图与第一题混框未拆 shared_*。", "split_shared_material"),
    DefectSpec("Q-CAT-03", "question-det", "Q-CAT", "13 类拆解", "例题与印刷解析未拆分或反标", "S1", "D3_category_granularity", "RC-PROMPT", False, "example_question 与 printed_solution 混在一个框或类别互换。", "split_example_solution"),
    DefectSpec("Q-CAT-04", "question-det", "Q-CAT", "13 类拆解", "手写解答未独立拆类或错类", "S2", "D3_category_granularity", "RC-PROMPT", False, "开启 split_handwriting 时手写与印刷混标或误标为 question。", "split_handwriting"),
    DefectSpec("Q-CAT-05", "question-det", "Q-CAT", "13 类拆解", "其余 13 类细粒度归类错误", "S2", "D3_category_granularity", "RC-PROMPT", False, "续接段错标新题、独立选项区归类不准、普通图与共用图混淆等。", "reclassify_region"),
    # 8-Class Relations & Binding (6)
    DefectSpec("Q-REL-01", "question-det", "Q-REL", "关系与绑定", "配图归属错误或图题号不匹配", "S0", "D4_relation_graph_binding", "RC-RELATION", True, "配图 (第X题图) 绑到错误题号，或无题号配图语义配错题目。", "rebind_figure"),
    DefectSpec("Q-REL-02", "question-det", "Q-REL", "关系与绑定", "小题/手写/解析悬空未关联", "S1", "D4_relation_graph_binding", "RC-RELATION", False, "sub_question/handwritten_answer/printed_solution 缺少归属关系边。", "add_missing_relation"),
    DefectSpec("Q-REL-03", "question-det", "Q-REL", "关系与绑定", "手写或配图归属目标错位/偏粗", "S2", "D4_relation_graph_binding", "RC-RELATION", False, "手写归属到错题，或本应精准绑到具体小题却粗绑大题。", "rebind_relation_target"),
    DefectSpec("Q-REL-04", "question-det", "Q-REL", "关系与绑定", "公共材料作用域漏绑或错绑", "S1", "D4_relation_graph_binding", "RC-RELATION", False, "声明「完成 a~b 题」的公共材料未完整绑定作用域内所有子题。", "fix_shared_scope_links"),
    DefectSpec("Q-REL-05", "question-det", "Q-REL", "关系与绑定", "悬空关系边或实体/区域 ID 冲突", "S0", "D4_relation_graph_binding", "RC-TOOL-ROUTE", True, "relations[] 引用不存在的 bind_id/region_id 或 parent_bind_id 非法。", "fix_dangling_relation"),
    DefectSpec("Q-REL-06", "question-det", "Q-REL", "关系与绑定", "碎片 -1/-2 排号违背策略", "S2", "D4_relation_graph_binding", "RC-RELATION", False, "多碎片实体 part_index 顺序不符合 policy.fragment_order_rule。", "reorder_fragments"),
    # Cross-Page & Gap Guard (3)
    DefectSpec("Q-XPG-01", "question-det", "Q-XPG", "跨页衔接", "缺页断层强行跨页误连", "S0", "D5_cross_page_completeness", "RC-RELATION", True, "【核心红线】相邻图像存在印刷页码跳号或语义断层却强行合并为跨页题。", "split_false_cross_page"),
    DefectSpec("Q-XPG-02", "question-det", "Q-XPG", "跨页衔接", "真实跨页续题/配图/材料漏合并", "S1", "D5_cross_page_completeness", "RC-RELATION", False, "连续两页明显同一跨页题或跨页材料未合并为同一 bind_id。", "link_cross_page"),
    DefectSpec("Q-XPG-03", "question-det", "Q-XPG", "跨页衔接", "跨页边界悬而未决", "S1", "D5_cross_page_completeness", "RC-RELATION", False, "前页尾未完且后页顶残头，但既未合并也未分别定标残缺。", "resolve_cross_page_boundary"),
    # 7-Class Completeness (2)
    DefectSpec("Q-CMP-01", "question-det", "Q-CMP", "残缺定标", "残缺题漏标或子态判错", "S1", "D5_cross_page_completeness", "RC-PERCEPTION", False, "首页缺头、末页缺尾、边缘裁切、缺图、孤立图或遮挡错标为 complete。", "mark_completeness"),
    DefectSpec("Q-CMP-02", "question-det", "Q-CMP", "残缺定标", "残缺辅助元数据缺失", "S2", "D5_cross_page_completeness", "RC-PROMPT", False, "incomplete_cropped 缺 clipped_edges 或 incomplete_missing_ref 缺 missing_refs。", "fill_completeness_meta"),
    # Metadata, Rendering & Process (1)
    DefectSpec("Q-PRO-01", "question-det", "Q-PRO", "元数据与过程", "版面/页码元错、Macro 误吞、自检伪确认或包损坏", "S1", "D6_metadata_process_integrity", "RC-SELF-CHECK", True, "分栏类型错判、阅读序错乱、Macro 误吞、明显错误仍签确认通过或导出包损坏。", "fix_page_meta_and_reverify"),
)

TAXONOMY_BY_CODE: dict[str, DefectSpec] = {
    spec.code: spec for spec in (*GROUNDING_TAXONOMY, *QDET_TAXONOMY)
}

TAXONOMY_BY_TASK: dict[EvalTask, tuple[DefectSpec, ...]] = {
    "grounding": GROUNDING_TAXONOMY,
    "question-det": QDET_TAXONOMY,
}

# Mapping legacy diagnostic codes from harness.py / question_det.py -> Unified Error Taxonomy
LEGACY_GROUNDING_CODE_MAP: dict[str, tuple[str, Severity]] = {
    "NO_TARGET_NON_EMPTY": ("G-NEG-03", "S0"),
    "NO_TARGET_CONTRADICTION": ("G-NEG-03", "S0"),
    "EMPTY_TARGETS": ("G-BND-06", "S0"),
    "POINT_OUT_OF_BOUNDS": ("G-BND-06", "S0"),
    "LINE_TOO_SHORT": ("G-BND-06", "S0"),
    "VERTEX_OUT_OF_BOUNDS": ("G-BND-06", "S0"),
    "DEGENERATE_LINE": ("G-LOC-05", "S2"),
    "SELF_INTERSECTING_POLYGON": ("G-BND-06", "S0"),
    "INVALID_HOLE_GEOMETRY": ("G-BND-06", "S0"),
    "REGION_AREA_TOO_SMALL": ("G-BND-06", "S0"),
    "PART_TOO_LARGE": ("G-CAT-03", "S1"),
    "PART_NOT_SMALLER_THAN_HOST": ("G-CAT-03", "S1"),
    "DUPLICATE_TARGET_IN_QUERY": ("G-LOC-03", "S2"),
    "TEXT_REF_MISUSED_FOR_LITERAL_TEXT": ("G-CAT-02", "S2"),
    "TEXT_IN_BASIC_CATEGORY": ("G-CAT-02", "S2"),
    "TEXT_REF_DUPLICATES_TEXT_BOX": ("G-CAT-01", "S1"),
    "TEXT_REGION_BLANK": ("G-LOC-01", "S1"),
    "SPATIAL_DIRECTION_INVERTED": ("G-SEM-01", "S1"),
    "LOW_EXPRESSIONS_PER_ELEMENT": ("G-REL-03", "S3"),
    "LOW_FINE_GRAINED_COVERAGE": ("G-COV-02", "S2"),
}

LEGACY_QDET_CODE_MAP: dict[str, tuple[str, Severity]] = {
    "INVALID_PAGE_SEQUENCE": ("Q-PRO-01", "S0"),
    "NON_QUESTION_REGIONS": ("Q-EXC-04", "S0"),
    "EMPTY_QUESTION_PAGE": ("Q-REC-01", "S0"),
    "INVALID_REGION_ID": ("Q-REL-05", "S0"),
    "INVALID_PARENT": ("Q-REL-05", "S0"),
    "INVALID_POLYGON": ("Q-GEO-05", "S0"),
    "SELF_INTERSECTING_POLYGON": ("Q-GEO-05", "S0"),
    "OUT_OF_BOUNDS_CLAMPED": ("Q-GEO-05", "S2"),
    "FIGURE_CAPTION_MISMATCH": ("Q-REL-01", "S0"),
    "EDGE_CLIP_CANDIDATE": ("Q-CMP-01", "S2"),
    "SUB_QUESTION_UNLINKED": ("Q-REL-02", "S1"),
    "HANDWRITING_UNLINKED": ("Q-REL-02", "S1"),
    "SOLUTION_UNLINKED": ("Q-REL-02", "S1"),
    "DUPLICATE_REGION": ("Q-GEO-05", "S0"),
    "SUB_QUESTION_OVERLAP": ("Q-GEO-04", "S1"),
    "FOREIGN_OVERLAP": ("Q-GEO-03", "S0"),
    "DANGLING_RELATION": ("Q-REL-05", "S0"),
    "INVALID_RELATION_REGION": ("Q-REL-05", "S0"),
    "SHARED_MATERIAL_UNUSED": ("Q-REL-04", "S2"),
    "ORPHAN_FIGURE_UNFLAGGED": ("Q-CMP-01", "S2"),
    "UNSTITCHED_CROSS_PAGE_BOUNDARY": ("Q-XPG-03", "S1"),
    "CROSS_PAGE_ON_PAGE_GAP": ("Q-XPG-01", "S0"),
    "EXCESSIVE_WHITESPACE_BOX": ("Q-GEO-02", "S1"),
    "BORDER_INK_CLIP": ("Q-GEO-01", "S2"),
    "UNCOVERED_INK_BLOCK": ("Q-REC-01", "S2"),
}


def get_defect_spec(code: str) -> DefectSpec | None:
    return TAXONOMY_BY_CODE.get(code)


def get_schema_catalog() -> dict[str, object]:
    """Return full machine-readable evaluation schema for API / UI / Skill inspection."""
    return {
        "schema_version": "1.0",
        "severities": [
            {"code": "S0", "label": "致命 / 阻断 (Veto)", "penalty": SEVERITY_PENALTIES["S0"]},
            {"code": "S1", "label": "严重 (Major)", "penalty": SEVERITY_PENALTIES["S1"]},
            {"code": "S2", "label": "中等 (Moderate)", "penalty": SEVERITY_PENALTIES["S2"]},
            {"code": "S3", "label": "轻微 (Minor)", "penalty": SEVERITY_PENALTIES["S3"]},
        ],
        "grades": [
            {"grade": "S", "min_score": 92, "gate": "PASS", "rule": "总分≥92 且 S0=0, S1=0, S2≤2"},
            {"grade": "A", "min_score": 85, "gate": "PASS", "rule": "总分≥85 且 S0=0, S1=0"},
            {"grade": "B", "min_score": 70, "gate": "CONDITIONAL_REWORK", "rule": "总分≥70 且 S0=0, S1≤3"},
            {"grade": "C", "min_score": 50, "gate": "REWORK", "rule": "总分50-69.9 或触发 S0 一票否决"},
            {"grade": "D", "min_score": 0, "gate": "REJECT", "rule": "总分<50 或系统级不可用"},
        ],
        "root_causes": [
            {"code": k, **v} for k, v in ROOT_CAUSE_SPECS.items()
        ],
        "hierarchical_levels": {
            "grounding": ["object", "query", "image", "project", "batch"],
            "question-det": ["region", "entity", "relation", "page", "exam_set", "batch"],
        },
        "dimensions": {
            task: [
                {
                    "key": d.key,
                    "label": d.label,
                    "label_en": d.label_en,
                    "weight_ref_free": d.weight_ref_free,
                    "weight_gt": d.weight_gt,
                    "description": d.description,
                }
                for d in dims
            ]
            for task, dims in DIMENSIONS_BY_TASK.items()
        },
        "taxonomy": {
            task: [
                {
                    "code": s.code,
                    "group": s.group,
                    "group_label": s.group_label,
                    "name": s.name,
                    "default_severity": s.default_severity,
                    "dimension": s.dimension,
                    "default_root_cause": s.default_root_cause,
                    "veto_eligible": s.veto_eligible,
                    "description": s.description,
                    "suggested_operation": s.suggested_operation,
                }
                for s in specs
            ]
            for task, specs in TAXONOMY_BY_TASK.items()
        },
    }
