"""Universal Diagram & Referring Detection (RefDet) Agent.

Supports nine explicit query forms for referring grounding / segmentation:
1. 点 (point)
2. 线 (line: segment / line / path)
3. 基础类别 (basic_category)
4. 文本指代 (text_ref)
5. 状态 (state)
6. 空间与方位 (spatial)
7. 序数 (ordinal)
8. 部件级指代 (part)
9. 无目标 / 拒识 (no_target)

Deprecated categories (excluded from generation): 外观属性 (pure attribute modifier), 功能与常识推理.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import re
import uuid
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, model_validator

QueryTypeKey = Literal[
    "point",
    "line",
    "basic_category",
    "text_ref",
    "state",
    "spatial",
    "ordinal",
    "part",
    "no_target",
]
QueryGeometry = Literal["point", "line", "region", "none"]
LineKind = Literal["segment", "line", "path"]


class QueryTypeSpec(BaseModel):
    key: QueryTypeKey
    label: str
    group: Literal["geometry", "region", "negative"]
    geometry: QueryGeometry
    description: str
    examples: list[str]
    expected_output: str


QUERY_TYPE_SPECS: tuple[QueryTypeSpec, ...] = (
    QueryTypeSpec(
        key="point",
        label="点",
        group="geometry",
        geometry="point",
        description="具体的点（几何顶点、交点、标注点、受力作用点等）",
        examples=["点A", "直线l与圆O的交点"],
        expected_output="输出精确的单个点坐标 [y, x]",
    ),
    QueryTypeSpec(
        key="line",
        label="线",
        group="geometry",
        geometry="line",
        description="线段（segment）、直线（line）或曲线路径（path）",
        examples=["线段AB", "直线l", "光线传播路径"],
        expected_output="标明 line_kind（segment/line/path）并输出有序点列 [[y1, x1], [y2, x2], ...]",
    ),
    QueryTypeSpec(
        key="basic_category",
        label="基础类别",
        group="region",
        geometry="region",
        description="物体通用名称或图中特定符号/文本",
        examples=["酒精灯", "电压表的文本U"],
        expected_output="覆盖图中该类别的全部实例（如所有酒精灯），或文本的最小包围盒",
    ),
    QueryTypeSpec(
        key="text_ref",
        label="文本指代",
        group="region",
        geometry="region",
        description="图中有明确文本/字母/数字标号指代的目标对象",
        examples=["小球A", "试管①"],
        expected_output="仅定位与该文本标号对应的具体目标",
    ),
    QueryTypeSpec(
        key="state",
        label="状态",
        group="region",
        geometry="region",
        description="物体当前所处的物理状态、盛装关系或正在发生的动作/受力",
        examples=["点燃的酒精灯", "正在滚动的小球", "被镊子夹住的木块"],
        expected_output="仅定位满足该物理状态、盛装关系或动作/受力条件的目标",
    ),
    QueryTypeSpec(
        key="spatial",
        label="空间与方位",
        group="region",
        geometry="region",
        description="绝对位置或与其他物体的相对方位，必须带有具体参照物",
        examples=["左边的小球", "小车上的方块"],
        expected_output="根据具体参照物与空间方位精确定位目标",
    ),
    QueryTypeSpec(
        key="ordinal",
        label="序数",
        group="region",
        geometry="region",
        description="空间排列顺序（第N个）或同类别中的特征对比（最……的）",
        examples=["从左数第二个试管", "最高的那支量筒"],
        expected_output="按指定排序方向或同类对比定位唯一对应目标",
    ),
    QueryTypeSpec(
        key="part",
        label="部件级指代",
        group="region",
        geometry="region",
        description="指向某个完整物体的特定局部组件",
        examples=["酒精灯的灯芯", "小车的轮子"],
        expected_output="仅分割/框选指定的局部部件，严禁包含物体的其余部分",
    ),
    QueryTypeSpec(
        key="no_target",
        label="无目标 / 拒识",
        group="negative",
        geometry="none",
        description="画面中根本不存在该物体，或属性/状态组合与图像矛盾",
        examples=["绿色的酒精灯", "显微镜（图中未出现）"],
        expected_output="targets 必须为空数组 []，不定位任何目标",
    ),
)

QUERY_SPEC_BY_KEY: dict[str, QueryTypeSpec] = {spec.key: spec for spec in QUERY_TYPE_SPECS}
QUERY_SPEC_BY_LABEL: dict[str, QueryTypeSpec] = {spec.label: spec for spec in QUERY_TYPE_SPECS}

STUDIO_COLORS: tuple[str, ...] = (
    "#10b981",
    "#f59e0b",
    "#6366f1",
    "#0ea5e9",
    "#ec4899",
    "#f97316",
    "#84cc16",
    "#a855f7",
)


def normalize_query_type(raw: str) -> QueryTypeSpec | None:
    cleaned = raw.strip()
    if cleaned in QUERY_SPEC_BY_KEY:
        return QUERY_SPEC_BY_KEY[cleaned]
    if cleaned in QUERY_SPEC_BY_LABEL:
        return QUERY_SPEC_BY_LABEL[cleaned]
    aliases: dict[str, QueryTypeKey] = {
        "点标注": "point",
        "线标注": "line",
        "线段": "line",
        "直线": "line",
        "曲线": "line",
        "基础类别指代": "basic_category",
        "文本": "text_ref",
        "状态与动作": "state",
        "状态动作": "state",
        "空间方位": "spatial",
        "序数指代": "ordinal",
        "部件": "part",
        "部件指代": "part",
        "无目标": "no_target",
        "拒识": "no_target",
        "无目标/拒识": "no_target",
    }
    key = aliases.get(cleaned.replace(" ", ""))
    return QUERY_SPEC_BY_KEY[key] if key else None


class RefDetTarget(BaseModel):
    """Normalized [0, 1000] target geometry for a RefDet query item."""

    label: str = Field(default="", description="目标简短名称（用于元素命名）")
    point: tuple[int, int] | None = Field(default=None, description="[y, x] in 0..1000")
    points: list[tuple[int, int]] | None = Field(
        default=None, description="Ordered [[y, x], ...] in 0..1000 for line/path"
    )
    line_kind: LineKind | None = Field(default=None, description="segment | line | path")
    bbox: tuple[int, int, int, int] | None = Field(
        default=None, description="[ymin, xmin, ymax, xmax] in 0..1000"
    )
    polygon: list[tuple[int, int]] | None = Field(
        default=None, description="Optional polygon [[y, x], ...] in 0..1000"
    )

    @model_validator(mode="after")
    def clamp_coordinates(self) -> RefDetTarget:
        def clamp(v: int | float) -> int:
            return max(0, min(1000, int(round(v))))

        if self.point is not None:
            self.point = (clamp(self.point[0]), clamp(self.point[1]))
        if self.points is not None:
            self.points = [(clamp(y), clamp(x)) for y, x in self.points]
        if self.bbox is not None:
            y1, x1, y2, x2 = (clamp(v) for v in self.bbox)
            self.bbox = (min(y1, y2), min(x1, x2), max(y1, y2), max(x1, x2))
        if self.polygon is not None:
            self.polygon = [(clamp(y), clamp(x)) for y, x in self.polygon]
        return self


class RefDetQueryItem(BaseModel):
    query_type: QueryTypeKey
    category: str
    query: str = Field(min_length=1, max_length=1000)
    targets: list[RefDetTarget] = Field(default_factory=list)
    rationale: str | None = None

    @model_validator(mode="after")
    def enforce_contract(self) -> RefDetQueryItem:
        spec = QUERY_SPEC_BY_KEY[self.query_type]
        self.category = spec.label
        if self.query_type == "no_target":
            self.targets = []
        elif self.query_type == "point":
            self.targets = [t for t in self.targets if t.point is not None]
        elif self.query_type == "line":
            valid: list[RefDetTarget] = []
            for t in self.targets:
                if t.points and len(t.points) >= 2:
                    if t.line_kind is None:
                        t.line_kind = "path" if len(t.points) > 2 else "segment"
                    valid.append(t)
            self.targets = valid
        else:
            self.targets = [
                t
                for t in self.targets
                if (t.polygon and len(t.polygon) >= 3)
                or (t.bbox is not None and t.bbox[2] > t.bbox[0] and t.bbox[3] > t.bbox[1])
            ]
        return self


class RefDetResult(BaseModel):
    items: list[RefDetQueryItem] = Field(default_factory=list)
    raw_text: str = ""

    def to_studio_annotations(
        self,
        image_width: int,
        image_height: int,
        color_offset: int = 0,
    ) -> dict[str, list[dict[str, Any]]]:
        """Convert normalized RefDet outputs into Grounding Studio elements & expressions."""
        elements: list[dict[str, Any]] = []
        expressions: list[dict[str, Any]] = []
        dedup_map: dict[str, str] = {}

        def to_px(y: int, x: int) -> dict[str, float]:
            return {
                "x": round((x / 1000.0) * image_width, 1),
                "y": round((y / 1000.0) * image_height, 1),
            }

        def shape_from_target(spec: QueryTypeSpec, target: RefDetTarget) -> dict[str, Any] | None:
            if spec.geometry == "point" and target.point is not None:
                return {
                    "kind": "point",
                    "operation": "add",
                    "points": [to_px(target.point[0], target.point[1])],
                }
            if spec.geometry == "line" and target.points and len(target.points) >= 2:
                return {
                    "kind": "line",
                    "operation": "add",
                    "lineKind": target.line_kind or ("path" if len(target.points) > 2 else "segment"),
                    "points": [to_px(y, x) for y, x in target.points],
                }
            if spec.geometry == "region":
                if target.polygon and len(target.polygon) >= 3:
                    return {
                        "kind": "polygon",
                        "operation": "add",
                        "points": [to_px(y, x) for y, x in target.polygon],
                    }
                if target.bbox is not None:
                    y1, x1, y2, x2 = target.bbox
                    if y2 > y1 and x2 > x1:
                        return {
                            "kind": "polygon",
                            "operation": "add",
                            "points": [
                                to_px(y1, x1),
                                to_px(y1, x2),
                                to_px(y2, x2),
                                to_px(y2, x1),
                            ],
                        }
            return None

        for item in self.items:
            spec = QUERY_SPEC_BY_KEY[item.query_type]
            linked_ids: list[str] = []

            if spec.geometry != "none":
                for idx, target in enumerate(item.targets):
                    shape = shape_from_target(spec, target)
                    if shape is None:
                        continue
                    sig = json.dumps(shape, sort_keys=True)
                    if sig in dedup_map:
                        el_id = dedup_map[sig]
                    else:
                        el_id = str(uuid.uuid4())
                        dedup_map[sig] = el_id
                        fallback_name = (
                            target.label.strip()
                            if target.label and target.label.strip()
                            else (item.query if len(item.targets) == 1 else f"{item.query} #{idx + 1}")
                        )
                        color = STUDIO_COLORS[(color_offset + len(elements)) % len(STUDIO_COLORS)]
                        elements.append(
                            {
                                "id": el_id,
                                "name": fallback_name[:40],
                                "color": color,
                                "visible": True,
                                "shapes": [shape],
                            }
                        )
                    if el_id not in linked_ids:
                        linked_ids.append(el_id)

                # Skip regional/geometry queries whose parsed targets were all invalid.
                if not linked_ids:
                    continue

            expressions.append(
                {
                    "id": str(uuid.uuid4()),
                    "text": item.query,
                    "category": spec.label,
                    "elementIds": linked_ids,
                }
            )

        return {"elements": elements, "expressions": expressions}


def build_system_prompt(query_types: list[QueryTypeKey] | None = None) -> str:
    active_specs = (
        [QUERY_SPEC_BY_KEY[k] for k in query_types if k in QUERY_SPEC_BY_KEY]
        if query_types
        else list(QUERY_TYPE_SPECS)
    )
    if not active_specs:
        active_specs = list(QUERY_TYPE_SPECS)

    spec_lines: list[str] = []
    for idx, spec in enumerate(active_specs, start=1):
        examples = "、".join(spec.examples)
        spec_lines.append(
            f"{idx}. **{spec.label} (`{spec.key}`)**\n"
            f"   - 定义：{spec.description}\n"
            f"   - 样例：{examples}\n"
            f"   - 预期输出：{spec.expected_output}"
        )

    return f"""# Role
你是一个面向全学科试题图表与自然场景的指代检测与分割（Referring Detection / Grounding）专家。你的任务是精准分析输入图像，严格按照指定的 Query 形式生成高质量指代查询与精确几何标注。

# Coordinate System
- 所有坐标均使用归一化整数坐标，范围 `0` 到 `1000`，左上角为 `(y=0, x=0)`，右下角为 `(y=1000, x=1000)`。
- 点坐标格式：`[y, x]`
- 线/路径格式：有序点列 `[[y1, x1], [y2, x2], ...]`，并指定 `line_kind`（`segment` 线段 / `line` 直线 / `path` 曲线）
- 区域包围盒格式：`[ymin, xmin, ymax, xmax]`（若轮廓清晰且非矩形，也可额外给出 `polygon`: `[[y1, x1], ...]`）

# Query 形式规范（严格遵守）
{chr(10).join(spec_lines)}

# 严格禁止与注意事项
1. **不再单独生成以下废弃类别**：
   - 不使用纯「外观属性」状语（如“白色的纱布”）作为独立类别；
   - 不使用「功能与常识推理」（如“用来加热的仪器”“用于测量电流的仪表”“最重的小球”）。
2. **基础类别完整性**：若 Query 为基础类别（如“酒精灯”），`targets` 必须包含图中**全部**该类实例；若是文本（如“电压表的文本U”），需框选该文本的最小包围盒。
3. **空间与方位参照物**：空间方位类 Query 必须包含明确参照物或画面方位（如“左边的小球”“小车上的方块”）。
4. **部件级指代边界**：`part` 类 Query 必须**仅框选/分割指定的局部部件**（如“酒精灯的灯芯”“小车的轮子”），严禁把整件物体包含进去。
5. **无目标 / 拒识**：`no_target` 类 Query 必须构造图中实际不存在的物体或矛盾的属性组合，且 `targets` 必须为 `[]`。

# Output Format
仅输出合法 JSON（不要输出解释性前后缀），格式如下：
```json
{{
  "items": [
    {{
      "query_type": "point",
      "query": "点A",
      "targets": [{{"label": "点A", "point": [320, 480]}}]
    }},
    {{
      "query_type": "line",
      "query": "线段AB",
      "targets": [{{"label": "线段AB", "line_kind": "segment", "points": [[320, 480], [320, 760]]}}]
    }},
    {{
      "query_type": "basic_category",
      "query": "酒精灯",
      "targets": [
        {{"label": "酒精灯 1", "bbox": [410, 120, 740, 290]}},
        {{"label": "酒精灯 2", "bbox": [415, 520, 745, 690]}}
      ]
    }},
    {{
      "query_type": "part",
      "query": "酒精灯的灯芯",
      "targets": [{{"label": "酒精灯灯芯", "bbox": [410, 195, 470, 220]}}]
    }},
    {{
      "query_type": "no_target",
      "query": "显微镜",
      "targets": []
    }}
  ]
}}
```"""


def _extract_json_payload(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Model output does not contain valid JSON object")
        data = json.loads(cleaned[start : end + 1])

    if isinstance(data, list):
        return {"items": data}
    if not isinstance(data, dict):
        raise ValueError("Model output JSON must be an object or array")
    return data


def parse_refdet_response(raw_text: str) -> RefDetResult:
    """Parse VLM JSON response into validated RefDetResult."""
    payload = _extract_json_payload(raw_text)
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        raise ValueError("RefDet JSON response must include an 'items' list")

    items: list[RefDetQueryItem] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        raw_type = str(entry.get("query_type") or entry.get("category") or "").strip()
        spec = normalize_query_type(raw_type)
        if spec is None:
            continue
        query_text = str(entry.get("query") or entry.get("text") or "").strip()
        if not query_text:
            continue
        raw_targets = entry.get("targets")
        targets: list[RefDetTarget] = []
        if isinstance(raw_targets, list):
            for t in raw_targets:
                if not isinstance(t, dict):
                    continue
                try:
                    targets.append(RefDetTarget.model_validate(t))
                except Exception:
                    continue
        item = RefDetQueryItem(
            query_type=spec.key,
            category=spec.label,
            query=query_text,
            targets=targets,
            rationale=entry.get("rationale") if isinstance(entry.get("rationale"), str) else None,
        )
        # Keep no_target always; keep others only if they have >=1 valid target
        if item.query_type == "no_target" or item.targets:
            items.append(item)

    return RefDetResult(items=items, raw_text=raw_text)


def _to_image_url(image: str | Path) -> str:
    if isinstance(image, Path) or (
        isinstance(image, str)
        and not image.startswith(("data:image/", "http://", "https://"))
    ):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        mime, _ = mimetypes.guess_type(path.name)
        mime = mime or "image/jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"
    return image


class RefDetAgent:
    """OpenAI-compatible multimodal RefDet agent supporting all 9 query forms."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "gpt-4o",
        timeout: float = 90.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.system_prompt = build_system_prompt()

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _build_payload(
        self,
        image: str | Path,
        query_types: list[QueryTypeKey] | None = None,
        extra_instruction: str = "",
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        image_url = _to_image_url(image)
        system_prompt = build_system_prompt(query_types)
        selected_labels = (
            [QUERY_SPEC_BY_KEY[k].label for k in query_types if k in QUERY_SPEC_BY_KEY]
            if query_types
            else [spec.label for spec in QUERY_TYPE_SPECS]
        )
        user_text = (
            f"请分析这张图像，围绕以下 Query 形式生成高质量指代标注：{', '.join(selected_labels)}。"
            "对于图中不适用的形式可以省略；若包含“无目标 / 拒识”，请至少给出 1–2 条合理的拒识样本（targets 为 []）。"
        )
        if extra_instruction.strip():
            user_text = f"{user_text}\n补充要求：{extra_instruction.strip()}"

        return {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                },
            ],
        }

    def _extract_message_content(self, body: dict[str, Any]) -> str:
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Upstream RefDet response missing 'choices'")
        message = choices[0].get("message", {})
        content = message.get("content", "")
        if isinstance(content, list):
            return "\n".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return str(content)

    def detect(
        self,
        image: str | Path,
        query_types: list[QueryTypeKey] | None = None,
        extra_instruction: str = "",
        temperature: float = 0.2,
    ) -> RefDetResult:
        payload = self._build_payload(image, query_types, extra_instruction, temperature)
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(self._endpoint(), json=payload, headers=self._headers())
            response.raise_for_status()
            raw_text = self._extract_message_content(response.json())
        return parse_refdet_response(raw_text)

    async def adetect(
        self,
        image: str | Path,
        query_types: list[QueryTypeKey] | None = None,
        extra_instruction: str = "",
        temperature: float = 0.2,
    ) -> RefDetResult:
        payload = self._build_payload(image, query_types, extra_instruction, temperature)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(self._endpoint(), json=payload, headers=self._headers())
            response.raise_for_status()
            raw_text = self._extract_message_content(response.json())
        return parse_refdet_response(raw_text)

    def __call__(
        self,
        image: str | Path,
        query_types: list[QueryTypeKey] | None = None,
        extra_instruction: str = "",
        temperature: float = 0.2,
    ) -> RefDetResult:
        return self.detect(image, query_types, extra_instruction, temperature)


if __name__ == "__main__":
    import os
    import sys

    agent = RefDetAgent(
        base_url=os.getenv("REFDET_BASE_URL", "https://api.openai.com/v1"),
        api_key=os.getenv("REFDET_API_KEY", ""),
        model=os.getenv("REFDET_MODEL", "gpt-4o"),
    )
    if len(sys.argv) > 1:
        res = agent(sys.argv[1])
        print(res.model_dump_json(indent=2))
    else:
        print(agent.system_prompt)
