import { useEffect, useState } from "react";
import { Sparkles, X } from "lucide-react";
import { fetchModelCatalog } from "../../api/client";
import type { ModelCatalog, Settings } from "../../types/common";
import type { GroundingRunConfig, ImageRecord, QueryTypeKey } from "../../types/grounding";
import { QUERY_TYPES } from "../../types/grounding";

type Props = {
  settings: Settings;
  targetImages: ImageRecord[];
  onStartJob: (config: GroundingRunConfig) => Promise<void>;
  onClose: () => void;
};

export function GroundingRunModal({ settings, targetImages, onStartJob, onClose }: Props) {
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null);
  const [model, setModel] = useState(settings.refdetModel);
  const [verifierModel, setVerifierModel] = useState(settings.verifierModel);
  const [queryTypes, setQueryTypes] = useState<QueryTypeKey[]>(QUERY_TYPES.map((q) => q.key));
  const [maxQueries, setMaxQueries] = useState(24);
  const [maxTurns, setMaxTurns] = useState(12);
  const [maxCostCny, setMaxCostCny] = useState(1.0);
  const [enableSegmentImage, setEnableSegmentImage] = useState(true);
  const [enableSam2, setEnableSam2] = useState(true);
  const [enableCodeExec, setEnableCodeExec] = useState(true);
  const [enableVisualInspect, setEnableVisualInspect] = useState(true);
  const [enableIndependentVerify, setEnableIndependentVerify] = useState(false);
  const [extraInstruction, setExtraInstruction] = useState("");
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    void fetchModelCatalog(settings).then(setCatalog);
  }, [settings]);

  const toggleType = (key: QueryTypeKey) => {
    setQueryTypes((prev) =>
      prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key],
    );
  };

  const handleSubmit = async () => {
    setSubmitting(true);
    try {
      await onStartJob({
        model,
        verifierModel,
        queryTypes,
        extraInstruction,
        maxQueries,
        maxTurns,
        maxCostCny,
        enableSam2,
        enableSegmentImage,
        enableCodeExec,
        enableVisualInspect,
        enableIndependentVerify,
      });
      onClose();
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <h3 className="modal-title">
              指代自动标注（{targetImages.length === 1 ? targetImages[0].name : `批量 ${targetImages.length} 张图`}）
            </h3>
            <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>
              提交至后台任务队列异步执行，含子进程隔离 Python 沙箱与防遮挡分层验收
            </div>
          </div>
          <button type="button" className="btn btn-icon btn-ghost" onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        <div className="modal-body">
          <div className="form-grid">
            <div>
              <label className="field-label">主标注模型</label>
              <select className="select" value={model} onChange={(e) => setModel(e.target.value)}>
                <option value="">默认 ({catalog?.default_model ?? "doubao-seed-2-1-pro-260915"})</option>
                {(catalog?.models ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label} ({m.id})
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="field-label">独立视觉裁判模型（开启下方复核时生效）</label>
              <select className="select" value={verifierModel} onChange={(e) => setVerifierModel(e.target.value)}>
                <option value="">与主模型一致</option>
                {(catalog?.models ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label} ({m.id})
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div>
            <label className="field-label">启用的 Query 类型（10 类）</label>
            <div className="filter-pills">
              {QUERY_TYPES.map((q) => (
                <button
                  key={q.key}
                  type="button"
                  className={`filter-pill ${queryTypes.includes(q.key) ? "active" : ""}`}
                  onClick={() => toggleType(q.key)}
                >
                  {q.label}
                </button>
              ))}
            </div>
          </div>

          <div className="card-box" style={{ background: "var(--bg-subtle)", marginBottom: 0 }}>
            <div style={{ fontWeight: 600, fontSize: 12, marginBottom: 8 }}>工具与质检选项</div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
              <label className="check-row">
                <input type="checkbox" checked={enableSegmentImage} onChange={(e) => setEnableSegmentImage(e.target.checked)} />
                <span>启用文本分割服务 (/segment/image)</span>
              </label>
              <label className="check-row">
                <input type="checkbox" checked={enableSam2} onChange={(e) => setEnableSam2(e.target.checked)} />
                <span>启用 SAM2 框提示精分</span>
              </label>
              <label className="check-row">
                <input type="checkbox" checked={enableCodeExec} onChange={(e) => setEnableCodeExec(e.target.checked)} />
                <span>启用子进程隔离 Python 视觉工作台</span>
              </label>
              <label className="check-row">
                <input type="checkbox" checked={enableVisualInspect} onChange={(e) => setEnableVisualInspect(e.target.checked)} />
                <span>启用防遮挡叠加与分层核验</span>
              </label>
              <label className="check-row" style={{ gridColumn: "1 / -1" }}>
                <input
                  type="checkbox"
                  checked={enableIndependentVerify}
                  onChange={(e) => setEnableIndependentVerify(e.target.checked)}
                />
                <span>启用独立裁判 VLM 终审（对照原图 + 叠加图 + 分层图二次质检）</span>
              </label>
            </div>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10 }}>
            <div>
              <label className="field-label">单图 Query 上限</label>
              <input
                type="number"
                className="input mono"
                min={1}
                max={80}
                value={maxQueries}
                onChange={(e) => setMaxQueries(Math.max(1, Math.min(80, Number(e.target.value))))}
              />
            </div>
            <div>
              <label className="field-label">最大推理轮次</label>
              <input
                type="number"
                className="input mono"
                min={2}
                max={30}
                value={maxTurns}
                onChange={(e) => setMaxTurns(Math.max(2, Math.min(30, Number(e.target.value))))}
              />
            </div>
            <div>
              <label className="field-label">单图预算上限 (CNY)</label>
              <input
                type="number"
                step={0.2}
                className="input mono"
                min={0.05}
                max={50}
                value={maxCostCny}
                onChange={(e) => setMaxCostCny(Math.max(0.05, Number(e.target.value)))}
              />
            </div>
          </div>

          <div>
            <label className="field-label">附加指令（可选）</label>
            <textarea
              className="textarea"
              value={extraInstruction}
              onChange={(e) => setExtraInstruction(e.target.value)}
              placeholder="例如：重点召回电流表接线柱、开关刀片、电池正负极与标号文字。"
            />
          </div>
        </div>

        <div className="modal-footer">
          <button type="button" className="btn" onClick={onClose}>
            取消
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={submitting || targetImages.length === 0 || queryTypes.length === 0}
            onClick={() => void handleSubmit()}
          >
            <Sparkles size={14} />
            <span>{submitting ? "正在提交任务…" : "提交到后台任务队列"}</span>
          </button>
        </div>
      </div>
    </div>
  );
}
