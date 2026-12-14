import { useEffect, useState } from "react";
import { Sparkles, X } from "lucide-react";
import { fetchModelCatalog } from "../../api/client";
import type { ModelCatalog, Settings } from "../../types/common";
import type { Project } from "../../types/grounding";
import type { QuestionDetPolicy } from "../../types/questionDet";
import { DEFAULT_QUESTION_DET_POLICY } from "../../types/questionDet";

type Props = {
  settings: Settings;
  project: Project;
  onStartJob: (options: {
    policy: QuestionDetPolicy;
    extraInstruction: string;
    maxRepairTurns: number;
    concurrency: number;
    maxCostCny: number;
    alwaysVerifyPageBoundaries: boolean;
    enablePixelAudit: boolean;
    model: string;
    verifierModel: string;
  }) => Promise<void>;
  onClose: () => void;
};

export function QuestionDetRunModal({ settings, project, onStartJob, onClose }: Props) {
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null);
  const [model, setModel] = useState(settings.refdetModel);
  const [verifierModel, setVerifierModel] = useState(settings.verifierModel);
  const [policy, setPolicy] = useState<QuestionDetPolicy>(
    project.questionDocument?.policy ?? DEFAULT_QUESTION_DET_POLICY,
  );
  const [maxRepairTurns, setMaxRepairTurns] = useState(1);
  const [concurrency, setConcurrency] = useState(2);
  const [maxCostCny, setMaxCostCny] = useState(3.0);
  const [alwaysVerifyBoundaries, setAlwaysVerifyBoundaries] = useState(false);
  const [enablePixelAudit, setEnablePixelAudit] = useState(true);
  const [extraInstruction, setExtraInstruction] = useState("");
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    void fetchModelCatalog(settings).then(setCatalog);
  }, [settings]);

  const handleSubmit = async () => {
    setSubmitting(true);
    try {
      await onStartJob({
        policy,
        extraInstruction,
        maxRepairTurns,
        concurrency,
        maxCostCny,
        alwaysVerifyPageBoundaries: alwaysVerifyBoundaries,
        enablePixelAudit,
        model,
        verifierModel,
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
            <h3 className="modal-title">整套试卷自动框题（5 阶段后台流水线）</h3>
            <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>
              套卷：{project.name}（共 {project.images.length} 页）· 提交后在后台持续运行，不阻塞编辑
            </div>
          </div>
          <button type="button" className="btn btn-icon btn-ghost" onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        <div className="modal-body">
          <div className="form-grid">
            <div>
              <label className="field-label">主检测模型（Stage 1/3）</label>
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
              <label className="field-label">Stage-2 独立视觉复核模型（推荐异构复核）</label>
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

          <div className="card-box" style={{ background: "var(--bg-subtle)", marginBottom: 0 }}>
            <div style={{ fontWeight: 600, fontSize: 12, marginBottom: 8 }}>细粒度框题策略</div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
              {(
                [
                  ["split_sub_questions", "拆分小题 (sub_question)"],
                  ["split_handwriting", "手写解答独立拆类"],
                  ["split_shared_materials", "公共题干 / 完形材料拆分绑定"],
                  ["include_examples", "包含例题 / 典例"],
                  ["include_printed_solutions", "包含印刷解析并绑定"],
                  ["enable_cross_page", "启用跨页续接与缺页防护"],
                ] as const
              ).map(([key, label]) => (
                <label key={key} className="check-row">
                  <input
                    type="checkbox"
                    checked={policy[key]}
                    onChange={(e) => setPolicy({ ...policy, [key]: e.target.checked })}
                  />
                  <span>{label}</span>
                </label>
              ))}
              <label className="check-row">
                <input
                  type="checkbox"
                  checked={enablePixelAudit}
                  onChange={(e) => setEnablePixelAudit(e.target.checked)}
                />
                <span>启用像素漏框 / 留白 / 裁切审计</span>
              </label>
              <label className="check-row">
                <input
                  type="checkbox"
                  checked={alwaysVerifyBoundaries}
                  onChange={(e) => setAlwaysVerifyBoundaries(e.target.checked)}
                />
                <span>强制逐对核验全部相邻页边界</span>
              </label>
            </div>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10 }}>
            <div>
              <label className="field-label">视觉自修轮次 (0-3)</label>
              <input
                type="number"
                className="input mono"
                min={0}
                max={3}
                value={maxRepairTurns}
                onChange={(e) => setMaxRepairTurns(Math.max(0, Math.min(3, Number(e.target.value))))}
              />
            </div>
            <div>
              <label className="field-label">并发页数 (1-6)</label>
              <input
                type="number"
                className="input mono"
                min={1}
                max={6}
                value={concurrency}
                onChange={(e) => setConcurrency(Math.max(1, Math.min(6, Number(e.target.value))))}
              />
            </div>
            <div>
              <label className="field-label">单套预算上限 (CNY)</label>
              <input
                type="number"
                step={0.5}
                className="input mono"
                min={0.1}
                max={100}
                value={maxCostCny}
                onChange={(e) => setMaxCostCny(Math.max(0.1, Number(e.target.value)))}
              />
            </div>
          </div>

          <div>
            <label className="field-label">附加提示（可选，如学科特征、忽略水印等）</label>
            <textarea
              className="textarea"
              value={extraInstruction}
              onChange={(e) => setExtraInstruction(e.target.value)}
              placeholder="例如：本套为初中物理双栏卷，注意分离电路图与手写草稿。"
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
            disabled={submitting || project.images.length === 0}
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
