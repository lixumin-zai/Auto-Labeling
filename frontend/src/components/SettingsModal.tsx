import { useEffect, useState } from "react";
import { CheckCircle2, RefreshCw, X, XCircle } from "lucide-react";
import { fetchHealth, fetchModelCatalog } from "../api/client";
import type { HealthInfo, ModelCatalog, ProjectTask, Settings } from "../types/common";

type Props = {
  task: ProjectTask;
  settings: Settings;
  onSave: (next: Settings) => void;
  onClose: () => void;
};

export function SettingsModal({ task, settings, onSave, onClose }: Props) {
  const [draft, setDraft] = useState<Settings>(settings);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [healthErr, setHealthErr] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null);

  const checkBackend = async (cfg: Settings) => {
    setChecking(true);
    setHealthErr(null);
    try {
      const [h, m] = await Promise.all([fetchHealth(cfg), fetchModelCatalog(cfg)]);
      setHealth(h);
      setCatalog(m);
    } catch (err) {
      setHealth(null);
      setHealthErr(err instanceof Error ? err.message : "无法连接后端服务");
    } finally {
      setChecking(false);
    }
  };

  useEffect(() => {
    void checkBackend(draft);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const isQuestionDet = task === "question-det";

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h3 className="modal-title">
            {isQuestionDet ? "试卷框题 · 模型与存储设置" : "指代标注 · 模型与分割服务设置"}
          </h3>
          <button type="button" className="btn btn-icon btn-ghost" onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        <div className="modal-body">
          {/* Backend Connection & Local Storage Health */}
          <div className="card-box" style={{ background: "var(--bg-subtle)", marginBottom: 0 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                {health ? (
                  <CheckCircle2 size={16} color="var(--success)" />
                ) : (
                  <XCircle size={16} color="var(--danger)" />
                )}
                <div>
                  <div style={{ fontWeight: 600 }}>
                    {health ? `后端已就绪 (v${health.version})` : "后端未连接"}
                  </div>
                  <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                    {health
                      ? `存储：SQLite + 本地资源库 (${health.asset_storage}) · PDF 拆页：${health.pdf_import_available ? "可用" : "未安装 pdftoppm"}`
                      : healthErr || "请确认 uvicorn main:app --port 8174 已启动"}
                  </div>
                </div>
              </div>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => checkBackend(draft)}
                disabled={checking}
              >
                <RefreshCw size={12} />
                <span>检测</span>
              </button>
            </div>
            {health && (
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 8 }}>
                {isQuestionDet ? (
                  <span className={`badge ${health.question_det_configured ? "badge-success" : "badge-warning"}`}>
                    框题 VLM：{health.question_det_configured ? health.qdet_default_model : "待配置"}
                  </span>
                ) : (
                  <>
                    <span className={`badge ${health.refdet_configured ? "badge-success" : "badge-warning"}`}>
                      指代 VLM：{health.refdet_configured ? health.default_model : "待配置"}
                    </span>
                    <span className={`badge ${health.segment_image_configured ? "badge-success" : ""}`}>
                      文本分割：{health.segment_image_configured ? "已配置" : "未配置"}
                    </span>
                    <span className={`badge ${health.sam_configured ? "badge-success" : ""}`}>
                      SAM2：{health.sam_configured ? "已配置" : "未配置"}
                    </span>
                  </>
                )}
              </div>
            )}
          </div>

          <div>
            <label className="field-label">后端 API 地址</label>
            <input
              className="input mono"
              value={draft.apiUrl}
              onChange={(e) => setDraft({ ...draft, apiUrl: e.target.value })}
              placeholder="/api"
            />
          </div>

          <div className="form-grid">
            <div>
              <label className="field-label">
                {isQuestionDet ? "框题模型 Base URL（留空读取后端 .env）" : "指代模型 Base URL（留空读取后端 .env）"}
              </label>
              <input
                className="input mono"
                value={draft.refdetUrl}
                onChange={(e) => setDraft({ ...draft, refdetUrl: e.target.value })}
                placeholder="默认读取后端配置"
              />
            </div>
            <div>
              <label className="field-label">API Key（可选覆盖）</label>
              <input
                className="input mono"
                type="password"
                value={draft.refdetApiKey}
                onChange={(e) => setDraft({ ...draft, refdetApiKey: e.target.value })}
                placeholder="默认读取后端 .env"
              />
            </div>
          </div>

          <div className="form-grid">
            <div>
              <label className="field-label">主标注模型</label>
              <select
                className="select"
                value={draft.refdetModel}
                onChange={(e) => setDraft({ ...draft, refdetModel: e.target.value })}
              >
                <option value="">
                  跟随后端默认（{isQuestionDet ? health?.qdet_default_model ?? "doubao-seed-2-1-pro-260915" : health?.default_model ?? "doubao-seed-2-1-pro-260915"}）
                </option>
                {(catalog?.models ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label} ({m.id})
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="field-label">
                {isQuestionDet ? "Stage-2 独立质检复核模型（可选）" : "独立视觉裁判模型（可选）"}
              </label>
              <select
                className="select"
                value={draft.verifierModel}
                onChange={(e) => setDraft({ ...draft, verifierModel: e.target.value })}
              >
                <option value="">默认与主模型相同</option>
                {(catalog?.models ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label} ({m.id})
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Grounding-Only Segmentation Endpoints */}
          {!isQuestionDet && (
            <div className="form-grid">
              <div>
                <label className="field-label">SAM2 分割服务地址（仅指代标注）</label>
                <input
                  className="input mono"
                  value={draft.samUrl}
                  onChange={(e) => setDraft({ ...draft, samUrl: e.target.value })}
                  placeholder="默认读取 SGLANG_URL / SAM_SERVICE_URL"
                />
              </div>
              <div>
                <label className="field-label">文本分割服务地址（/segment/image）</label>
                <input
                  className="input mono"
                  value={draft.segmentImageUrl}
                  onChange={(e) => setDraft({ ...draft, segmentImageUrl: e.target.value })}
                  placeholder="默认读取 SEGMENT_IMAGE_URL"
                />
              </div>
            </div>
          )}

          <label className="check-row">
            <input
              type="checkbox"
              checked={draft.syncEnabled}
              onChange={(e) => setDraft({ ...draft, syncEnabled: e.target.checked })}
            />
            <span>自动同步到后端本地工作区库（SQLite + 独立图像资源目录，支持多项目与多套卷切换）</span>
          </label>
        </div>

        <div className="modal-footer">
          <button type="button" className="btn" onClick={onClose}>
            取消
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => {
              onSave(draft);
              onClose();
            }}
          >
            保存设置
          </button>
        </div>
      </div>
    </div>
  );
}
