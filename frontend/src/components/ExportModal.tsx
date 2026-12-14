import { useState } from "react";
import { Download, X } from "lucide-react";
import type { ProjectTask } from "../types/common";
import type { Project } from "../types/grounding";
import { exportProject } from "../utils/export";

type Props = {
  task: ProjectTask;
  project: Project;
  onClose: () => void;
  onNotify: (tone: "success" | "error", text: string) => void;
};

export function ExportModal({ task, project, onClose, onNotify }: Props) {
  const [format, setFormat] = useState<"zip" | "json" | "questions-json">("zip");
  const [includeMasks, setIncludeMasks] = useState(true);
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const isQuestionDet = task === "question-det";

  const handleExport = async () => {
    setError(null);
    setProgress(5);
    try {
      await exportProject(project, format, includeMasks, setProgress);
      onNotify("success", "导出完成，已开始下载文件");
      onClose();
    } catch (err) {
      const msg = err instanceof Error ? err.message : "导出失败";
      setError(msg);
      setProgress(null);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card modal-sm" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h3 className="modal-title">{isQuestionDet ? "导出整套试卷标注" : "导出指代标注数据包"}</h3>
          <button type="button" className="btn btn-icon btn-ghost" onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        <div className="modal-body">
          <div style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
            当前{isQuestionDet ? "套卷" : "项目"}：<strong>{project.name}</strong>（共{" "}
            <span className="mono">{project.images.length}</span> {isQuestionDet ? "页" : "张图"}）
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <label className="card-box" style={{ cursor: "pointer", marginBottom: 0 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <input
                  type="radio"
                  checked={format === "zip"}
                  onChange={() => setFormat("zip")}
                />
                <div>
                  <div style={{ fontWeight: 600 }}>
                    {isQuestionDet ? "完整套卷 ZIP（project.json + questions.json）" : "完整数据集 ZIP（annotations.json + masks/ + project.json）"}
                  </div>
                  <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                    {isQuestionDet
                      ? "嵌入多页原图，可直接复原或交付下游训练/评测"
                      : "包含可导回的 project.json、标注 JSON 与原分辨率二值掩码"}
                  </div>
                </div>
              </div>
            </label>

            <label className="card-box" style={{ cursor: "pointer", marginBottom: 0 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <input
                  type="radio"
                  checked={format === "json"}
                  onChange={() => setFormat("json")}
                />
                <div>
                  <div style={{ fontWeight: 600 }}>便携项目文件（project.json）</div>
                  <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                    自动内联图像资源，支持在其他机器一键导回平台
                  </div>
                </div>
              </div>
            </label>

            {isQuestionDet && (
              <label className="card-box" style={{ cursor: "pointer", marginBottom: 0 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <input
                    type="radio"
                    checked={format === "questions-json"}
                    onChange={() => setFormat("questions-json")}
                  />
                  <div>
                    <div style={{ fontWeight: 600 }}>纯结构化题框文档（questions.json）</div>
                    <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                      不含图片 Base64，仅含 13 类多边形、8 类关系边与实体树
                    </div>
                  </div>
                </div>
              </label>
            )}
          </div>

          {!isQuestionDet && format === "zip" && (
            <label className="check-row">
              <input
                type="checkbox"
                checked={includeMasks}
                onChange={(e) => setIncludeMasks(e.target.checked)}
              />
              <span>包含每个图元的原分辨率二值 PNG 掩码（masks/）</span>
            </label>
          )}

          {progress !== null && (
            <div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${progress}%` }} />
              </div>
              <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 4 }}>
                正在打包导出… {progress}%
              </div>
            </div>
          )}

          {error && (
            <div className="badge badge-danger" style={{ padding: "6px 10px", borderRadius: 8 }}>
              {error}
            </div>
          )}
        </div>

        <div className="modal-footer">
          <button type="button" className="btn" onClick={onClose}>
            取消
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={progress !== null || project.images.length === 0}
            onClick={handleExport}
          >
            <Download size={14} />
            <span>开始导出</span>
          </button>
        </div>
      </div>
    </div>
  );
}
