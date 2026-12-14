import { X } from "lucide-react";
import type { ProjectTask } from "../types/common";

export function HelpModal({ task, onClose }: { task: ProjectTask; onClose: () => void }) {
  const isQuestionDet = task === "question-det";
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card modal-sm" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h3 className="modal-title">{isQuestionDet ? "试卷框题 · 操作与快捷键" : "指代标注 · 操作与快捷键"}</h3>
          <button type="button" className="btn btn-icon btn-ghost" onClick={onClose}>
            <X size={16} />
          </button>
        </div>
        <div className="modal-body" style={{ fontSize: 12.5 }}>
          <div className="card-box" style={{ marginBottom: 0 }}>
            <div style={{ fontWeight: 600, marginBottom: 6 }}>画布与编辑快捷键</div>
            <div style={{ display: "grid", gridTemplateColumns: "110px 1fr", rowGap: 6, color: "var(--text-secondary)" }}>
              <span className="mono">V</span><span>选择 / 拖拽多边形顶点</span>
              <span className="mono">P</span><span>多边形绘制（双击或回车闭合，Esc 取消）</span>
              {!isQuestionDet && (
                <>
                  <span className="mono">O / L</span><span>点标注 / 线路径标注</span>
                  <span className="mono">B / E</span><span>画笔添加 / 橡皮擦除</span>
                </>
              )}
              <span className="mono">H / 空格拖拽</span><span>平移画布</span>
              <span className="mono">滚轮 / 0</span><span>以光标为中心缩放 / 适配画布</span>
              <span className="mono">⌘/Ctrl + Z</span><span>撤销 · ⌘/Ctrl + Shift + Z 重做</span>
              <span className="mono">Delete</span><span>删除选中{isQuestionDet ? "题框区域" : "图元"}</span>
            </div>
          </div>

          <div className="card-box" style={{ marginBottom: 0 }}>
            <div style={{ fontWeight: 600, marginBottom: 6 }}>
              {isQuestionDet ? "套卷（Exam Set）工作流说明" : "指代分割双任务隔离说明"}
            </div>
            <p style={{ margin: 0, color: "var(--text-secondary)" }}>
              {isQuestionDet
                ? "试卷框题严格以「套卷」为单位管理多张有序页面：左侧可切换/新建多套试卷、拖拽或按钮调整页序、批量导入图片或 PDF；顶部工具栏可一键切换 Fine（13 类细粒度多边形）与 Macro（大题宏框）视图；右侧支持区域属性编辑、显式关系增删及整套结构+像素漏框审计。"
                : "指代标注工作台独立管理多项目与多图像资源，支持 10 类显式 Query（含独立「文本」类别与物体内部细粒度部件）、防遮挡标签与悬停聚焦降噪；自动标注支持单图与多图批量进入后台任务中心异步执行，不阻塞当前标绘。"}
            </p>
          </div>
        </div>
        <div className="modal-footer">
          <button type="button" className="btn btn-primary" onClick={onClose}>
            知道了
          </button>
        </div>
      </div>
    </div>
  );
}
