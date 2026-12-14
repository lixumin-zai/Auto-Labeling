import { useEffect, useRef, useState } from "react";
import { createDemo, loadProject, saveProject, validateProject } from "./model";
import type { Project, ProjectTask } from "./model";
import { unpackProject } from "./questions";
import { getSettings, requestAPI } from "./services";

type History = { project: Project; past: Project[]; future: Project[] };
type SaveStatus = "saved" | "saving" | "error" | "sync-error" | "local";

function createQuestionDemo(): Project {
  const canvas = document.createElement("canvas");
  canvas.width = 1000;
  canvas.height = 1280;
  const context = canvas.getContext("2d")!;
  context.fillStyle = "white";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "#202124";
  context.font = "bold 42px sans-serif";
  context.fillText("数学练习卷", 390, 112);
  context.font = "28px sans-serif";
  context.fillText("姓名 ______________          班级 ______________", 100, 185);
  context.fillRect(95, 225, 810, 2);
  context.fillText("1. 计算下列各式。", 100, 310);
  context.fillText("（1）  36 × 25 + 100                         （2）  81 ÷ 9 − 3", 105, 390);
  context.fillText("2. 一个长方形的周长是 30 厘米，长是 9 厘米。", 100, 580);
  context.fillText("    它的面积是多少平方厘米？", 100, 636);
  context.fillText("3. 观察下图，写出阴影部分占整个图形的几分之几。", 100, 855);
  context.fillStyle = "#c2c7ce";
  context.fillRect(142, 908, 174, 116);
  context.lineWidth = 2;
  for (let index = 0; index < 5; index++) context.strokeRect(142 + index * 58, 908, 58, 116);
  return { version: 1, task: "question-det", name: "数学练习卷", images: [{
    id: "question-example", name: "数学练习卷.png", src: canvas.toDataURL(),
    width: canvas.width, height: canvas.height, status: "pending", elements: [], expressions: [],
  }] };
}

export function projectForTask(value: unknown, task: ProjectTask): Project {
  if (!validateProject(value)) throw new Error("项目格式无效，请导入完整的 project.json。");
  if (value.task && value.task !== task) throw new Error("项目属于另一项任务，请切换工作台后导入。");
  const project = unpackProject(value);
  if (task === "question-det") {
    if (!project.questionDocument && !value.task) throw new Error("此项目没有题框文档，请在指代标注中导入。");
    if (value.task && project.images.some((image) => image.elements.length || image.expressions.length)) {
      throw new Error("框题项目包含指代标注，请检查项目文件。");
    }
    return { ...project, task, images: project.images.map((image) => ({
      ...image, status: "pending", description: "", elements: [], expressions: [],
      cost: value.task || value.questionProjection ? image.cost : undefined,
    })) };
  }
  if (value.questionProjection || (value.task && project.questionDocument)) {
    throw new Error("此文件包含题框文档，请在试卷框题中导入。");
  }
  return { version: 1, task, name: project.name, images: project.images };
}

async function restoreProject(task: ProjectTask) {
  const saved = await loadProject(task);
  if (saved) return projectForTask(saved, task);
  const legacy = await loadProject("current");
  if (!legacy || (legacy.task && legacy.task !== task)) return;
  if (task === "question-det" ? !legacy.questionDocument : legacy.questionProjection) return;
  return projectForTask(legacy, task);
}

export function useWorkspace(task: ProjectTask) {
  const [settings, setSettings] = useState(() => getSettings(task));
  const [history, setHistory] = useState<History>(() => ({
    project: task === "question-det" ? createQuestionDemo() : { ...createDemo(), task },
    past: [], future: [],
  }));
  const [currentId, setCurrentId] = useState(history.project.images[0].id);
  const [ready, setReady] = useState(false);
  const [saveStatus, setSaveStatus] = useState<SaveStatus>("local");
  const saveQueue = useRef(Promise.resolve());
  const previous = useRef({ project: history.project, settings });

  useEffect(() => {
    let active = true;
    restoreProject(task).then((project) => {
      if (!active || !project) return;
      previous.current.project = project;
      setHistory({ project, past: [], future: [] });
      setCurrentId(project.images[0].id);
    }).catch(() => {
      if (active) setSaveStatus("error");
    }).finally(() => { if (active) setReady(true); });
    return () => { active = false; };
  }, [task]);

  const { project } = history;
  useEffect(() => {
    if (!ready || (previous.current.project === project && previous.current.settings === settings)) return;
    previous.current = { project, settings };
    setSaveStatus("saving");
    let cancelled = false;
    const timer = setTimeout(() => {
      saveQueue.current = saveQueue.current.then(async () => {
        if (cancelled) return;
        try {
          await saveProject(task, project);
        } catch {
          if (!cancelled) setSaveStatus("error");
          return;
        }
        if (settings.syncEnabled) {
          try {
            await requestAPI(settings, `/projects/${task}`, { method: "PUT", body: JSON.stringify(project) });
          } catch {
            if (!cancelled) setSaveStatus("sync-error");
            return;
          }
        }
        if (!cancelled) setSaveStatus("saved");
      });
    }, 650);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [task, project, ready, settings]);

  return { task, history, setHistory, settings, setSettings, currentId, setCurrentId, saveStatus, ready };
}
