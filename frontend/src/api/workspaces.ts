import type { ProjectTask, Settings, WorkspaceSummary } from "../types/common";
import type { Project } from "../types/grounding";
import { requestAPI } from "./client";

export type WorkspaceRecord = {
  id: string;
  task: ProjectTask;
  name: string;
  version: number;
  created_at: string;
  updated_at: string;
  summary: WorkspaceSummary;
  project: Project;
};

export async function listWorkspaces(
  settings: Settings,
  task: ProjectTask,
): Promise<WorkspaceSummary[]> {
  const body = await requestAPI<{ workspaces: WorkspaceSummary[] }>(
    settings,
    `/workspaces?task=${encodeURIComponent(task)}`,
    { method: "GET" },
    15000,
  );
  return body.workspaces ?? [];
}

export async function createWorkspace(
  settings: Settings,
  payload: { task: ProjectTask; name?: string; project?: Project },
): Promise<WorkspaceRecord> {
  return requestAPI<WorkspaceRecord>(
    settings,
    "/workspaces",
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
    60000,
  );
}

export async function getWorkspace(
  settings: Settings,
  workspaceId: string,
): Promise<WorkspaceRecord> {
  return requestAPI<WorkspaceRecord>(
    settings,
    `/workspaces/${encodeURIComponent(workspaceId)}`,
    { method: "GET" },
    30000,
  );
}

export async function saveWorkspace(
  settings: Settings,
  workspaceId: string,
  project: Project,
): Promise<WorkspaceRecord> {
  return requestAPI<WorkspaceRecord>(
    settings,
    `/workspaces/${encodeURIComponent(workspaceId)}`,
    {
      method: "PUT",
      body: JSON.stringify(project),
    },
    60000,
  );
}

export async function deleteWorkspace(
  settings: Settings,
  workspaceId: string,
): Promise<void> {
  await requestAPI(
    settings,
    `/workspaces/${encodeURIComponent(workspaceId)}`,
    { method: "DELETE" },
    15000,
  );
}
