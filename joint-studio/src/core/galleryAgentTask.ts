import type { AppDataStore } from "./appData.js";
import type { GalleryAgentProgress } from "./galleryAgentProgress.js";

export const APP_DATA_AGENT_TASKS = "tasks/gallery-agent.json";

export type GalleryAgentTaskState = "running" | "paused" | "done" | "error";

export interface GalleryAgentTask {
  id: string;
  agentId: string;
  agentLabel: string;
  topologyKey: string;
  state: GalleryAgentTaskState;
  phase: GalleryAgentProgress["phase"] | "paused";
  message: string;
  createdAt: string;
  updatedAt: string;
  accepted: number;
  rejected: number;
  added: number;
  tooWeak: number;
  error?: string;
  slow?: boolean;
}

export function createGalleryAgentTask(input: {
  id: string;
  agentId: string;
  agentLabel: string;
  topologyKey: string;
  message: string;
  slow?: boolean;
}): GalleryAgentTask {
  const now = new Date().toISOString();
  return {
    id: input.id,
    agentId: input.agentId,
    agentLabel: input.agentLabel,
    topologyKey: input.topologyKey,
    state: "running",
    phase: "sending",
    message: input.message,
    createdAt: now,
    updatedAt: now,
    accepted: 0,
    rejected: 0,
    added: 0,
    tooWeak: 0,
    slow: input.slow,
  };
}

export function patchGalleryAgentTask(
  task: GalleryAgentTask,
  patch: Partial<Omit<GalleryAgentTask, "id" | "createdAt">>,
): GalleryAgentTask {
  return { ...task, ...patch, updatedAt: new Date().toISOString() };
}

export function pauseRunningTasks(tasks: GalleryAgentTask[]): GalleryAgentTask[] {
  return tasks.map((task) =>
    task.state === "running"
      ? patchGalleryAgentTask(task, {
          state: "paused",
          phase: "paused",
          message: "Paused after reload. Resume to continue.",
          slow: false,
        })
      : task,
  );
}

export function isAbortError(err: unknown): boolean {
  if (!(err instanceof Error)) return false;
  return err.name === "AbortError" || /aborted|AbortError/i.test(err.message);
}

/**
 * True when Stop/Cancel aborted this planner turn.
 * A lone AbortError from the provider is not Stop — that must surface as an error,
 * not a Resume checkpoint with no explanation.
 */
export function isPlannerStopAbort(err: unknown, signal?: AbortSignal): boolean {
  return Boolean(signal?.aborted) && isAbortError(err);
}

export function abortError(): Error {
  const err = new Error("Aborted");
  err.name = "AbortError";
  return err;
}

export async function abortableWait(ms: number, signal?: AbortSignal): Promise<void> {
  if (!signal) {
    await new Promise<void>((resolve) => setTimeout(resolve, ms));
    return;
  }
  if (signal.aborted) throw abortError();
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(abortError());
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

export function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) throw abortError();
}

export async function readPersistedAgentTasks(store: AppDataStore): Promise<GalleryAgentTask[]> {
  const text = await store.readText(APP_DATA_AGENT_TASKS);
  if (!text) return [];
  try {
    const parsed = JSON.parse(text) as { tasks?: GalleryAgentTask[] } | GalleryAgentTask[];
    const list = Array.isArray(parsed) ? parsed : parsed.tasks;
    return Array.isArray(list) ? list : [];
  } catch {
    return [];
  }
}

export async function writePersistedAgentTasks(
  store: AppDataStore,
  tasks: GalleryAgentTask[],
): Promise<void> {
  await store.writeText(APP_DATA_AGENT_TASKS, JSON.stringify({ schemaVersion: 1, tasks }, null, 2));
}
