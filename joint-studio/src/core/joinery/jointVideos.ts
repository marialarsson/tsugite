/**
 * Local hand-cut video paths for joinery types (epic 39).
 * Paths live in app data (`joinery/videos.json`); video bytes stay on disk, not in git.
 */

import type { AppDataStore } from "../appData.js";

export const JOINT_VIDEOS_REL_PATH = "joinery/videos.json";
/** @deprecated Prefer JOINT_VIDEOS_REL_PATH */
export const APP_DATA_JOINT_VIDEOS = JOINT_VIDEOS_REL_PATH;

export interface JointVideosDocument {
  schemaVersion: 1;
  videos: Record<string, string>;
}

/** Alias used by older call sites. */
export type JointVideosFile = JointVideosDocument;

export type JointVideoFs = {
  existsSync: (path: string) => boolean;
};

const VIDEO_EXT = /\.(mp4|mov)$/i;

let fsOverride: JointVideoFs | null = null;

/** Browser e2e and Vitest can inject an in-memory filesystem. */
export function setJointVideoFs(fs: JointVideoFs | null): void {
  fsOverride = fs;
}

export function resetJointVideoFs(): void {
  fsOverride = null;
}

function fs(): JointVideoFs {
  if (fsOverride) return fsOverride;
  return nodeFs();
}

function nodeFs(): JointVideoFs {
  const proc = globalThis.process as { getBuiltinModule?: (id: string) => unknown } | undefined;
  const node = proc?.getBuiltinModule?.("fs") as
    | { existsSync: (path: string) => boolean }
    | undefined;
  if (!node?.existsSync) {
    return { existsSync: () => false };
  }
  return { existsSync: (path) => node.existsSync(path) };
}

/** Absolute path on this machine (POSIX or Windows). */
export function isAbsoluteLocalPath(path: string): boolean {
  const trimmed = path.trim();
  if (!trimmed) return false;
  if (trimmed.startsWith("/")) return true;
  if (/^[A-Za-z]:[\\/]/.test(trimmed)) return true;
  if (trimmed.startsWith("\\\\")) return true;
  return false;
}

export function isAllowedJointVideoExtension(path: string): boolean {
  return VIDEO_EXT.test(path.trim());
}

export function parseJointVideosDocument(text: string | null): JointVideosDocument {
  if (!text) return { schemaVersion: 1, videos: {} };
  try {
    const parsed = JSON.parse(text) as Partial<JointVideosDocument>;
    if (parsed.schemaVersion !== 1) return { schemaVersion: 1, videos: {} };
    const videos: Record<string, string> = {};
    if (parsed.videos && typeof parsed.videos === "object" && !Array.isArray(parsed.videos)) {
      for (const [id, value] of Object.entries(parsed.videos)) {
        if (typeof id === "string" && id.trim() && typeof value === "string" && value.trim()) {
          videos[id.trim()] = value.trim();
        }
      }
    }
    return { schemaVersion: 1, videos };
  } catch {
    return { schemaVersion: 1, videos: {} };
  }
}

/** @deprecated Prefer parseJointVideosDocument */
export function parseJointVideos(text: string | null): JointVideosDocument {
  return parseJointVideosDocument(text);
}

export function jointVideosMapFromDocument(doc: JointVideosDocument): Map<string, string> {
  return new Map(Object.entries(doc.videos));
}

export function jointVideosDocumentFromMap(map: Map<string, string>): JointVideosDocument {
  const videos: Record<string, string> = {};
  for (const [id, path] of map) {
    if (id.trim() && path.trim()) videos[id.trim()] = path.trim();
  }
  return { schemaVersion: 1, videos };
}

export async function readJointVideos(store: AppDataStore): Promise<JointVideosDocument> {
  return parseJointVideosDocument(await store.readText(JOINT_VIDEOS_REL_PATH));
}

export async function writeJointVideos(
  store: AppDataStore,
  doc: JointVideosDocument,
): Promise<JointVideosDocument> {
  const next: JointVideosDocument = {
    schemaVersion: 1,
    videos: { ...doc.videos },
  };
  await store.writeText(JOINT_VIDEOS_REL_PATH, `${JSON.stringify(next, null, 2)}\n`);
  return next;
}

export type JointVideoValidation =
  | { ok: true; path: string }
  | { ok: false; reason: string };

/**
 * Validate a candidate video path. Does not check that the joint type exists.
 * Rejects non-absolute paths, missing files, and anything that is not .mp4 / .mov.
 */
export function validateJointVideoPath(path: string): JointVideoValidation {
  const trimmed = typeof path === "string" ? path.trim() : "";
  if (!trimmed) return { ok: false, reason: "empty-path" };
  if (!isAbsoluteLocalPath(trimmed)) return { ok: false, reason: "not-absolute" };
  if (!isAllowedJointVideoExtension(trimmed)) return { ok: false, reason: "bad-extension" };
  if (!fs().existsSync(trimmed)) return { ok: false, reason: "missing-file" };
  return { ok: true, path: trimmed };
}
