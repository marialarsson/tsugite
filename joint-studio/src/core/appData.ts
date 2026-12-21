import type { GalleryEntry } from "./gallery.js";
import type { GalleryAgentConfig } from "./galleryAgents.js";
import { normalizeSidesToSax2, sidesKey } from "./gallerySeeds.js";
import type { JointParams } from "./types.js";

export const APP_DATA_KIND = "woodstruct-app-data";
export const APP_DATA_MANIFEST = "woodstruct.json";
export const APP_DATA_AGENTS = "agents.json";
export const APP_DATA_SETTINGS = "settings.json";
/** Localhost MCP token + enabled. Never copied into project JSON or feedback. */
export const APP_DATA_MCP = "mcp.json";
/** Pluggable chat model provider (public fields only — never the BYO key). */
export const APP_DATA_MODEL = "model.json";
/** BYO API key file. Mode 0600 on disk when Tauri writes it. Never project JSON or chat. */
export const APP_DATA_MODEL_KEY = "model-key.txt";

export interface AppDataManifest {
  schemaVersion: 1;
  kind: typeof APP_DATA_KIND;
}

export interface AppDataStore {
  readonly displayPath: string;
  readText(relPath: string): Promise<string | null>;
  writeText(relPath: string, text: string): Promise<void>;
  /**
   * Write a secret file (BYO model key). Tauri sets mode 0600; other stores
   * may fall back to writeText. Optional so Memory/FSA stay compatible.
   */
  writeSecretText?(relPath: string, text: string): Promise<void>;
  /** Remove a file. Missing files are ignored. */
  deleteText(relPath: string): Promise<void>;
  /** Every file below the folder, as relative paths with forward slashes. */
  listFiles?(): Promise<string[]>;
  /**
   * Files directly in one folder (not nested). Paths are relative to the store
   * root with forward slashes. Prefer this over listFiles when only one
   * directory is needed — a full cloud-folder walk stalls create/open/save.
   */
  listChildFiles?(relDir: string): Promise<string[]>;
}

export interface PersistedGalleryFile {
  schemaVersion: 1;
  topologyKey: string;
  timberCount: number;
  resolution: number;
  slidingAxis: number;
  sidesKey: string;
  agentId?: string;
  savedAt: string;
  entries: GalleryEntry[];
}

/** In-memory store for tests and first-run until a folder is attached. */
export class MemoryAppDataStore implements AppDataStore {
  constructor(
    public displayPath: string,
    private files = new Map<string, string>(),
  ) {}

  async readText(relPath: string): Promise<string | null> {
    return this.files.get(normalizeRel(relPath)) ?? null;
  }

  async writeText(relPath: string, text: string): Promise<void> {
    this.files.set(normalizeRel(relPath), text);
  }

  async deleteText(relPath: string): Promise<void> {
    this.files.delete(normalizeRel(relPath));
  }

  async listFiles(): Promise<string[]> {
    return [...this.files.keys()].sort();
  }

  async listChildFiles(relDir: string): Promise<string[]> {
    const prefix = normalizeRel(relDir);
    const base = prefix ? `${prefix}/` : "";
    return [...this.files.keys()]
      .filter((path) => {
        if (!base) return !path.includes("/");
        if (!path.startsWith(base)) return false;
        return !path.slice(base.length).includes("/");
      })
      .sort();
  }

  snapshot(): Record<string, string> {
    return Object.fromEntries(this.files);
  }
}

export function isWoodstructAppData(raw: unknown): raw is AppDataManifest {
  if (!raw || typeof raw !== "object") return false;
  const rec = raw as Record<string, unknown>;
  return rec.kind === APP_DATA_KIND && rec.schemaVersion === 1;
}

export function parseAppDataManifest(text: string | null): AppDataManifest | null {
  if (!text) return null;
  try {
    const parsed: unknown = JSON.parse(text);
    return isWoodstructAppData(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

/**
 * Files directly in one folder. Prefers listChildFiles so a cloud folder is not
 * walked end-to-end on every autosave.
 */
export async function listDirectChildFiles(
  store: AppDataStore,
  relDir: string,
): Promise<string[]> {
  if (store.listChildFiles) {
    try {
      return await store.listChildFiles(relDir);
    } catch {
      return [];
    }
  }
  if (!store.listFiles) return [];
  const prefix = relDir.replace(/\/+$/, "");
  const base = prefix ? `${prefix}/` : "";
  try {
    const paths = await store.listFiles();
    return paths.filter((path) => {
      if (!base) return !path.includes("/");
      if (!path.startsWith(base)) return false;
      return !path.slice(base.length).includes("/");
    });
  } catch {
    return [];
  }
}

export async function inspectAppData(store: AppDataStore): Promise<{
  recognized: boolean;
  manifest: AppDataManifest | null;
}> {
  const manifest = parseAppDataManifest(await store.readText(APP_DATA_MANIFEST));
  return { recognized: manifest !== null, manifest };
}

export async function initializeAppData(store: AppDataStore): Promise<AppDataManifest> {
  const manifest: AppDataManifest = { schemaVersion: 1, kind: APP_DATA_KIND };
  await store.writeText(APP_DATA_MANIFEST, JSON.stringify(manifest, null, 2));
  return manifest;
}

export function galleryTopologyKey(params: Pick<
  JointParams,
  "timberCount" | "resolution" | "slidingAxis" | "fixedSides"
>): string {
  const sides = sidesKey(normalizeSidesToSax2(params.fixedSides, params.slidingAxis));
  return `${params.timberCount}_${params.resolution}_${params.slidingAxis}_${sides}`;
}

export function persistedGalleryPath(params: Pick<
  JointParams,
  "timberCount" | "resolution" | "slidingAxis" | "fixedSides"
>): string {
  return `galleries/${galleryTopologyKey(params)}.json`;
}

export async function readPersistedGallery(
  store: AppDataStore,
  params: Pick<JointParams, "timberCount" | "resolution" | "slidingAxis" | "fixedSides">,
): Promise<PersistedGalleryFile | null> {
  const text = await store.readText(persistedGalleryPath(params));
  if (!text) return null;
  try {
    const parsed = JSON.parse(text) as PersistedGalleryFile;
    if (parsed.schemaVersion !== 1 || !Array.isArray(parsed.entries)) return null;
    return parsed;
  } catch {
    return null;
  }
}

export async function writePersistedGallery(
  store: AppDataStore,
  params: JointParams,
  entries: GalleryEntry[],
  agentId?: string,
): Promise<PersistedGalleryFile> {
  const file: PersistedGalleryFile = {
    schemaVersion: 1,
    topologyKey: galleryTopologyKey(params),
    timberCount: params.timberCount,
    resolution: params.resolution,
    slidingAxis: params.slidingAxis,
    sidesKey: sidesKey(normalizeSidesToSax2(params.fixedSides, params.slidingAxis)),
    agentId,
    savedAt: new Date().toISOString(),
    entries,
  };
  await store.writeText(persistedGalleryPath(params), JSON.stringify(file, null, 2));
  return file;
}

export async function readPersistedAgents(store: AppDataStore): Promise<GalleryAgentConfig[]> {
  const text = await store.readText(APP_DATA_AGENTS);
  if (!text) return [];
  try {
    const parsed = JSON.parse(text) as GalleryAgentConfig[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export async function writePersistedAgents(
  store: AppDataStore,
  configs: GalleryAgentConfig[],
): Promise<void> {
  await store.writeText(APP_DATA_AGENTS, JSON.stringify(configs, null, 2));
}

function normalizeRel(relPath: string): string {
  return relPath.replace(/^\.\//, "").replaceAll("\\", "/");
}
