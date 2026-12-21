import type { AppDataStore } from "./appData.js";

const SETTINGS_FILE = "settings.json";

export interface AppDataSettings {
  cloudFolder?: string | null;
}

export async function readAppDataSettings(store: AppDataStore): Promise<AppDataSettings> {
  try {
    const raw = await store.readText(SETTINGS_FILE);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    return {
      cloudFolder: typeof parsed.cloudFolder === "string" ? parsed.cloudFolder : null,
    };
  } catch {
    return {};
  }
}

export async function writeAppDataSettings(store: AppDataStore, settings: AppDataSettings): Promise<void> {
  await store.writeText(SETTINGS_FILE, JSON.stringify(settings, null, 2));
}
