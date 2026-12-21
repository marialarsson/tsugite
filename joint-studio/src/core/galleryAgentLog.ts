import type { AppDataStore } from "./appData.js";
import type { GalleryAgentFetch, GalleryAgentFetchInit } from "./galleryAgents.js";

export const APP_DATA_AGENT_LOG = "logs/gallery-agent.json";
const MAX_BODY = 12_000;

export type GalleryAgentLogLevel = "info" | "error";
export type GalleryAgentLogSource = "progress" | "http" | "result" | "error";

export interface GalleryAgentLogEntry {
  id: string;
  at: string;
  level: GalleryAgentLogLevel;
  source: GalleryAgentLogSource;
  message: string;
  method?: string;
  url?: string;
  status?: number;
  request?: string;
  response?: string;
}

export type GalleryAgentLogListener = (
  entry: Omit<GalleryAgentLogEntry, "id" | "at"> & { at?: string },
) => void;

export function createGalleryAgentLogEntry(
  partial: Omit<GalleryAgentLogEntry, "id" | "at"> & { at?: string },
  id: string,
): GalleryAgentLogEntry {
  return {
    id,
    at: partial.at ?? new Date().toISOString(),
    level: partial.level,
    source: partial.source,
    message: redactAgentSecrets(partial.message),
    method: partial.method,
    url: partial.url,
    status: partial.status,
    request: partial.request ? clipLogText(redactAgentSecrets(partial.request)) : undefined,
    response: partial.response ? clipLogText(redactAgentSecrets(partial.response)) : undefined,
  };
}

export function redactAgentSecrets(text: string): string {
  return text
    .replace(/(Authorization\s*[:=]\s*["']?Bearer\s+)(\S+)/gi, "$1[redacted]")
    .replace(/(["']Authorization["']\s*:\s*["'])[^"']+/gi, "$1[redacted]")
    .replace(/(x-api-key\s*[:=]\s*["']?)([^\s"']+)/gi, "$1[redacted]")
    .replace(/(["']x-api-key["']\s*:\s*["'])[^"']+/gi, "$1[redacted]")
    .replace(/(["']apiKey["']\s*:\s*["'])[^"']+/gi, "$1[redacted]")
    .replace(/\bsk-[a-zA-Z0-9_-]{8,}\b/g, "[redacted]");
}

export function clipLogText(text: string, max = MAX_BODY): string {
  if (text.length <= max) return text;
  return `${text.slice(0, max)}\n… [truncated ${text.length - max} chars]`;
}

export function prettyLogBody(text: string): string {
  const trimmed = text.trim();
  if (!trimmed) return "(empty)";
  try {
    return JSON.stringify(JSON.parse(trimmed), null, 2);
  } catch {
    return trimmed;
  }
}

export function httpErrorMessage(url: string, status: number, parsed: unknown, text: string): string {
  const rec = asRecord(parsed);
  const error = asRecord(rec.error);
  const detail =
    (typeof rec.message === "string" && rec.message) ||
    (typeof error.message === "string" && error.message) ||
    (typeof rec.error === "string" && rec.error) ||
    text.trim().slice(0, 280);
  return `Gallery agent HTTP ${status} at ${url}${detail ? `: ${detail}` : ""}`;
}

export function formatGalleryAgentLog(entries: GalleryAgentLogEntry[]): string {
  return entries
    .map((entry) => {
      const lines = [`[${entry.at}] ${entry.level.toUpperCase()} ${entry.message}`];
      const http = [entry.method, entry.url, entry.status != null ? String(entry.status) : ""]
        .filter(Boolean)
        .join(" ");
      if (http) lines.push(http);
      if (entry.request) lines.push(`Request:\n${entry.request}`);
      if (entry.response) lines.push(`Response:\n${entry.response}`);
      return lines.join("\n");
    })
    .join("\n\n---\n\n");
}

export function wrapGalleryAgentFetch(
  fetchImpl: GalleryAgentFetch,
  onLog?: GalleryAgentLogListener,
): GalleryAgentFetch {
  if (!onLog) return fetchImpl;
  return async (url: string, init?: GalleryAgentFetchInit) => {
    const method = (init?.method ?? "GET").toUpperCase();
    onLog({
      level: "info",
      source: "http",
      message: `${method} ${url}`,
      method,
      url,
      request: init?.body ? prettyLogBody(init.body) : undefined,
    });
    try {
      const response = await fetchImpl(url, init);
      const text = await response.text();
      onLog({
        level: response.ok ? "info" : "error",
        source: "http",
        message: response.ok
          ? `${method} ${url} → ${response.status}`
          : httpErrorMessage(url, response.status, tryJson(text), text),
        method,
        url,
        status: response.status,
        response: prettyLogBody(text),
      });
      return {
        ok: response.ok,
        status: response.status,
        text: async () => text,
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      onLog({
        level: "error",
        source: "error",
        message: `Network error ${method} ${url}: ${message}`,
        method,
        url,
      });
      throw err;
    }
  };
}

export async function writePersistedAgentLog(
  store: AppDataStore,
  entries: GalleryAgentLogEntry[],
): Promise<void> {
  await store.writeText(
    APP_DATA_AGENT_LOG,
    JSON.stringify(
      { schemaVersion: 1, savedAt: new Date().toISOString(), entries },
      null,
      2,
    ),
  );
}

export async function readPersistedAgentLog(store: AppDataStore): Promise<GalleryAgentLogEntry[]> {
  const text = await store.readText(APP_DATA_AGENT_LOG);
  if (!text) return [];
  try {
    const parsed = JSON.parse(text) as { entries?: GalleryAgentLogEntry[] };
    return Array.isArray(parsed.entries) ? parsed.entries : [];
  } catch {
    return [];
  }
}

function tryJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? (value as Record<string, unknown>) : {};
}
