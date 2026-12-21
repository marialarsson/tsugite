import { httpErrorMessage } from "./galleryAgentLog.js";
import type { GalleryAgentFetch } from "./galleryAgents.js";

/**
 * Model-list URL for a saved provider endpoint.
 * Cursor: GET /v1/models. Claude: GET /v1/models.
 * DeepSeek: OpenAI /models. Grok: xAI /v1/language-models (chat models).
 * A custom host keeps the same path suffix on that host.
 */
export function galleryAgentModelsUrl(kind: string, endpoint: string): string | undefined {
  let url: URL;
  try {
    url = new URL(endpoint.trim());
  } catch {
    return undefined;
  }
  if (url.protocol !== "https:" && url.protocol !== "http:") return undefined;
  const path = url.pathname.replace(/\/+$/, "") || "/";
  const swapped = (suffix: string, replacement: string): string | undefined => {
    if (!path.endsWith(suffix)) return undefined;
    url.pathname = path.slice(0, -suffix.length) + replacement;
    url.search = "";
    url.hash = "";
    return url.toString();
  };
  if (kind === "cursor") {
    return swapped("/v1/agents", "/v1/models") ?? originPath(url, "/v1/models");
  }
  if (kind === "claude") {
    return swapped("/v1/messages", "/v1/models") ?? originPath(url, "/v1/models");
  }
  if (kind === "grok") {
    return (
      swapped("/v1/chat/completions", "/v1/language-models") ??
      swapped("/chat/completions", "/language-models") ??
      originPath(url, "/v1/language-models")
    );
  }
  if (kind === "deepseek") {
    return swapped("/chat/completions", "/models") ?? originPath(url, "/models");
  }
  return undefined;
}

/** Ids from Cursor `{ items }`, OpenAI/Anthropic `{ data }`, or xAI `{ models }`. */
export function parseGalleryAgentModelIds(payload: unknown): string[] {
  const rec = asRecord(payload);
  const lists = [rec.items, rec.data, rec.models];
  const ids: string[] = [];
  for (const list of lists) {
    if (!Array.isArray(list)) continue;
    for (const item of list) {
      if (typeof item === "string" && item.trim()) {
        ids.push(item.trim());
        continue;
      }
      const id = asRecord(item).id;
      if (typeof id === "string" && id.trim()) ids.push(id.trim());
    }
  }
  return [...new Set(ids)];
}

export async function listGalleryAgentModels(options: {
  kind: string;
  url: string;
  apiKey: string;
  fetchImpl?: GalleryAgentFetch;
}): Promise<string[]> {
  const modelsUrl = galleryAgentModelsUrl(options.kind, options.url);
  if (!modelsUrl) throw new Error("This provider has no model list.");
  const apiKey = options.apiKey.trim();
  if (!apiKey) throw new Error("API key required to load models.");
  const fetchImpl = options.fetchImpl ?? defaultFetch();
  const response = await fetchImpl(modelsUrl, {
    method: "GET",
    headers: galleryAgentModelHeaders(options.kind, apiKey),
  });
  const text = await response.text();
  const parsed = tryJson(text);
  if (!response.ok) {
    throw new Error(httpErrorMessage(modelsUrl, response.status, parsed, text));
  }
  const ids = parseGalleryAgentModelIds(parsed);
  if (!ids.length) throw new Error("Model list was empty.");
  return ids;
}

export function galleryAgentModelHeaders(kind: string, apiKey: string): Record<string, string> {
  if (kind === "claude") {
    return {
      Accept: "application/json",
      "x-api-key": apiKey,
      "anthropic-version": "2023-06-01",
    };
  }
  return {
    Accept: "application/json",
    Authorization: `Bearer ${apiKey}`,
  };
}

function originPath(url: URL, pathname: string): string {
  url.pathname = pathname;
  url.search = "";
  url.hash = "";
  return url.toString();
}

function defaultFetch(): GalleryAgentFetch {
  const impl = (globalThis as { fetch?: GalleryAgentFetch }).fetch;
  if (!impl) throw new Error("fetch is not available");
  return impl;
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
