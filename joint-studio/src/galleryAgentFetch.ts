import type { GalleryAgentFetch } from "@joint-studio/core";

/** Vite (and later Tauri) proxy prefixes that avoid browser CORS. */
const PROXY_PREFIX: Record<string, string> = {
  "https://api.cursor.com": "/__gallery_agents/cursor",
  "https://api.anthropic.com": "/__gallery_agents/claude",
  "https://api.deepseek.com": "/__gallery_agents/deepseek",
  "https://api.x.ai": "/__gallery_agents/grok",
};

export function galleryAgentBrowserUrl(url: string): string {
  for (const [origin, prefix] of Object.entries(PROXY_PREFIX)) {
    if (url.startsWith(origin)) return prefix + url.slice(origin.length);
  }
  return url;
}

export const galleryAgentFetch: GalleryAgentFetch = (url, init) =>
  fetch(galleryAgentBrowserUrl(url), init);