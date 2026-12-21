import { getCloudFolder, onCloudFolderChange, setCloudFolder } from "@joint-studio/core";

export { getCloudFolder, onCloudFolderChange, setCloudFolder };

const STORAGE_KEY = "woodstruct.cloudFolder";

export function rememberCloudFolder(path: string | null): void {
  if (typeof localStorage === "undefined") return;
  if (!path) localStorage.removeItem(STORAGE_KEY);
  else localStorage.setItem(STORAGE_KEY, path);
}

export function storedCloudFolder(): string | null {
  if (typeof localStorage === "undefined") return null;
  const stored = localStorage.getItem(STORAGE_KEY);
  return stored && stored.trim() ? stored : null;
}
