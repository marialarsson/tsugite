const listeners = new Set<(path: string | null) => void>();

let folder: string | null = null;

/** Shown when the path is a web address. The cloud program on this computer does the copying. */
export const CLOUD_FOLDER_ERROR = "Choose a folder on this computer. WoodStruct does not sync.";

/**
 * Last-segment extensions that almost always mean a file, not a folder.
 * Names with dots but no known extension (e.g. "iCloud Drive", "WoodStruct.backup") still pass;
 * Tauri rejects a non-directory when attaching.
 */
const KNOWN_FILE_EXTENSIONS = new Set([
  "bak",
  "css",
  "csv",
  "gcode",
  "gif",
  "htm",
  "html",
  "jpeg",
  "jpg",
  "js",
  "json",
  "jsx",
  "log",
  "md",
  "nc",
  "pdf",
  "png",
  "svg",
  "tmp",
  "toml",
  "ts",
  "tsu",
  "tsx",
  "txt",
  "webp",
  "woodstruct",
  "xml",
  "yaml",
  "yml",
  "zip",
]);

export function getCloudFolder(): string | null {
  return folder;
}

/** Remember a local folder. An empty path clears it. A web address is refused. */
export function setCloudFolder(path: string | null): string | null {
  if (path === null || path.trim() === "") {
    if (folder !== null) {
      folder = null;
      notify();
    }
    return null;
  }
  const next = path.trim();
  if (!isLocalFolder(next)) throw new Error(CLOUD_FOLDER_ERROR);
  if (next === folder) return folder;
  folder = next;
  notify();
  return folder;
}

export function onCloudFolderChange(listener: (path: string | null) => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** Tests start with no cloud folder. */
export function resetCloudFolder(): void {
  folder = null;
  for (const listener of listeners) listener(folder);
}

function notify(): void {
  for (const listener of listeners) listener(folder);
}

/**
 * True when the text looks like a local directory path (POSIX or Windows).
 * Rejects web addresses and last segments that look like known files.
 * Does not call the disk — Tauri / FSA still refuse a non-directory when attaching.
 */
export function isLocalFolderPath(path: string): boolean {
  if (path.includes("://")) return false;
  if (/[\r\n]/.test(path)) return false;
  // Windows drive roots and UNC stay directories even when they end with \.
  const trimmed = path.replace(/[\\/]+$/, "");
  if (!trimmed) return /^[\\/]+$/.test(path);
  if (/^[A-Za-z]:$/.test(trimmed)) return true;
  if (/^\\\\[^\\]+\\[^\\]+$/.test(trimmed)) return true;
  const base = trimmed.split(/[\\/]/).pop() ?? "";
  const dot = base.lastIndexOf(".");
  if (dot > 0 && dot < base.length - 1) {
    const ext = base.slice(dot + 1).toLowerCase();
    if (KNOWN_FILE_EXTENSIONS.has(ext)) return false;
  }
  return true;
}

function isLocalFolder(path: string): boolean {
  return isLocalFolderPath(path);
}
