import type { AppDataStore } from "@joint-studio/core";
import { DISK_PATH_ERROR, looksLikeDiskPath } from "@joint-studio/core";
import { folderOpenError, isNotFoundDomError } from "./folderOpenError";

export {
  folderOpenError,
  folderOpenErrorMessage,
  isNotFoundDomError,
  type FolderOpenError,
} from "./folderOpenError";

export const DATA_DIR_POINTER_KEY = "woodstruct.dataDir";
/** Separate from the working folder — hourly project snapshots only. */
export const BACKUP_DIR_POINTER_KEY = "woodstruct.backupDir";

export interface DataDirPointer {
  displayPath: string;
  storageKey: string;
  backend: "opfs" | "fsa" | "tauri";
}

export function loadDataDirPointer(): DataDirPointer | null {
  try {
    const raw = localStorage.getItem(DATA_DIR_POINTER_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as DataDirPointer;
    if (!parsed.displayPath || !parsed.storageKey) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function saveDataDirPointer(pointer: DataDirPointer): void {
  localStorage.setItem(DATA_DIR_POINTER_KEY, JSON.stringify(pointer));
}

export function loadBackupDirPointer(): DataDirPointer | null {
  try {
    const raw = localStorage.getItem(BACKUP_DIR_POINTER_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as DataDirPointer;
    if (!parsed.displayPath || !parsed.storageKey) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function saveBackupDirPointer(pointer: DataDirPointer | null): void {
  if (!pointer) localStorage.removeItem(BACKUP_DIR_POINTER_KEY);
  else localStorage.setItem(BACKUP_DIR_POINTER_KEY, JSON.stringify(pointer));
}

export function storageKeyFromPath(displayPath: string): string {
  const trimmed = displayPath.trim().replace(/[\\/]+$/, "");
  const last = trimmed.split(/[\\/]/).filter(Boolean).pop() ?? trimmed;
  return last.replace(/[^a-zA-Z0-9._-]+/g, "_").slice(0, 80) || "WoodStruct";
}

/**
 * OPFS directory id for a saved pointer.
 * The storage key is the bucket. The display path is only the label, so two
 * tests that both show "WoodStruct" do not write the same folder.
 */
export function opfsDirectoryName(pointer: Pick<DataDirPointer, "displayPath" | "storageKey">): string {
  const key = pointer.storageKey.trim();
  if (key) return key.slice(0, 180);
  return storageKeyFromPath(pointer.displayPath);
}

/**
 * Opens browser-private storage under a short label.
 * A typed disk path is refused — browsers cannot open those.
 */
export async function openOpfsAppData(displayPath: string, directoryName?: string): Promise<AppDataStore> {
  const trimmed = displayPath.trim();
  if (looksLikeDiskPath(trimmed)) throw new Error(DISK_PATH_ERROR);
  const root = await navigator.storage.getDirectory();
  const key = directoryName?.trim() || storageKeyFromPath(trimmed);
  const dir = await root.getDirectoryHandle(key, { create: true });
  return new DirectoryHandleStore(trimmed, dir);
}

export async function pickFolderAppData(): Promise<AppDataStore | null> {
  
  const picker = (window as Window & {
    showDirectoryPicker?: (opts?: { mode?: string }) => Promise<FileSystemDirectoryHandle>;
  }).showDirectoryPicker;
  if (!picker) return null;
  // Invoke the gated picker before any other await so the click gesture stays live.
  const dir = await picker({ mode: "readwrite" });
  const pointer: DataDirPointer = {
    displayPath: dir.name,
    storageKey: storageKeyFromPath(dir.name),
    backend: "fsa",
  };
  await saveFsaHandle(pointer.storageKey, dir);
  saveDataDirPointer(pointer);
  return new DirectoryHandleStore(dir.name, dir);
}

/**
 * Pick a second live folder for hourly project backups.
 * Does not replace the working-folder pointer.
 */
export async function pickBackupFolderAppData(): Promise<AppDataStore | null> {
  
  const picker = (window as Window & {
    showDirectoryPicker?: (opts?: { mode?: string }) => Promise<FileSystemDirectoryHandle>;
  }).showDirectoryPicker;
  if (!picker) return null;
  const dir = await picker({ mode: "readwrite" });
  const pointer: DataDirPointer = {
    displayPath: dir.name,
    storageKey: `backup_${storageKeyFromPath(dir.name)}`,
    backend: "fsa",
  };
  await saveFsaHandle(pointer.storageKey, dir);
  saveBackupDirPointer(pointer);
  return new DirectoryHandleStore(dir.name, dir);
}

export async function openBackupAppDataFromPointer(
  pointer: DataDirPointer,
): Promise<AppDataStore | null> {
  if (pointer.backend === "tauri") {
    return null;
  }
  if (pointer.backend === "fsa") {
    const handle = await loadFsaHandle(pointer.storageKey);
    if (!handle) return null;
    const withPerm = handle as FileSystemDirectoryHandle & {
      requestPermission?: (opts: { mode: string }) => Promise<PermissionState>;
    };
    if (withPerm.requestPermission) {
      const perm = await withPerm.requestPermission({ mode: "readwrite" });
      if (perm !== "granted") return null;
    }
    return new DirectoryHandleStore(pointer.displayPath, handle);
  }
  return null;
}

/**
 * True when the shell can keep a live writable folder (Chrome/Edge FSA or the Mac app).
 * Safari and Firefox cannot — they only import a one-shot copy.
 */
export function canPickLiveDirectory(): boolean {
  if (typeof window === "undefined") return false;
  if ("__TAURI_INTERNALS__" in window) return true;
  return typeof (window as Window & { showDirectoryPicker?: unknown }).showDirectoryPicker === "function";
}

/** @deprecated Use canPickLiveDirectory — same meaning for Chrome/Edge; Mac app is included. */
export function canPickDirectory(): boolean {
  return canPickLiveDirectory();
}

/**
 * Firefox and other browsers without a folder picker: copy a chosen folder into
 * browser-private storage so projects can be read. Later saves stay in the browser.
 */
export async function importFolderAppData(files: FileList | File[]): Promise<AppDataStore> {
  const list = snapshotDirectoryFiles(files);
  if (list.length === 0) throw new Error("Choose a folder that has files.");
  const rootName = folderNameFromFiles(list);
  const store = await openOpfsAppData(rootName);
  let written = 0;
  let skippedCloud = 0;
  for (const file of list) {
    const rel = relativePathInsideFolder(file);
    if (!rel || !isImportableTextPath(rel)) continue;
    try {
      await store.writeText(rel, await file.text());
      written += 1;
    } catch (err) {
      // OneDrive / iCloud placeholders throw NotFoundError until downloaded.
      if (isNotFoundDomError(err)) {
        skippedCloud += 1;
        continue;
      }
      throw err;
    }
  }
  if (written === 0) {
    if (skippedCloud > 0) {
      throw new Error(folderOpenError(new DOMException("The object can not be found here.", "NotFoundError"), "import folder").nextStep);
    }
    if (!list.some((file) => webkitRelativePath(file))) {
      throw new Error("Choose a folder that has files.");
    }
  }
  return store;
}

/**
 * Copy the file list before clearing the input. Safari empties a live FileList
 * when the input value is reset, which made Choose cloud folder look like a no-op.
 */
export function snapshotDirectoryFiles(files: FileList | File[] | null | undefined): File[] {
  if (!files || files.length === 0) return [];
  return Array.from(files);
}

export function folderNameFromFiles(files: File[]): string {
  for (const file of files) {
    const relative = webkitRelativePath(file);
    if (!relative) continue;
    const root = relative.split(/[\\/]/).filter(Boolean)[0];
    if (root) return root;
  }
  return "WoodStruct";
}

export function relativePathInsideFolder(file: File): string | null {
  const relative = webkitRelativePath(file);
  if (!relative) return null;
  const parts = relative.split(/[\\/]/).filter(Boolean);
  if (parts.length < 2) return null;
  return parts.slice(1).join("/");
}

function webkitRelativePath(file: File): string {
  return (file as File & { webkitRelativePath?: string }).webkitRelativePath ?? "";
}

function isImportableTextPath(relPath: string): boolean {
  const lower = relPath.toLowerCase();
  return (
    lower.endsWith(".json") ||
    lower.endsWith(".txt") ||
    lower.endsWith(".md") ||
    lower.endsWith(".tsv") ||
    lower.endsWith(".csv") ||
    lower.endsWith(".gcode") ||
    lower.endsWith(".nc")
  );
}

export async function openAppDataFromPointer(pointer: DataDirPointer): Promise<AppDataStore | null> {
  if (pointer.backend === "tauri") {
    return null;
  }
  if (pointer.backend === "fsa") {
    const handle = await loadFsaHandle(pointer.storageKey);
    if (!handle) return null;
    const withPerm = handle as FileSystemDirectoryHandle & {
      requestPermission?: (opts: { mode: string }) => Promise<PermissionState>;
    };
    if (withPerm.requestPermission) {
      const perm = await withPerm.requestPermission({ mode: "readwrite" });
      if (perm !== "granted") return null;
    }
    return new DirectoryHandleStore(pointer.displayPath, handle);
  }
  // Old pointers stored a full disk path as the display label. The storage key
  // is the OPFS bucket so a shared label does not share the files.
  const label = looksLikeDiskPath(pointer.displayPath) ? pointer.storageKey : pointer.displayPath;
  return openOpfsAppData(label, opfsDirectoryName(pointer));
}

const FSA_DB = "woodstruct-fsa";
const FSA_STORE = "dirs";

function openFsaDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(FSA_DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(FSA_STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function saveFsaHandle(key: string, handle: FileSystemDirectoryHandle): Promise<void> {
  const db = await openFsaDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(FSA_STORE, "readwrite");
    tx.objectStore(FSA_STORE).put(handle, key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

async function loadFsaHandle(key: string): Promise<FileSystemDirectoryHandle | null> {
  try {
    const db = await openFsaDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(FSA_STORE, "readonly");
      const req = tx.objectStore(FSA_STORE).get(key);
      req.onsuccess = () => resolve((req.result as FileSystemDirectoryHandle | undefined) ?? null);
      req.onerror = () => reject(req.error);
    });
  } catch {
    return null;
  }
}

class DirectoryHandleStore implements AppDataStore {
  constructor(
    public displayPath: string,
    private root: FileSystemDirectoryHandle,
  ) {}

  async readText(relPath: string): Promise<string | null> {
    try {
      const { dir, name } = await walk(this.root, relPath, false);
      const file = await (await dir.getFileHandle(name)).getFile();
      return await file.text();
    } catch {
      return null;
    }
  }

  async writeText(relPath: string, text: string): Promise<void> {
    try {
      const { dir, name } = await walk(this.root, relPath, true);
      const handle = await dir.getFileHandle(name, { create: true });
      const writable = await handle.createWritable();
      await writable.write(text);
      await writable.close();
    } catch (err) {
      if (isNotFoundDomError(err)) {
        throw new Error(folderOpenError(err, `write ${relPath}`).nextStep);
      }
      throw err;
    }
  }

  async deleteText(relPath: string): Promise<void> {
    try {
      const { dir, name } = await walk(this.root, relPath, false);
      await dir.removeEntry(name);
    } catch {
      // Missing files are ignored, same as MemoryAppDataStore.
    }
  }

  async listFiles(): Promise<string[]> {
    const found: string[] = [];
    await collectFiles(this.root, "", found);
    return found.sort();
  }

  async listChildFiles(relDir: string): Promise<string[]> {
    const parts = relDir.replace(/^\.\//, "").split("/").filter(Boolean);
    let dir = this.root;
    try {
      for (const part of parts) {
        dir = await dir.getDirectoryHandle(part);
      }
    } catch {
      return [];
    }
    const found: string[] = [];
    const prefix = parts.join("/");
    const entries = (dir as FileSystemDirectoryHandle & {
      entries(): AsyncIterable<[string, FileSystemHandle]>;
    }).entries();
    for await (const [name, handle] of entries) {
      if (handle.kind !== "file") continue;
      found.push(prefix ? `${prefix}/${name}` : name);
    }
    return found.sort();
  }
}

async function collectFiles(dir: FileSystemDirectoryHandle, prefix: string, found: string[]): Promise<void> {
  const entries = (dir as FileSystemDirectoryHandle & {
    entries(): AsyncIterable<[string, FileSystemHandle]>;
  }).entries();
  for await (const [name, handle] of entries) {
    const path = prefix ? `${prefix}/${name}` : name;
    if (handle.kind === "directory") await collectFiles(handle as FileSystemDirectoryHandle, path, found);
    else found.push(path);
  }
}

/** Hands bytes to the browser as a download. Safari and Firefox save it to Downloads. */
export function downloadBytes(bytes: Uint8Array, name: string, type = "application/zip"): void {
  // Fresh copy — callers may pass a view over a buffer that is reused after this returns.
  const copy = new Uint8Array(bytes);
  // File keeps the suggested name on the blob itself; Chromium is likelier to honour <a download>.
  const file = new File([copy], name, { type });
  const url = URL.createObjectURL(file);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  // Stay in the layout tree. display:none / pointer-events:none can drop the download in Chromium.
  link.setAttribute("aria-hidden", "true");
  link.tabIndex = -1;
  link.style.cssText = "position:fixed;left:-10000px;top:0;width:1px;height:1px;opacity:0.01";
  document.body.append(link);
  link.click();
  // Removing the link or the URL at once cancels the download in some browsers.
  window.setTimeout(() => {
    link.remove();
    URL.revokeObjectURL(url);
  }, 30_000);
}

async function walk(
  root: FileSystemDirectoryHandle,
  relPath: string,
  create: boolean,
): Promise<{ dir: FileSystemDirectoryHandle; name: string }> {
  const parts = relPath.replace(/^\.\//, "").split("/").filter(Boolean);
  const name = parts.pop();
  if (!name) throw new Error("Invalid app data path");
  let dir = root;
  for (const part of parts) {
    dir = await dir.getDirectoryHandle(part, { create });
  }
  return { dir, name };
}

/** Asks for a save location, writes the JSON there, and returns the file name. */
export async function createHouseFile(contents: string, suggestedName = "House.json", description = "WoodStruct house"): Promise<string | null> {
  const savePicker = (window as Window & {
    showSaveFilePicker?: (opts?: {
      suggestedName?: string;
      types?: Array<{ description: string; accept: Record<string, string[]> }>;
    }) => Promise<FileSystemFileHandle>;
  }).showSaveFilePicker;
  try {
    if (savePicker) {
      const handle = await savePicker({
        suggestedName,
        types: [{ description, accept: { "application/json": [".json"] } }],
      });
      const writable = await handle.createWritable();
      await writable.write(contents);
      await writable.close();
      return handle.name;
    }
    const folder = await pickFolderAppData();
    if (!folder) return null;
    await folder.writeText("House.json", contents);
    return `${folder.displayPath}/House.json`;
  } catch {
    return null;
  }
}
