/** Shown when a typed path looks like a real disk folder. Browsers cannot open those. */
export const DISK_PATH_ERROR =
  "Browsers cannot open a typed disk path. Choose the folder, or import it, so the browser can read the files.";

/**
 * True when the text looks like an absolute disk path or a home-relative path.
 * A short label such as WoodStruct is for browser-private storage, not the disk.
 */
export function looksLikeDiskPath(path: string): boolean {
  const trimmed = path.trim();
  if (!trimmed) return false;
  if (trimmed.startsWith("/") || trimmed.startsWith("~")) return true;
  if (/^[A-Za-z]:[\\/]/.test(trimmed)) return true;
  if (trimmed.includes("://")) return true;
  if (trimmed.includes("/") || trimmed.includes("\\")) return true;
  return false;
}
