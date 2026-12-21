/**
 * User-facing next step plus a short technical line support can read.
 * Keeps the App data folder modal from looking unchanged after a failed Choose folder.
 */

export interface FolderOpenError {
  /** What the person should do next. */
  nextStep: string;
  /** Browser / OS text for support (name, message, where it failed). */
  detail: string;
}

const CLOUD_NOT_FOUND_NEXT =
  "Could not open that folder. Next: pick the WoodStruct folder that contains woodstruct.json (for example archive001). In OneDrive, right-click the folder and make it available offline. Use Edge, Chrome, or the WoodStruct Mac app for a live cloud folder — Safari cannot keep one.";

/**
 * Build a next-step sentence and a support detail from a thrown error.
 * WebKit reports NotFoundError as "The object can not be found here."
 */
export function folderOpenError(err: unknown, where = "choose folder"): FolderOpenError {
  const raw = err instanceof Error ? err.message.trim() : String(err ?? "").trim();
  const name =
    err instanceof DOMException
      ? err.name
      : err instanceof Error && err.name && err.name !== "Error"
        ? err.name
        : "";
  const detail = formatDetail(name, raw, where);

  if (isNotFoundMessage(name, raw)) {
    return { nextStep: CLOUD_NOT_FOUND_NEXT, detail };
  }

  if (raw) {
    return {
      nextStep: `Could not open that folder. ${raw}`,
      detail,
    };
  }

  return {
    nextStep: "Could not open that folder. Try Choose folder again, or use Edge, Chrome, or the WoodStruct Mac app.",
    detail,
  };
}

/** Single string for Settings rows that only show one warning line. */
export function folderOpenErrorMessage(err: unknown, where = "choose folder"): string {
  const report = folderOpenError(err, where);
  return `${report.nextStep} (${report.detail})`;
}

export function isNotFoundDomError(err: unknown): boolean {
  if (err instanceof DOMException && err.name === "NotFoundError") return true;
  if (!(err instanceof Error)) return false;
  return isNotFoundMessage(err.name, err.message);
}

function isNotFoundMessage(name: string, raw: string): boolean {
  return (
    name === "NotFoundError" ||
    /object can not be found here/i.test(raw) ||
    /could not be found at the time/i.test(raw)
  );
}

function formatDetail(name: string, raw: string, where: string): string {
  const shell = detectShellLabel();
  const parts = [where, shell, name || null, raw || null].filter(Boolean);
  return parts.join(" · ");
}

function detectShellLabel(): string {
  if (typeof window === "undefined") return "unknown";
  if ("__TAURI_INTERNALS__" in window) return "Mac app";
  const ua = navigator.userAgent;
  if (/Edg\//.test(ua)) return "Edge";
  if (/Chrome\//.test(ua) && !/Edg\//.test(ua)) return "Chrome";
  if (/Safari\//.test(ua) && !/Chrome\//.test(ua)) return "Safari";
  if (/Firefox\//.test(ua)) return "Firefox";
  return "browser";
}
