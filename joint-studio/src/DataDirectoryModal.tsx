import { inspectAppData, looksLikeDiskPath, type AppDataStore } from "@joint-studio/core";
import { useEffect, useRef, useState } from "react";
import {
  canPickLiveDirectory,
  folderOpenError,
  importFolderAppData,
  openOpfsAppData,
  pickFolderAppData,
  type FolderOpenError,
} from "./appDataBrowser";
import { t } from "./i18n";

export function DataDirectoryModal({
  onReady,
  onCancel,
}: {
  onReady: (
    store: AppDataStore,
    recognized: boolean,
    backend: "opfs" | "fsa" | "tauri",
  ) => void | Promise<void>;
  onCancel?: () => void;
}) {
  const [path, setPath] = useState("");
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<FolderOpenError | null>(null);
  const [busy, setBusy] = useState(false);
  const importInput = useRef<HTMLInputElement>(null);
  const liveCapable = canPickLiveDirectory();

  useEffect(() => {
    const input = importInput.current;
    if (!input) return;
    input.setAttribute("webkitdirectory", "");
    input.setAttribute("directory", "");
    (input as HTMLInputElement & { webkitdirectory?: boolean }).webkitdirectory = true;
  }, []);

  async function finish(store: AppDataStore, backend: "opfs" | "fsa" | "tauri") {
    const info = await inspectAppData(store);
    await onReady(store, info.recognized, backend);
  }

  function showError(err: unknown, where: string) {
    setNote(null);
    setError(folderOpenError(err, where));
    setBusy(false);
  }

  return (
    <div className="modal-backdrop" data-testid="data-dir-modal">
      <div className="modal data-dir-dialog" role="dialog" aria-labelledby="data-dir-title">
        <h2 id="data-dir-title">{t("App data folder")}</h2>
        <p className="sub">
          {t("For a Dropbox, iCloud Drive, or OneDrive folder, use Choose folder. Joint Studio reads and writes that folder. The cloud app copies the files.")}
        </p>
        {note ? (
          <p className="sub" data-testid="data-dir-message" role="status">
            {t(note)}
          </p>
        ) : null}
        {error ? (
          <div className="data-dir-error" role="alert" data-testid="data-dir-error">
            <p className="kitchen-issues-warning" data-testid="data-dir-error-next">
              {t(error.nextStep)}
            </p>
            <p className="data-dir-error-detail">
              <span className="settings-field-label">{t("Support detail")}</span>
              <code data-testid="data-dir-error-detail">{error.detail}</code>
            </p>
          </div>
        ) : null}
        {busy ? <progress className="data-folder-progress" aria-label={t("Copying…")} data-testid="data-dir-busy" /> : null}
        <div className="data-dir-choices">
          <div className="data-dir-choice">
            <button
              type="button"
              className={liveCapable ? "primary full" : "full"}
              data-testid="data-dir-choose-folder"
              disabled={busy || !liveCapable}
              onClick={() => {
                // Open the picker in the same turn as the click — setBusy / await
                // after the gated API would drop transient user activation.
                void (async () => {
                  setNote(null);
                  setError(null);
                  try {
                    if (!canPickLiveDirectory()) {
                      setNote(
                        "This browser cannot keep a live folder. Use Import folder, or open Chrome, Edge, or the Mac app.",
                      );
                      return;
                    }
                    const store = await pickFolderAppData();
                    if (!store) return;
                    setPath(store.displayPath);
                    setBusy(true);
                    await finish(store, false ? "tauri" : "fsa");
                  } catch (err) {
                    if (err instanceof DOMException && err.name === "AbortError") return;
                    showError(err, "choose folder");
                  }
                })();
              }}
            >{t("Choose folder")}</button>
            <p className="sub">
              {t("Later saves are written in the folder you pick. Chrome, Edge, and the Mac app share it.")}
            </p>
            {liveCapable ? null : (
              <p className="sub">
                {t("This browser cannot keep a live folder. Use Import folder, or open Chrome, Edge, or the Mac app.")}
              </p>
            )}
          </div>
          <div className="data-dir-choice">
            <button
              type="button"
              className={liveCapable ? "full" : "primary full"}
              data-testid="data-dir-import-folder"
              disabled={busy}
              onClick={() => importInput.current?.click()}
            >{t("Import folder")}</button>
            <p className="sub">
              {t("Copies the files once into this browser. Later saves stay in this browser. Use this in Safari or Firefox, or when you only want a copy.")}
            </p>
            <input
              ref={importInput}
              type="file"
              className="visually-hidden"
              data-testid="data-dir-import-input"
              multiple
              onChange={async (event) => {
                // Snapshot before clearing — Safari empties a live FileList on reset.
                const list = event.target.files ? Array.from(event.target.files) : [];
                event.target.value = "";
                if (!list.length) {
                  setNote(null);
                  setError({
                    nextStep: "Choose a folder that has files.",
                    detail: "import folder · empty selection",
                  });
                  return;
                }
                setError(null);
                setBusy(true);
                try {
                  const store = await importFolderAppData(list);
                  const info = await inspectAppData(store);
                  setPath(store.displayPath);
                  setNote(
                    info.recognized
                      ? "Imported Joint Studio data into this browser. Saves stay here — use Download as ZIP to put a copy back into Dropbox or iCloud Drive."
                      : "Imported the folder into this browser. Saves stay here — use Download as ZIP to put a copy back into Dropbox or iCloud Drive.",
                  );
                  await finish(store, "opfs");
                } catch (err) {
                  showError(err, "import folder");
                }
              }}
            />
          </div>
          <div className="data-dir-choice">
            <label className="field">{t("Browser storage name")}<input
                data-testid="data-dir-path"
                placeholder={t("Joint Studio")}
                value={path}
                onChange={(e) => setPath(e.target.value)}
              />
            </label>
            <button
              type="button"
              className="full"
              data-testid="data-dir-use-path"
              disabled={busy || path.trim().length === 0}
              onClick={async () => {
                setError(null);
                setBusy(true);
                try {
                  if (looksLikeDiskPath(path)) {
                    setBusy(false);
                    setNote(null);
                    setError({
                      nextStep:
                        "Browsers cannot open a typed disk path. Next: use Choose folder (Edge, Chrome, or the Mac app), or Import folder for a one-shot copy.",
                      detail: `typed path · ${path.trim()}`,
                    });
                    return;
                  }
                  const store = await openOpfsAppData(path.trim());
                  const info = await inspectAppData(store);
                  setError(null);
                  setNote(
                    info.recognized
                      ? "This folder already has Joint Studio data — it will be used."
                      : "New browser storage. Projects stay in this browser until you choose a real folder.",
                  );
                  await finish(store, "opfs");
                } catch (err) {
                  showError(err, "use browser name");
                }
              }}
            >{t("Use this name")}</button>
            <p className="sub">{t("A short name stores projects only inside this browser.")}</p>
          </div>
        </div>
        {onCancel && (
          <button type="button" data-testid="data-dir-cancel" disabled={busy} onClick={onCancel}>{t("Cancel")}</button>
        )}
      </div>
    </div>
  );
}
