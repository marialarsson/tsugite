import { formatGalleryAgentLog, type GalleryAgentLogEntry } from "@joint-studio/core";
import { useState } from "react";
import { t } from "./i18n";
import { ModalPortal } from "./ModalPortal";

export function GalleryAgentLogModal({
  entries,
  onClose,
}: {
  entries: GalleryAgentLogEntry[];
  onClose: () => void;
}) {
  const [copied, setCopied] = useState(false);
  const text = formatGalleryAgentLog(entries);

  return (
    <ModalPortal>
      <div className="modal-backdrop" data-testid="gallery-agent-log-modal">
        <div className="modal modal-wide">
          <h2>{t("Agent log")}</h2>
          <p className="sub">{t("Local only. API keys are redacted. Copy this if you need help diagnosing a failed request.")}</p>
          <pre className="agent-log-text" data-testid="gallery-agent-log-text">
            {text || "No agent requests yet."}
          </pre>
          <div className="row">
            <button
              type="button"
              data-testid="gallery-agent-log-copy"
              disabled={!text}
              onClick={() => {
                void navigator.clipboard.writeText(text).then(() => {
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1500);
                });
              }}
            >
              {copied ? t("Copied") : t("Copy")}
            </button>
            <button type="button" className="primary" data-testid="gallery-agent-log-close" onClick={onClose}>{t("Close")}</button>
          </div>
        </div>
      </div>
    </ModalPortal>
  );
}
