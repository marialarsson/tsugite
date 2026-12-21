import {
  agentColorKindFromProvider,
  isBuiltInGalleryAgentId,
  isGalleryAgentPresetId,
  minSaveStrength,
  resolutionForAgentGallery,
  type GalleryAgentConfig,
  type GalleryAgentLogEntry,
  type GalleryAgentStatus,
  type GalleryAgentTask,
  type HostSession,
  type HostViewState,
} from "@joint-studio/core";
import { useState } from "react";
import { AgentColorSwatch } from "./agentDock/AgentColorSwatch";
import { GalleryAgentLogModal } from "./GalleryAgentLogModal";
import { GalleryAgentTaskList } from "./GalleryAgentTaskList";
import { t } from "./i18n";
import { AgentProviderForm } from "./settings/AgentProviderForm";

export function GalleryAgentPanel({
  host,
  view,
  timberCount,
  resolution,
  savedCount,
  folderLabel,
  agents,
  status,
  tasks,
  log,
  onHostChange,
  onAskAgent,
  onAddAgent,
  onRemoveAgent,
  onPauseTask,
  onResumeTask,
  onDeleteTask,
  templateName,
}: {
  host: HostSession;
  view: HostViewState;
  timberCount: number;
  resolution: number;
  savedCount: number;
  folderLabel: string | null;
  agents: Array<{ id: string; label: string; kind: string }>;
  status: GalleryAgentStatus | null;
  tasks: GalleryAgentTask[];
  log: GalleryAgentLogEntry[];
  onHostChange: (fn: (host: HostSession) => void) => void;
  onAskAgent: () => void;
  onAddAgent: (config: Omit<GalleryAgentConfig, "id">) => void;
  onRemoveAgent: (id: string) => void;
  onPauseTask: (id: string) => void;
  onResumeTask: (id: string) => void;
  onDeleteTask: (id: string) => void;
  templateName?: string | null;
}) {
  const [adding, setAdding] = useState(false);
  const [logOpen, setLogOpen] = useState(false);
  const askRes = resolutionForAgentGallery({ timberCount, resolution });
  const strengthFloor = minSaveStrength(askRes);

  return (
    <div className="gallery-agent">
      <label className="field">{t("Search")}<select
          data-testid="gallery-search"
          value={view.gallerySearch}
          onChange={(e) => {
            const gallerySearch = e.target.value as HostViewState["gallerySearch"];
            onHostChange((h) => h.setView({ gallerySearch }));
          }}
        >
          <option value="local">{t("Local search")}</option>
          <option value="agent">{t("Agent")}</option>
        </select>
      </label>
      {view.gallerySearch === "agent" && (
        <>
          <label className="field">
            <span className="gallery-agent-label">
              <AgentColorSwatch
                kind={agentColorKindFromProvider({
                  providerId: view.activeGalleryAgentId,
                  kind: agents.find((agent) => agent.id === view.activeGalleryAgentId)?.kind,
                })}
                testId="gallery-agent-swatch"
              />
              {t("Agent")}
            </span>
            <select
              data-testid="gallery-agent"
              value={view.activeGalleryAgentId ?? ""}
              onChange={(e) => {
                const id = e.target.value || null;
                onHostChange((h) => h.setView({ activeGalleryAgentId: id }));
              }}
            >
              {agents.length === 0 && <option value="">{t("None configured")}</option>}
              {agents.map((a) => (
                <option key={a.id} value={a.id}>
                  {t(a.label)}
                </option>
              ))}
            </select>
          </label>
          <div className="row">
            <button
              type="button"
              data-testid="gallery-ask-agent"
              disabled={agents.length === 0}
              onClick={onAskAgent}
            >
              {t(
                templateName
                  ? "Improve from template"
                  : savedCount > 0
                    ? "Ask for stronger"
                    : "Ask agent",
              )}
            </button>
            {view.activeGalleryAgentId && !isBuiltInGalleryAgentId(view.activeGalleryAgentId) && (
              <button
                type="button"
                data-testid="gallery-agent-delete"
                onClick={() => onRemoveAgent(view.activeGalleryAgentId!)}
              >{t("Remove")}</button>
            )}
            <button
              type="button"
              data-testid="gallery-agent-log-open"
              disabled={log.length === 0}
              onClick={() => setLogOpen(true)}
            >{t("Agent log")}</button>
          </div>
          <p className="sub" data-testid="gallery-agent-voxel-grid">
            {askRes}×{askRes} voxel grid
            {askRes > resolution
              ? ` · current ${resolution}×${resolution} will be raised for ${timberCount} timbers`
              : ` for ${timberCount} timbers`}
          </p>
          <p className="sub" data-testid="gallery-agent-min-strength">
            {timberCount >= 5 && savedCount === 0
              ? "Empty 5–6 timber cell: any geometrically valid joint is saved"
              : `Save only valid joints with strength ≥ ${strengthFloor} (glue + friction)`}
          </p>
          {savedCount > 0 && (
            <p className="sub" data-testid="gallery-agent-saved">
              {savedCount} joint{savedCount === 1 ? "" : "s"} saved
              {folderLabel ? ` in ${folderLabel}` : ""} · ask again for stronger ones
            </p>
          )}
        </>
      )}
      {!adding ? (
        <button
          type="button"
          data-testid="gallery-add-agent"
          onClick={() => setAdding(true)}
        >{t("Add agent")}</button>
      ) : (
        <AgentProviderForm
          host={host}
          testIdPrefix="gallery-agent"
          onCancel={() => setAdding(false)}
          onSave={(config) => {
            onAddAgent(config);
            setAdding(false);
            onHostChange((h) => h.setView({ gallerySearch: "agent" }));
          }}
        />
      )}
      <GalleryAgentTaskList
        tasks={tasks}
        onPause={onPauseTask}
        onResume={onResumeTask}
        onDelete={onDeleteTask}
      />
      {status && (status.phase === "done" || status.phase === "error" || status.error) && (
        <p className="sub" data-testid="gallery-agent-status">
          {status.error
            ? status.error
            : (status.message ?? `${status.accepted} valid · ${status.rejected} rejected`)}
        </p>
      )}
      {logOpen && <GalleryAgentLogModal entries={log} onClose={() => setLogOpen(false)} />}
    </div>
  );
}

const STORAGE_KEY = "woodstruct.galleryAgents";

export function loadGalleryAgentConfigs(): GalleryAgentConfig[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as GalleryAgentConfig[];
    if (!Array.isArray(parsed)) return [];
    return parsed.filter((c) => {
      if (!c.id || !c.kind) return false;
      if (isGalleryAgentPresetId(c.kind)) return Boolean(c.apiKey || c.authorization);
      return Boolean(c.url);
    });
  } catch {
    return [];
  }
}

export function saveGalleryAgentConfigs(configs: GalleryAgentConfig[]): void {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(configs));
}