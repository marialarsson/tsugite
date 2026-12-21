import {
  GALLERY_AGENT_PRESETS,
  galleryAgentPreset,
  isGalleryAgentPresetId,
  type GalleryAgentConfig,
  type HostSession,
} from "@joint-studio/core";
import { useEffect, useState } from "react";
import { t } from "../i18n";
import { useProviderModels } from "./useProviderModels";

/** Add a Cursor / Claude / Grok / custom HTTP agent. Same form for Settings and Gallery. */
export function AgentProviderForm({
  host,
  onSave,
  onCancel,
  testIdPrefix = "agent",
}: {
  host: HostSession;
  onSave: (config: Omit<GalleryAgentConfig, "id">) => void;
  onCancel: () => void;
  testIdPrefix?: string;
}) {
  const [kind, setKind] = useState<GalleryAgentConfig["kind"]>("cursor");
  const [label, setLabel] = useState("Cursor");
  const [url, setUrl] = useState(galleryAgentPreset("cursor")!.url);
  const [apiKey, setApiKey] = useState("");
  const [model, setModel] = useState(galleryAgentPreset("cursor")!.model);
  const preset = isGalleryAgentPresetId(kind) ? galleryAgentPreset(kind) : undefined;
  const listed = useProviderModels(host, kind, preset ? url : "", preset ? apiKey : "", preset?.model ?? "");
  const modelIds = modelOptions(listed.models, model);

  useEffect(() => {
    if (!preset) return;
    if (listed.sourceKey !== `${kind}\0${url.trim()}`) return;
    if (model && !listed.models.includes(model) && listed.models[0]) {
      setModel(listed.models[0]);
    }
  }, [preset, listed.sourceKey, listed.models, kind, url, model]);

  return (
    <form
      className="settings-agent-form"
      data-testid={`${testIdPrefix}-form`}
      onSubmit={(event) => {
        event.preventDefault();
        const key = apiKey.trim();
        if (preset) {
          onSave({
            label: label.trim() || preset.label,
            kind: preset.id,
            url: url.trim() || preset.url,
            model: model.trim() || preset.model,
            apiKey: key,
          });
        } else {
          onSave({
            label: label.trim() || "Agent",
            kind,
            url: url.trim(),
            authorization: key || undefined,
          });
        }
      }}
    >
      <label className="field">
        {t("Provider")}
        <select
          data-testid={`${testIdPrefix}-kind`}
          value={kind}
          onChange={(event) => {
            const next = event.target.value as GalleryAgentConfig["kind"];
            setKind(next);
            const nextPreset = isGalleryAgentPresetId(next) ? galleryAgentPreset(next) : undefined;
            setLabel(nextPreset?.label ?? (next === "http" ? "HTTP agent" : "Prompt agent"));
            setUrl(nextPreset?.url ?? "");
            setModel(nextPreset?.model ?? "");
          }}
        >
          {GALLERY_AGENT_PRESETS.map((p) => (
            <option key={p.id} value={p.id}>
              {t(p.label)}
            </option>
          ))}
          <option value="prompt">{t("Custom prompt URL")}</option>
          <option value="http">{t("Custom HTTP JSON")}</option>
        </select>
      </label>
      <label className="field">
        {t("Name")}
        <input
          data-testid={`${testIdPrefix}-label`}
          value={label}
          onChange={(event) => setLabel(event.target.value)}
        />
      </label>
      <label className="field">
        {t("Endpoint")}
        <input
          className="settings-agent-url"
          data-testid={`${testIdPrefix}-url`}
          type="url"
          required
          value={url}
          onChange={(event) => setUrl(event.target.value)}
        />
      </label>
      {preset ? (
        <label className="field">
          {t("Model")}
          <select
            data-testid={`${testIdPrefix}-model`}
            value={model}
            onChange={(event) => setModel(event.target.value)}
            aria-label={t("Model")}
          >
            {modelIds.map((id) => (
              <option key={id} value={id}>
                {id}
              </option>
            ))}
          </select>
          {listed.status === "loading" ? (
            <span className="kitchen-note" data-testid={`${testIdPrefix}-models-status`}>
              {t("Loading models…")}
            </span>
          ) : null}
          {listed.status === "error" ? (
            <span className="kitchen-note" data-testid={`${testIdPrefix}-models-status`}>
              {t("Could not load models.")}
            </span>
          ) : null}
        </label>
      ) : null}
      <label className="field">
        {t("API key")}
        <input
          data-testid={`${testIdPrefix}-auth`}
          type="password"
          autoComplete="off"
          required={Boolean(preset)}
          placeholder={t(preset ? preset.apiKeyHint : "optional")}
          value={apiKey}
          onChange={(event) => setApiKey(event.target.value)}
        />
      </label>
      <div className="settings-mcp-actions">
        <button type="submit" className="primary" data-testid={`${testIdPrefix}-save`}>
          {t("Save agent")}
        </button>
        <button type="button" data-testid={`${testIdPrefix}-cancel`} onClick={onCancel}>
          {t("Cancel")}
        </button>
      </div>
    </form>
  );
}

function modelOptions(models: string[], current: string): string[] {
  if (!current || models.includes(current)) return models;
  return [current, ...models];
}
