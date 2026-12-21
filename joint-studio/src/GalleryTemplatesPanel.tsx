import type { HostSession, HostViewState, UserGalleryTemplate } from "@joint-studio/core";
import { useEffect, useState } from "react";
import { t } from "./i18n";

export function GalleryTemplatesPanel({
  view,
  templates,
  dirty,
  onHostChange,
}: {
  view: HostViewState;
  templates: UserGalleryTemplate[];
  dirty: boolean;
  onHostChange: (fn: (host: HostSession) => void) => void;
}) {
  const active = templates.find((t) => t.id === view.activeTemplateId) ?? null;
  const [name, setName] = useState(active?.name ?? "");

  useEffect(() => {
    setName(active?.name ?? "");
  }, [active?.id, active?.name]);

  return (
    <div className="gallery-templates">
      <label className="field">{t("Template name")}<input
          data-testid="gallery-template-name"
          type="text"
          value={name}
          placeholder={t("My starting joint")}
          onChange={(e) => setName(e.target.value)}
        />
      </label>
      <div className="row">
        <button
          type="button"
          className="primary"
          data-testid="gallery-template-save"
          disabled={name.trim().length === 0}
          onClick={() =>
            onHostChange((h) => {
              h.saveGalleryTemplate(name);
            })
          }
        >{t("Save as template")}</button>
        <button
          type="button"
          data-testid="gallery-template-save-changes"
          disabled={!active || !dirty}
          onClick={() => {
            if (!active) return;
            onHostChange((h) => {
              h.updateGalleryTemplate(active.id, name || active.name);
            });
          }}
        >{t("Save changes")}</button>
      </div>
      {active && (
        <p className="sub" data-testid="gallery-template-active">
          {t("Editing {name}", { name: active.name })}
          {dirty ? ` · ${t("unsaved changes")}` : ""}
          {active.valid ? "" : ` · ${t("invalid seed")}`}
        </p>
      )}
      {templates.length === 0 && (
        <p className="sub" data-testid="gallery-template-empty">{t("No templates yet — name the current joint and save it as a starting point.")}</p>
      )}
      {templates.map((template, i) => (
        <div key={template.id} className="gallery-template-row">
          <button
            type="button"
            className={`sug-card${template.id === view.activeTemplateId ? " is-active" : ""}`}
            data-testid={`gallery-template-${i}`}
            onClick={() => onHostChange((h) => { h.applyGalleryTemplate(template.id); })}
          >
            <strong data-testid={`gallery-template-${i}-name`}>{t(template.name)}</strong>
            <span className="sub">
              {template.timberCount} timbers · {template.resolution}×{template.resolution}
              {template.valid ? ` · strength ${template.strengthScore}` : " · invalid seed"}
            </span>
          </button>
          <button
            type="button"
            data-testid={`gallery-template-${i}-delete`}
            aria-label={t(`Delete template ${template.name}`)}
            onClick={() => onHostChange((h) => { h.deleteGalleryTemplate(template.id); })}
          >{t("Delete")}</button>
        </div>
      ))}
    </div>
  );
}
