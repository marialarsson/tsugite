import type {
  EvaluationResult,
  GalleryAgentConfig,
  GalleryAgentLogEntry,
  GalleryAgentStatus,
  GalleryAgentTask,
  GalleryEntry,
  HostSession,
  HostViewState,
  JointParams,
  JointSuggestion,
  PullEditSession,
  RankBy,
  UserGalleryTemplate,
} from "@joint-studio/core";
import { DesignControls } from "./DesignControls";
import { EvalDetails } from "./EvalDetails";
import { FabControls } from "./FabControls";
import { GalleryAgentPanel } from "./GalleryAgentPanel";
import { GalleryTemplatesPanel } from "./GalleryTemplatesPanel";
import { HeightFieldEditor } from "./HeightFieldEditor";
import { JointOpenSlider } from "./JointOpenSlider";
import { JoineryCatalog } from "./JoineryCatalog";
import { PullModePanel } from "./PullModeChrome";
import { TimberLegend } from "./TimberLegend";
import { t } from "./i18n";

const SAMPLES = [
  { label: "L_1", path: "/samples/L_1.tsu" },
  { label: "T_1", path: "/samples/T_1.tsu" },
  { label: "3_1", path: "/samples/3_1.tsu" },
  { label: "3_2", path: "/samples/3_2.tsu" },
  { label: "my_joint", path: "/samples/my_joint.tsu" },
  { label: "test_joint", path: "/samples/test_joint.tsu" },
];

function StageHeader({ num, title }: { num: string; title: string }) {
  return (
    <div className="stage-header">
      <span className="stage-num">{num}</span>
      <h2 className="stage-title">{t(title)}</h2>
    </div>
  );
}

export function StudioPanel({
  host,
  params,
  view,
  evaluation,
  timberIds,
  suggestions,
  gallery,
  galleryTemplates,
  galleryTemplateDirty,
  galleryAgents,
  galleryAgentStatus,
  galleryAgentTasks,
  galleryAgentLog,
  selected,
  highlightFaces,
  activeHf,
  pullSession,
  pullHeight,
  message,
  onHostChange,
  onLoadSample,
  onLoadShopBeam,
  onCatalogJointApplied,
  onOpenFile,
  onSaveJson,
  onToggleOpen,
  onSetJointOpen,
  onHfIndex,
  onSelectFace,
  onNudge,
  onExport,
  onApplySuggestion,
  onHoverSuggestion,
  onHoverGallery,
  onApplyGallery,
  onRefreshGallery,
  onOpenGalleryMode,
  onAskAgent,
  onAddAgent,
  onRemoveAgent,
  onPauseAgentTask,
  onResumeAgentTask,
  onDeleteAgentTask,
  onEndPull,
  dataDirPath,
  onChangeDataDir,
}: {
  host: HostSession;
  params: JointParams;
  view: HostViewState;
  evaluation: EvaluationResult;
  timberIds: ReturnType<HostSession["getTimberIdentities"]>;
  suggestions: JointSuggestion[];
  gallery: GalleryEntry[];
  galleryTemplates: UserGalleryTemplate[];
  galleryTemplateDirty: boolean;
  galleryAgents: Array<{ id: string; label: string; kind: string }>;
  galleryAgentStatus: GalleryAgentStatus | null;
  galleryAgentTasks: GalleryAgentTask[];
  galleryAgentLog: GalleryAgentLogEntry[];
  selected: [number, number] | null;
  highlightFaces: Array<[number, number]>;
  activeHf: number;
  pullSession: PullEditSession | null;
  pullHeight: number | false | null | undefined;
  message: string;
  onHostChange: (fn: (host: HostSession) => void) => void;
  onLoadSample: (path: string, label: string) => void;
  onLoadShopBeam?: () => void;
  onCatalogJointApplied?: (result: {
    ok: boolean;
    reason?: string;
    jointTypeId?: string;
    nameEn?: string;
  }) => void;
  onOpenFile: (file: File) => void;
  onSaveJson: () => void;
  onToggleOpen: () => void;
  onSetJointOpen: (ratio: number) => void;
  onHfIndex: (i: number) => void;
  onSelectFace: (c: [number, number]) => void;
  onNudge: (delta: number, region?: boolean) => void;
  onExport: () => void;
  onApplySuggestion: (i: number) => void;
  onHoverSuggestion: (i: number | null) => void;
  onHoverGallery: (i: number | null) => void;
  onApplyGallery: (i: number) => void;
  onRefreshGallery: () => void;
  onOpenGalleryMode: () => void;
  onAskAgent: () => void;
  onAddAgent: (config: Omit<GalleryAgentConfig, "id">) => void;
  onRemoveAgent: (id: string) => void;
  onPauseAgentTask: (id: string) => void;
  onResumeAgentTask: (id: string) => void;
  onDeleteAgentTask: (id: string) => void;
  onEndPull: () => void;
  dataDirPath: string | null;
  onChangeDataDir: () => void;
}) {
  return (
    <aside className="panel" data-testid="studio-panel">
      <header className="panel-header">
        <h1 className="brand" data-testid="app-title">{t("WoodStruct")}</h1>
        <p className="sub">{t("Joint studio")}</p>
        {dataDirPath && (
          <p className="sub data-dir-line">
            <span data-testid="data-dir-current">{dataDirPath}</span>
            <button type="button" data-testid="data-dir-change" onClick={onChangeDataDir}>{t("Change folder")}</button>
          </p>
        )}
      </header>

      <div className="panel-project">
        <div className="row samples">
          {SAMPLES.map((s) => (
            <button
              key={s.path}
              type="button"
              data-testid={`sample-${s.label}`}
              onClick={() => onLoadSample(s.path, s.label)}
            >
              {t(s.label)}
            </button>
          ))}
          {onLoadShopBeam ? (
            <button
              type="button"
              data-testid="sample-shop-60x60"
              onClick={onLoadShopBeam}
            >
              {t("60×60")}
            </button>
          ) : null}
        </div>

        <div className="row compact">
          <label className="file-btn" data-testid="open-file">{t("Open")}<input
              type="file"
              accept=".tsu,.json"
              hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onOpenFile(f);
                e.target.value = "";
              }}
            />
          </label>
          <button type="button" data-testid="save-json" onClick={onSaveJson}>{t("Save")}</button>
        </div>

        <TimberLegend identities={timberIds} />
      </div>

      <section className="stage stage-shape">
        <StageHeader num="1" title={t("Shape")} />
        <p className="stage-blurb">{t("Topology, height field, and pull edits")}</p>

        <button
          type="button"
          className="primary full"
          data-testid="toggle-open"
          onClick={onToggleOpen}
        >
          {view.openJoint ? t("Close joint") : t("Open/close joint")}
        </button>

        <JointOpenSlider ratio={view.openRatio} onChange={onSetJointOpen} />
        {(() => {
          const path = host.getJointAssemblyPath();
          const note = path.step?.note;
          if (!note || path.kind !== "sequence") return null;
          return (
            <p className="sub" data-testid="joint-assembly-step">
              {t(note)}
            </p>
          );
        })()}

        <DesignControls params={params} onChange={onHostChange} />

        <h3 className="panel-subhead">{t("Height field")}</h3>
        {params.heightFields.length > 1 && (
          <label className="field">{t("Interface")}<select
              data-testid="hf-index"
              value={activeHf}
              onChange={(e) => onHfIndex(Number(e.target.value))}
            >
              {params.heightFields.map((_, i) => (
                <option key={i} value={i}>
                  Field {i + 1}
                </option>
              ))}
            </select>
          </label>
        )}
        <HeightFieldEditor
          hf={params.heightFields[activeHf] ?? []}
          selected={selected}
          highlightFaces={highlightFaces}
          onSelect={onSelectFace}
        />
        <div className="row" data-testid="pull-controls">
          <button
            type="button"
            data-testid="pull-arrow-left"
            disabled={!pullSession && !highlightFaces.length && !selected}
            onClick={() => onNudge(-1)}
            title={t("Lower height (←)")}
          >{t("← Lower")}</button>
          <button
            type="button"
            data-testid="pull-arrow-right"
            disabled={!pullSession && !highlightFaces.length && !selected}
            onClick={() => onNudge(1)}
            title={t("Raise height (→)")}
          >{t("Raise →")}</button>
          <button type="button" data-testid="pull-up" onClick={() => onNudge(1)}>+1</button>
          <button type="button" data-testid="pull-down" onClick={() => onNudge(-1)}>−1</button>
          <button type="button" data-testid="pull-region" onClick={() => onNudge(1, true)}>{t("Region +1")}</button>
        </div>
        {pullSession ? (
          <PullModePanel
            session={pullSession}
            height={pullHeight}
            onDone={onEndPull}
          />
        ) : (
          <p className="sub">{t("Double-click a joint face to start pull edit")}</p>
        )}
        <div className="row">
          <button
            type="button"
            data-testid="randomize"
            onClick={() => onHostChange((h) => { h.randomize(); })}
          >{t("Randomize (R)")}</button>
          <button
            type="button"
            data-testid="clear"
            onClick={() => onHostChange((h) => { h.clearGeometry(); })}
          >{t("Clear (C)")}</button>
        </div>
      </section>

      <section className="stage stage-inspect">
        <StageHeader num="2" title={t("Inspect")} />
        <p className="stage-blurb">{t("Validity overlays, suggestions, and gallery")}</p>

        <label className="check">
          <input
            type="checkbox"
            checked={view.showFeedback}
            onChange={(e) => onHostChange((h) => { h.setView({ showFeedback: e.target.checked }); })}
            data-testid="toggle-feedback"
          />{t("Show feedback (F)")}</label>
        <label className="check">
          <input
            type="checkbox"
            checked={view.showSuggestions}
            onChange={(e) => onHostChange((h) => { h.setView({ showSuggestions: e.target.checked }); })}
            data-testid="toggle-suggestions"
          />{t("Show suggestions (S)")}</label>
        <label className="check">
          <input
            type="checkbox"
            checked={view.showContactTextures}
            onChange={(e) => onHostChange((h) => { h.setView({ showContactTextures: e.target.checked }); })}
            data-testid="toggle-contact"
          />{t("Glue / contact area (g)")}</label>
        <label className="check">
          <input
            type="checkbox"
            checked={view.showFrictionTextures}
            onChange={(e) => onHostChange((h) => { h.setView({ showFrictionTextures: e.target.checked }); })}
            data-testid="toggle-friction"
          />{t("Friction area (h)")}</label>
        <label className="check">
          <input
            type="checkbox"
            checked={view.galleryMode}
            onChange={(e) => onHostChange((h) => { h.setView({ galleryMode: e.target.checked }); })}
            data-testid="toggle-gallery-mode"
          />{t("Gallery mode (G)")}</label>
        <label className="field">{t("Rank by")}<select
            data-testid="rank-by"
            value={view.rankBy}
            onChange={(e) => {
              onHostChange((h) => {
                h.setView({ rankBy: e.target.value as RankBy });
                h.refreshGallery();
              });
            }}
          >
            <option value="strength">{t("Joint strength")}</option>
            <option value="friction">{t("Friction area")}</option>
            <option value="contact">{t("Glue / contact area")}</option>
          </select>
        </label>

        <h3 className="panel-subhead">{t("Nearby suggestions")}</h3>
        <p className="sub">{t("Valid joints 1–2 edits away (hover to preview)")}</p>
        {!view.showSuggestions && <p className="sub">{t("Hidden (S)")}</p>}
        {view.showSuggestions && suggestions.length === 0 && (
          <p className="sub">
            {evaluation.valid ? t("Joint is valid — no fixes needed.") : t("No nearby valid joints found.")}
          </p>
        )}
        {view.showSuggestions &&
          suggestions.map((s, i) => (
            <button
              key={i}
              type="button"
              className="sug-card"
              data-testid={`suggestion-${i}`}
              onMouseEnter={() => onHoverSuggestion(i)}
              onMouseLeave={() => onHoverSuggestion(null)}
              onClick={() => onApplySuggestion(i)}
            >
              <strong>{s.editDistance}-edit fix</strong>
              <span className="sub">
                strength {s.strengthScore} · glue {s.contactScore} · fric{" "}
                {s.frictionScore}
              </span>
            </button>
          ))}

        <h3 className="panel-subhead">{t("Gallery")}</h3>
        <label className="field">{t("Library")}<select
            data-testid="gallery-library"
            value={view.galleryLibrary}
            onChange={(e) => {
              const galleryLibrary = e.target.value as HostViewState["galleryLibrary"];
              onHostChange((h) => h.setView({ galleryLibrary }));
            }}
          >
            <option value="suggested">{t("Suggested")}</option>
            <option value="mine">{t("My templates")}</option>
          </select>
        </label>
        {view.galleryMode ? (
          <p className="sub">
            {t("Browse wireframe joints in the viewport · {n} designs · click one to start editing", { n: gallery.length })}
          </p>
        ) : (
          <p className="sub">
            {view.galleryLibrary === "mine"
              ? t("Your named starting joints for this topology.")
              : view.gallerySearch === "agent"
                ? t("Agent proposals, strongest first after host evaluation.")
                : t("Quick picks, strongest first (open gallery for the full grid).")}
          </p>
        )}
        {view.galleryLibrary === "mine" && (
          <GalleryTemplatesPanel
            view={view}
            templates={galleryTemplates}
            dirty={galleryTemplateDirty}
            onHostChange={onHostChange}
          />
        )}
        <GalleryAgentPanel
          host={host}
          view={view}
          timberCount={params.timberCount}
          resolution={params.resolution}
          savedCount={view.gallerySearch === "agent" ? gallery.length : 0}
          folderLabel={dataDirPath}
          agents={galleryAgents}
          status={galleryAgentStatus}
          tasks={galleryAgentTasks}
          log={galleryAgentLog}
          onHostChange={onHostChange}
          onAskAgent={onAskAgent}
          onAddAgent={onAddAgent}
          onRemoveAgent={onRemoveAgent}
          onPauseTask={onPauseAgentTask}
          onResumeTask={onResumeAgentTask}
          onDeleteTask={onDeleteAgentTask}
          templateName={host.getActiveTemplate()?.name ?? null}
        />
        {!view.galleryMode && (
          <div className="row">
            {gallery.map((g, i) => (
              <button
                key={g.id}
                type="button"
                data-testid={`gallery-${i}`}
                title={t(g.label)}
                aria-label={t("Gallery joint {n}, strength {score}", { n: i + 1, score: g.strengthScore })}
                onMouseEnter={() => onHoverGallery(i)}
                onMouseLeave={() => onHoverGallery(null)}
                onClick={() => onApplyGallery(i)}
              >
                {i + 1}
                <span className="gallery-quick-strength" data-testid={`gallery-${i}-strength`}>
                  {g.strengthScore}
                </span>
              </button>
            ))}
          </div>
        )}
        <div className="row">
          <button type="button" data-testid="gallery-refresh" onClick={onRefreshGallery}>{t("↻ Refresh")}</button>
          {!view.galleryMode && (
            <button type="button" data-testid="open-gallery-mode" onClick={onOpenGalleryMode}>{t("Open gallery")}</button>
          )}
        </div>
        {gallery.length === 0 && view.galleryLibrary === "suggested" && (
          <p className="sub">
            {view.gallerySearch === "agent"
              ? t("No agent proposals yet — ask the built-in search or another agent. Valid joints are saved in this folder.")
              : t("No gallery entries yet — click ↻, ask an agent, or lower resolution.")}
          </p>
        )}
      </section>

      <section className="stage stage-joinery-catalog">
        <StageHeader num="2b" title={t("Joinery catalog")} />
        <JoineryCatalog
          host={host}
          onOpenVoxelGallery={onOpenGalleryMode}
          onApplied={onCatalogJointApplied}
        />
      </section>

      <section className="stage stage-mill">
        <StageHeader num="3" title={t("Mill")} />
        <p className="stage-blurb">{t("Tool settings and CNC export")}</p>
        <FabControls
          params={params}
          viewShowPath={view.showMillingPath}
          onChange={onHostChange}
          onExport={onExport}
          catalogActive={view.catalogJointId != null}
        />
      </section>

      <div className="panel-footer">
        <EvalDetails evaluation={evaluation} />
        <p className="sub status-message" data-testid="status-message">{t(message)}</p>
      </div>
    </aside>
  );
}
