import {
  HostSession,
  createLocalGalleryAgent,
  galleryAgentFromConfig,
  galleryTopologyKey,
  getSameHeightNeighbors,
  isBuiltInGalleryAgentId,
  pullCandidateQuads,
  resolvePullTarget,
  stepPullHeight,
  suggestionVoxelDiff,
  type GalleryAgentConfig,
  type MeshData,
  type PullEditSession,
} from "@joint-studio/core";
import { useEffect, useMemo, useState } from "react";
import { ContinuumStressOverlay } from "./ContinuumStressOverlay";
import { DataDirectoryModal } from "./DataDirectoryModal";
import { loadGalleryAgentConfigs, saveGalleryAgentConfigs } from "./GalleryAgentPanel";
import { GalleryView } from "./GalleryView";
import { JointValidityBanner } from "./JointValidityBanner";
import { JointViewer, type FacePick } from "./JointViewer";
import { LanguageSelect } from "./LanguageSelect";
import { OverlayLegend } from "./OverlayLegend";
import { PullModeBanner } from "./PullModeChrome";
import { StabilityIssuesPanel } from "./StabilityIssuesPanel";
import { StudioErrorBoundary } from "./StudioErrorBoundary";
import { StudioPanel } from "./StudioPanel";
import { downloadBytes } from "./appDataBrowser";
import { downloadTextFiles } from "./downloadTextFiles";
import { galleryAgentFetch } from "./galleryAgentFetch";
import { getLocale, isLocale, onLocaleChange, rememberLocale, setLocale, storedLocale, t } from "./i18n";
import { persistAgents, useAppData } from "./useAppData";

export function App() {
  const host = useMemo(() => {
    const session = new HostSession();
    session.setGalleryAgentFetch(galleryAgentFetch);
    return session;
  }, []);

  useEffect(() => {
    if (import.meta.env.DEV) {
      (window as Window & { __jointStudioHost?: HostSession }).__jointStudioHost = host;
      return () => {
        delete (window as Window & { __jointStudioHost?: HostSession }).__jointStudioHost;
      };
    }
  }, [host]);

  const [, bump] = useState(0);
  const [, setLocaleState] = useState(() => {
    const stored = storedLocale();
    if (stored && isLocale(stored)) setLocale(stored);
    return getLocale();
  });
  const refresh = () => bump((n) => n + 1);
  const appData = useAppData(host);

  const params = host.getJointParams();
  const evaluation = host.evaluate();
  const stabilityIssues = host.stabilityIssues();
  const continuumOverlay = host.continuumUtilizationOverlay();
  const frameAssembly = host.getAssembly();
  const view = host.getViewState();
  const mesh = host.getMesh();
  const lineGeometry = host.getLineGeometry();
  const suggestions = view.gallerySearch === "agent" ? [] : host.getSuggestions();
  const overlays =
    view.showFeedback || view.showContactTextures || view.showFrictionTextures
      ? host.getOverlays()
      : null;
  const timberIds = host.getTimberIdentities();
  const timberLabels = host.getTimberLabelAnchors();
  const pathPreviews = view.showMillingPath ? host.getToolpathPreview() : [];
  const gallery = host.getGallery(view.galleryMode ? 256 : 12);

  const [galleryPick, setGalleryPick] = useState<number | null>(null);
  const [selected, setSelected] = useState<[number, number] | null>(null);
  const [hoverFaces, setHoverFaces] = useState<Array<[number, number]> | null>(null);
  const [pullSession, setPullSession] = useState<PullEditSession | null>(null);
  const [hfIndex, setHfIndex] = useState(0);
  const [hoverSug, setHoverSug] = useState<number | null>(null);
  const [hoverGal, setHoverGal] = useState<number | null>(null);
  const [message, setMessage] = useState(
    "Hover a face to mark · click-drag to pull · ←/→ also steps · Esc done",
  );
  const [agentConfigs, setAgentConfigs] = useState<GalleryAgentConfig[]>(() =>
    typeof localStorage === "undefined" ? [] : loadGalleryAgentConfigs(),
  );

  useEffect(() => {
    document.documentElement.lang = getLocale();
    return onLocaleChange((next) => {
      rememberLocale(next);
      document.documentElement.lang = next;
      setLocaleState(next);
    });
  }, []);

  useEffect(() => {
    if (appData.hydratedAgents) setAgentConfigs(appData.hydratedAgents);
  }, [appData.hydratedAgents]);

  useEffect(() => {
    return host.onGalleryAgentProgress((status) => {
      refresh();
      if (status.message) setMessage(status.message);
    });
  }, [host]);

  const topologyKey = galleryTopologyKey(params);
  useEffect(() => {
    if (!appData.store) return;
    void host.tryHydrateGalleryFromAppData().then((ok) => {
      if (!ok) return;
      const status = host.getGalleryAgentStatus();
      if (status?.message) setMessage(status.message);
      refresh();
    });
  }, [host, appData.store, topologyKey]);

  useEffect(() => {
    host.replaceGalleryAgents([
      createLocalGalleryAgent(),
      ...agentConfigs.map((config) =>
        galleryAgentFromConfig(config, galleryAgentFetch, (entry) => {
          host.appendGalleryAgentLog(entry);
        }),
      ),
    ]);
    refresh();
  }, [agentConfigs, host]);

  const suggestionPreview = useMemo(() => {
    if (hoverSug !== null) {
      const diff = host.getSuggestionDiff(hoverSug);
      if (!diff) return null;
      return { ...diff, origin: -params.resolution / 2 };
    }
    if (hoverGal !== null) {
      const entry = gallery[hoverGal];
      if (!entry) return null;
      const diff = suggestionVoxelDiff(params, params.heightFields, entry.heightFields);
      return { ...diff, origin: -params.resolution / 2 };
    }
    return null;
  }, [hoverSug, hoverGal, host, params, gallery, suggestions.length, evaluation.valid]);

  const activeHf = Math.min(hfIndex, Math.max(0, params.heightFields.length - 1));
  const highlightFaces = pullSession?.faces ?? hoverFaces ?? (selected ? [selected] : []);
  const hoverField = pullSession?.fieldIndex ?? activeHf;
  const hoverDir = pullSession?.faceDir ?? 1;
  const hoverQuads = host.getHoverHighlight(highlightFaces, hoverField, hoverDir);
  const pullCandidates = useMemo(() => {
    if (!pullSession) return null;
    return pullCandidateQuads(params, pullSession, view.openRatio);
  }, [pullSession, params, view.openRatio]);

  function endPullSession(msg?: string) {
    setPullSession(null);
    if (msg) setMessage(msg);
  }

  function stepPull(delta: -1 | 1, sessionOverride?: PullEditSession) {
    const session = sessionOverride ?? pullSession;
    if (!session) return;
    const seed = session.faces[0];
    if (!seed) return;
    const hf = params.heightFields[session.fieldIndex];
    const current = hf?.[seed[0]]?.[seed[1]] ?? 0;
    const next = stepPullHeight(current, delta, params.resolution);
    if (next === current) return;
    host.editFaces({
      faces: session.faces,
      height: next,
      timberIndex: session.fieldIndex + session.faceDir,
      faceDir: session.faceDir,
    });
    refresh();
    setMessage(
      session.faces.length > 1
        ? `Pull height → ${next} (${session.faces.length} faces) · ←/→ · Esc done`
        : `Pull face [${seed[0]},${seed[1]}] → ${next} · ←/→ · Esc done`,
    );
  }

  function beginPullSession(
    faces: Array<[number, number]>,
    fieldIndex = activeHf,
    faceDir: 0 | 1 = 1,
  ): PullEditSession {
    const session: PullEditSession = { faces, fieldIndex, faceDir };
    setSelected(faces[0] ?? [0, 0]);
    setHoverFaces(faces);
    setHfIndex(fieldIndex);
    setPullSession(session);
    const h = params.heightFields[fieldIndex]?.[faces[0][0]]?.[faces[0][1]] ?? 0;
    setMessage(
      `Editing T-${String(fieldIndex + faceDir + 1).padStart(2, "0")} face [${faces[0][0]},${faces[0][1]}] at h=${h} · ←/→ · Esc done`,
    );
    return session;
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        e.target instanceof HTMLSelectElement
      ) {
        return;
      }
      if (pullSession && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
        e.preventDefault();
        stepPull(e.key === "ArrowRight" ? 1 : -1);
        return;
      }
      if (pullSession && e.key === "Enter") {
        e.preventDefault();
        endPullSession("Pull edit finished.");
        return;
      }
      if (e.key === "Escape") {
        e.preventDefault();
        if (pullSession) endPullSession("Pull edit finished.");
        setHoverFaces(null);
        setSelected(null);
        setGalleryPick(null);
        return;
      }
      if (e.code === "Space") {
        if (e.repeat) return;
        e.preventDefault();
        host.toggleOpenJoint();
        refresh();
      } else if (e.key.toLowerCase() === "f") {
        host.setView({ showFeedback: !host.getViewState().showFeedback });
        refresh();
      } else if (e.key.toLowerCase() === "s") {
        host.setView({ showSuggestions: !host.getViewState().showSuggestions });
        refresh();
      } else if (e.key.toLowerCase() === "a") {
        const on = !(
          host.getViewState().showContactTextures || host.getViewState().showFrictionTextures
        );
        host.setView({ showContactTextures: on, showFrictionTextures: on });
        refresh();
      } else if (e.key.toLowerCase() === "g") {
        host.setView({ galleryMode: !host.getViewState().galleryMode });
        refresh();
      } else if (e.key.toLowerCase() === "m") {
        host.setView({ showMillingPath: !host.getViewState().showMillingPath });
        refresh();
      } else if (e.key.toLowerCase() === "e") {
        exportCnc();
      } else if (e.key.toLowerCase() === "r") {
        host.randomize();
        refresh();
        setMessage("Randomized geometry.");
      } else if (e.key.toLowerCase() === "c") {
        host.clearGeometry();
        refresh();
        setMessage("Cleared height fields.");
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  async function loadSample(path: string, label: string) {
    const res = await fetch(path);
    host.importTsu(await res.text(), label);
    endPullSession();
    refresh();
    setMessage(`Imported ${label}`);
  }

  function loadShopBeam() {
    const result = host.loadShopBeamJoint("sec-60x60");
    endPullSession();
    refresh();
    setMessage(
      result.applied
        ? `Shop beam ${result.widthMm}×${result.thicknessMm} mm`
        : `Shop beam ${result.widthMm}×${result.thicknessMm} mm — no gallery entry yet`,
    );
  }

  async function onOpenFile(file: File) {
    const text = await file.text();
    if (file.name.endsWith(".json")) host.loadAssemblyJson(text);
    else host.importTsu(text, file.name.replace(/\.tsu$/i, ""));
    refresh();
    setMessage(`Opened ${file.name}`);
  }

  function saveJson() {
    downloadText(`${host.getAssembly().name || "joint"}.json`, host.saveAssemblyJson(), "application/json");
    setMessage("Saved project JSON.");
  }

  function exportCnc() {
    if (host.catalogJointActive()) {
      setMessage("3-axis voxel CNC toolpaths and G-code export are only available for voxel joints.");
      return;
    }
    const result = host.exportCnc();
    const base = host.getAssembly().name || "joint";
    const files = Object.entries(result.files).map(([label, content]) => ({
      name: `${base}_${label}.${result.extension}`,
      content,
      type: "text/plain",
    }));
    if (files.length === 0) {
      setMessage("Nothing to export — check the milling bit against the voxel size.");
      return;
    }
    downloadTextFiles(files, `${base}-${result.extension}.zip`);
    setMessage(`Exported ${result.extension}. Simulate in CAMotics (G-code) when applicable.`);
  }

  function nudge(delta: number, region = false) {
    let session = pullSession;
    if (!session || region) {
      const face = selected ?? hoverFaces?.[0] ?? null;
      if (!face) return;
      const faces = region
        ? getSameHeightNeighbors(params.heightFields[activeHf] ?? [], face)
        : hoverFaces && hoverFaces.length > 0
          ? hoverFaces
          : [face];
      session = beginPullSession(faces, activeHf);
    }
    stepPull(delta > 0 ? 1 : -1, session);
  }

  function onFaceActivate(pick: FacePick, opts: { shift: boolean }) {
    const target = resolvePullTarget(params, pick);
    if (!target) {
      setMessage("No editable interface on this timber face — try a joint face along the sliding axis.");
      return;
    }
    const hf = params.heightFields[target.fieldIndex];
    const faces = opts.shift && hf ? getSameHeightNeighbors(hf, target.face) : [target.face];
    beginPullSession(faces, target.fieldIndex, target.faceDir);
  }

  function onFaceHover(pick: FacePick | null, opts: { shift: boolean }) {
    if (pullSession) return;
    if (!pick) {
      setHoverFaces(null);
      return;
    }
    const target = resolvePullTarget(params, pick);
    if (!target) {
      setHoverFaces(null);
      return;
    }
    setSelected(target.face);
    setHfIndex(target.fieldIndex);
    const hf = params.heightFields[target.fieldIndex];
    if (!hf) {
      setHoverFaces([target.face]);
      return;
    }
    setHoverFaces(opts.shift ? getSameHeightNeighbors(hf, target.face) : [target.face]);
  }

  function onTimberAction(timber: number, action: "to-t" | "flip-l" | "rotate") {
    if (action === "rotate") {
      const ax = params.fixedSides[timber]?.[0]?.ax ?? 0;
      host.rotateTimber(timber, ((ax + 1) % 3) as 0 | 1 | 2, true);
    } else {
      host.moveTimber(timber, action);
    }
    refresh();
    setMessage(`Timber ${String.fromCharCode(65 + timber)}: ${action}`);
  }

  const pullHeight =
    pullSession &&
    (params.heightFields[pullSession.fieldIndex]?.[pullSession.faces[0][0]]?.[
      pullSession.faces[0][1]
    ] ??
      0);

  function onHostChange(fn: (h: HostSession) => void) {
    fn(host);
    refresh();
  }

  function askAgent() {
    if (host.listGalleryAgents().length === 0) {
      setMessage("Add an agent first (HTTP JSON or a Cursor prompt sidecar).");
      return;
    }
    try {
      const seed = host.getActiveTemplate();
      const task = host.startAgentGalleryTask();
      setMessage(
        seed ? `Improving “${seed.name}” — only valid joints will be saved.` : task.message,
      );
      refresh();
    } catch (err) {
      setMessage(err instanceof Error ? err.message : "Agent request failed.");
      refresh();
    }
  }

  function addAgent(config: Omit<GalleryAgentConfig, "id">) {
    const next: GalleryAgentConfig[] = [
      ...agentConfigs,
      { ...config, id: `agent-${crypto.randomUUID()}` },
    ];
    setAgentConfigs(next);
    saveGalleryAgentConfigs(next);
    void persistAgents(appData.store, next);
    const addedId = next[next.length - 1]!.id;
    host.setView({ gallerySearch: "agent", activeGalleryAgentId: addedId });
    refresh();
  }

  function removeAgent(id: string) {
    if (isBuiltInGalleryAgentId(id)) return;
    const next = agentConfigs.filter((c) => c.id !== id);
    setAgentConfigs(next);
    saveGalleryAgentConfigs(next);
    void persistAgents(appData.store, next);
    refresh();
  }

  return (
    <div className="app">
      <header className="studio-switch">
        <div className="studio-leading">
          <span className="studio-mark">{t("Joint studio")}</span>
        </div>
        <div className="studio-modes" role="group" aria-label={t("Joint studio")}>
          <LanguageSelect />
        </div>
      </header>

      <StudioErrorBoundary name="Joint studio">
        <StudioPanel
          host={host}
          params={params}
          view={view}
          evaluation={evaluation}
          timberIds={timberIds}
          suggestions={suggestions}
          gallery={gallery}
          galleryTemplates={host.listGalleryTemplates()}
          galleryTemplateDirty={host.isActiveTemplateDirty()}
          galleryAgents={host.listGalleryAgents()}
          galleryAgentStatus={host.getGalleryAgentStatus()}
          galleryAgentTasks={host.listAgentGalleryTasks()}
          galleryAgentLog={host.getGalleryAgentLog()}
          selected={selected}
          highlightFaces={highlightFaces}
          activeHf={activeHf}
          pullSession={pullSession}
          pullHeight={pullHeight}
          message={message}
          onHostChange={onHostChange}
          onLoadSample={(path, label) => void loadSample(path, label)}
          onLoadShopBeam={loadShopBeam}
          onCatalogJointApplied={(result) => {
            refresh();
            if (result.ok) {
              setMessage(
                result.jointTypeId === "tsugite-voxel"
                  ? t("Voxel joint — edit the height field or open the gallery.")
                  : t("Showing {name} on shop stock in the viewport.", {
                      name: t(result.nameEn ?? result.jointTypeId ?? ""),
                    }),
              );
            } else if (result.reason === "planned") {
              setMessage(
                t("{name} is planned — encode ratios from a source note before it can be shown.", {
                  name: t(result.nameEn ?? result.jointTypeId ?? ""),
                }),
              );
            } else {
              setMessage(
                t("Could not show that joint ({reason}).", {
                  reason: result.reason ?? "unknown",
                }),
              );
            }
          }}
          onOpenFile={(file) => void onOpenFile(file)}
          onSaveJson={saveJson}
          onToggleOpen={() => {
            host.toggleOpenJoint();
            refresh();
          }}
          onSetJointOpen={(ratio) => {
            host.setJointOpen(ratio);
            refresh();
          }}
          onHfIndex={setHfIndex}
          onSelectFace={(c) => {
            setSelected(c);
            setHoverFaces([c]);
          }}
          onNudge={nudge}
          onExport={exportCnc}
          onApplySuggestion={(i) => {
            host.applySuggestion(i);
            setHoverSug(null);
            refresh();
            setMessage(`Applied ${suggestions[i]?.editDistance ?? "?"}-edit suggestion`);
          }}
          onHoverSuggestion={(i) => {
            if (i !== null) setHoverGal(null);
            setHoverSug(i);
          }}
          onHoverGallery={(i) => {
            if (i !== null) setHoverSug(null);
            setHoverGal(i);
          }}
          onApplyGallery={(i) => {
            host.applyGalleryEntry(i);
            setHoverGal(null);
            setGalleryPick(i);
            refresh();
            setMessage(`Loaded ${gallery[i]?.label ?? "gallery joint"}`);
          }}
          onRefreshGallery={() => {
            if (host.getViewState().gallerySearch === "agent") {
              void askAgent();
              return;
            }
            host.refreshGallery();
            refresh();
            setMessage("Gallery refreshed.");
          }}
          onOpenGalleryMode={() => {
            host.setView({ galleryMode: true });
            refresh();
          }}
          onAskAgent={() => askAgent()}
          onAddAgent={addAgent}
          onRemoveAgent={removeAgent}
          onPauseAgentTask={(id) => {
            host.pauseAgentGalleryTask(id);
            refresh();
          }}
          onResumeAgentTask={(id) => {
            host.resumeAgentGalleryTask(id);
            refresh();
          }}
          onDeleteAgentTask={(id) => {
            host.deleteAgentGalleryTask(id);
            refresh();
          }}
          onEndPull={() => endPullSession("Pull edit finished.")}
          dataDirPath={appData.store?.displayPath ?? host.getAppDataPath()}
          onChangeDataDir={() => appData.setNeedsFolder(true)}
        />

        <main
          className={`viewport ${pullSession ? "viewport-pull-editing" : ""} ${view.galleryMode ? "viewport-gallery" : ""}`}
          data-testid="main-viewport"
        >
          <JointValidityBanner valid={evaluation.valid} name={host.getStudioJointTitle()} />
          <StabilityIssuesPanel
            issues={stabilityIssues}
            onWaive={(issueId, reason) => {
              try {
                host.waiveStabilityIssue(issueId, reason);
                refresh();
                setMessage(t("A waiver is not a building stamp."));
              } catch (error) {
                setMessage(error instanceof Error ? error.message : t("A waiver is not a building stamp."));
              }
            }}
          />
          {continuumOverlay ? (
            <ContinuumStressOverlay mesh={continuumOverlay.mesh} result={continuumOverlay.result} />
          ) : null}
          {view.galleryMode ? (
            <GalleryView
              entries={gallery}
              baseParams={params}
              library={view.galleryLibrary}
              rankBy={view.rankBy}
              selectedIndex={galleryPick}
              onHover={(i) => setHoverGal(i)}
              onClose={() => {
                host.setView({ galleryMode: false });
                refresh();
                setMessage("Returned to editor.");
              }}
              onApplyResolution={(resolution) => {
                host.setResolution(resolution);
                host.refreshGallery();
                refresh();
                setMessage(`Resolution set to ${resolution} — gallery refreshed.`);
              }}
              onAskAgent={() => void askAgent()}
              onSelect={(i) => {
                const ok = host.applyGalleryEntry(i);
                if (!ok) {
                  setMessage("Could not load gallery joint.");
                  return;
                }
                setGalleryPick(i);
                setHoverGal(null);
                setPullSession(null);
                host.setView({ galleryMode: false });
                refresh();
                setMessage(`Started from gallery #${i + 1} — edit freely.`);
              }}
            />
          ) : (
            <>
              {pullSession && (
                <PullModeBanner
                  session={pullSession}
                  height={pullHeight}
                  onExit={() => endPullSession("Pull edit finished.")}
                />
              )}
              <JointViewer
                mesh={mesh as MeshData}
                lineGeometry={lineGeometry}
                pathPreviews={pathPreviews}
                overlays={overlays}
                showFeedback={view.showFeedback && !view.catalogJointId}
                showContactTextures={view.showContactTextures && !view.catalogJointId}
                showFrictionTextures={view.showFrictionTextures && !view.catalogJointId}
                suggestionPreview={view.catalogJointId ? null : suggestionPreview}
                timberLabels={timberLabels}
                jointParams={params}
                catalogJointId={view.catalogJointId}
                openRatio={view.openRatio}
                hoverQuads={view.catalogJointId ? undefined : hoverQuads}
                pullCandidates={view.catalogJointId ? undefined : pullCandidates ?? undefined}
                editing={!!pullSession && !view.catalogJointId}
                stabilityTintActive={host.stabilityTintMemberIds().length > 0}
                frameAssembly={frameAssembly}
                stabilityIssues={stabilityIssues}
                onFaceActivate={view.catalogJointId ? undefined : onFaceActivate}
                onFaceNudge={view.catalogJointId ? undefined : (delta) => stepPull(delta)}
                onFaceHover={view.catalogJointId ? undefined : onFaceHover}
                onTimberAction={view.catalogJointId ? undefined : onTimberAction}
              />
              <OverlayLegend
                overlays={view.catalogJointId ? null : overlays}
                showFeedback={view.showFeedback && !view.catalogJointId}
                showContact={view.showContactTextures && !view.catalogJointId}
                showFriction={view.showFrictionTextures && !view.catalogJointId}
              />
              <footer className={`viewport-footer ${pullSession ? "viewport-footer-pull" : ""}`}>
                <p className="hint">
                  {pullSession
                    ? t("Pull edit active — drag up/down, ←/→, or Lower / Raise · Esc or Exit to finish")
                    : t("Hover face to mark · click-drag to pull · ←/→ step · Esc done · slider opens the joint · Space snaps · F feedback · G gallery")}
                </p>
              </footer>
            </>
          )}
        </main>
      </StudioErrorBoundary>

      {appData.needsFolder && (
        <DataDirectoryModal
          onCancel={() => appData.setNeedsFolder(false)}
          onReady={async (store, recognized, backend) => {
            await appData.chooseStore(store, backend);
            setMessage(
              recognized
                ? `Using existing Joint Studio data in ${store.displayPath}`
                : `App data will be stored in ${store.displayPath}`,
            );
            refresh();
          }}
        />
      )}
    </div>
  );
}

function downloadText(filename: string, content: string, type: string) {
  downloadBytes(new TextEncoder().encode(content), filename, type);
}
