import type { GalleryAgentProgress } from "./galleryAgentProgress.js";
import { agentVoxelResolution, resolutionForAgentGallery } from "./galleryRecommend.js";
import {
  assemblyFromJointParams,
  defaultAssembly,
  importTsuToAssembly,
  parseAssemblyJson,
  primaryJoint,
  serializeAssembly,
} from "./document.js";
import {
  clearHeightFields,
  editHeightFields,
  getSameHeightNeighbors,
  randomizeHeightFields,
  type Cell,
} from "./edit.js";
import { evaluateJoint } from "./evaluate.js";
import { exportCnc, type ExportResult, type ExporterId } from "./exporters.js";
import { buildGallery, type GalleryEntry } from "./gallery.js";
import {
  buildGalleryAgentRequest,
  ingestGalleryProposals,
  parseGalleryAgentResponse,
  rankGalleryEntries,
  inferHeightFieldResolution,
  summarizeIngestedGallery,
  type GalleryAgentRequest,
  type IngestedGallery,
} from "./galleryAgent.js";
import {
  createLocalGalleryAgent,
  isBuiltInGalleryAgentId,
  type GalleryAgent,
  type GalleryAgentFetch,
} from "./galleryAgents.js";
import { listGalleryAgentModels } from "./galleryAgentModels.js";
import { probeGalleryAgent, type GalleryAgentProbe } from "./galleryAgentProbe.js";
import {
  createGalleryAgentLogEntry,
  readPersistedAgentLog,
  writePersistedAgentLog,
  type GalleryAgentLogEntry,
} from "./galleryAgentLog.js";
import { generateToolpaths, toolpathPreviewPositions, type TimberToolpath } from "./milling.js";
import { buildJointMesh, timberLabelAnchor } from "./mesh.js";
import { buildLineGeometry, type LineGeometry } from "./outlineGeometry.js";
import {
  hoverHighlightQuads,
  type HfFace,
} from "./hoverHighlight.js";
import { buildFeedbackOverlays, type FeedbackOverlays } from "./overlays.js";
import {
  meetsSaveStrength,
  produceSuggestions,
  suggestionVoxelDiff,
  type JointSuggestion,
  type RankBy,
} from "./suggestions.js";
import { jointTimberIdentities, type TimberIdentity } from "./timberIds.js";
import { clampTimberDimMm } from "./galleryLimits.js";
import { pickCatalogSeed } from "./gallerySeeds.js";
import {
  defaultFixedSides,
  proposeTimberMove,
  proposeTimberRotate,
  resizeTimberCount,
  setResolution,
  setSlidingAxis,
  setTimberFixedSides,
} from "./topology.js";
import {
  adaptJointToStock,
  buildCatalogJointPreview,
  evaluateCatalogJoint,
  catalogAssemblyPathFor,
  catalogAssemblyStepAt,
  catalogPieceOffsetMm,
  emptyCatalogLineGeometry,
  ensureJoineryRegistry,
  getJointType,
  ingestJointSourceFromMarkdown,
  joineryStyleGallery as buildJoineryStyleGallery,
  jointVideosDocumentFromMap,
  jointVideosMapFromDocument,
  listJoineryCatalog,
  readJointVideos,
  validateJointVideoPath,
  writeJointVideos,
  type AdaptJointInput,
  type AdaptedJointLayout,
  type JoineryStyleGallerySection,
  type JointTypeMeta,
} from "./joinery/index.js";
import {
  checkSolidSection as resolveSolidSection,
  listShopLine as shopLineCatalog,
  SHOP_SOLID_SECTIONS,
  type ShopLine,
  type ShopSolidSection,
} from "./catalog/index.js";
import type { AppDataStore } from "./appData.js";
import {
  galleryTopologyKey,
  inspectAppData,
  initializeAppData,
  readPersistedGallery,
  writePersistedGallery,
} from "./appData.js";
import { getCloudFolder, setCloudFolder } from "./cloudFolder.js";
import {
  createGalleryAgentTask,
  isAbortError,
  pauseRunningTasks,
  patchGalleryAgentTask,
  readPersistedAgentTasks,
  writePersistedAgentTasks,
  type GalleryAgentTask,
} from "./galleryAgentTask.js";
import {
  applyTemplateToParams,
  isTemplateDirty,
  readGalleryTemplates,
  templateFromJoint,
  templateMatchesTopology,
  templateToGalleryEntry,
  writeGalleryTemplates,
  type UserGalleryTemplate,
} from "./galleryTemplates.js";
import type {
  Assembly,
  Axis,
  EvaluationResult,
  FabSettings,
  FixedSide,
  JointParams,
  MeshData,
} from "./types.js";
import {
  CONTINUUM_CPU_SOLVER_ID,
  CONTINUUM_GPU_SOLVER_ID,
  FRAME_BEAM_SOLVER_ID,
  ensureStructuralSolverRegistry,
  requireStructuralSolver,
  solveWithDefaultStructuralSolver,
  stabilityIssues as computeStabilityIssues,
  stabilityTintMemberIds as computeStabilityTintMemberIds,
  stabilityTintSeverity,
  type AnalysisModel,
  type AnalysisResult,
  type BeamFrameModel,
  type BeamFrameResult,
  type ContinuumMeshModel,
  type ContinuumResult,
  type StabilityIssue,
  type StabilityIssueSeverity,
  type StabilityWaiver,
} from "./analysis/index.js";
import { readAppDataSettings, writeAppDataSettings, type AppDataSettings } from "./appDataSettings.js";

export interface HostViewState {
  showFeedback: boolean;
  showSuggestions: boolean;
  showMillingPath: boolean;
  showContactTextures: boolean;
  showFrictionTextures: boolean;
  galleryMode: boolean;
  rankBy: RankBy;
  gallerySearch: "local" | "agent";
  galleryLibrary: "suggested" | "mine";
  activeTemplateId: string | null;
  catalogJointId: string | null;
  activeGalleryAgentId: string | null;
  openJoint: boolean;
  openRatio: number;
}

export interface GalleryAgentStatus {
  agentId: string;
  accepted: number;
  rejected: number;
  added?: number;
  duplicates?: number;
  tooWeak?: number;
  error?: string;
  phase?: GalleryAgentProgress["phase"];
  message?: string;
  slow?: boolean;
}

export class HostSession {
  private assembly: Assembly;
  private view: HostViewState = {
    showFeedback: true,
    showSuggestions: true,
    showMillingPath: false,
    showContactTextures: false,
    showFrictionTextures: false,
    galleryMode: false,
    rankBy: "strength",
    gallerySearch: "local",
    galleryLibrary: "suggested",
    activeTemplateId: null,
    catalogJointId: null,
    activeGalleryAgentId: "local-search",
    openJoint: false,
    openRatio: 0,
  };
  private galleryCache: GalleryEntry[] | null = null;
  private galleryRankBy: RankBy = "strength";
  private galleryCacheSource: "local" | "agent" = "local";
  private catalogLayout: AdaptedJointLayout | null = null;
  private suggestionCache: JointSuggestion[] | null = null;
  private suggestionCacheKey = "";
  private templates: UserGalleryTemplate[] = [];
  private galleryAgents = new Map<string, GalleryAgent>();
  private galleryAgentStatus: GalleryAgentStatus | null = null;
  private appData: AppDataStore | null = null;
  private jointVideos = new Map<string, string>();
  private progressListeners: Array<(status: GalleryAgentStatus) => void> = [];
  private agentLog: GalleryAgentLogEntry[] = [];
  private agentLogSeq = 0;
  private agentTasks: GalleryAgentTask[] = [];
  private agentTaskSeq = 0;
  private agentTaskControllers = new Map<string, AbortController>();
  private agentTaskWaiters = new Map<string, { resolve: (g: IngestedGallery) => void; reject: (err: Error) => void }>();
  private agentTaskResults = new Map<string, Promise<IngestedGallery>>();

  private markProjectMutated(): void {}

  constructor(initial?: Assembly) {
    this.assembly = initial ?? defaultAssembly();
    this.registerGalleryAgent(createLocalGalleryAgent());
  }

  getAssembly(): Assembly {
    return structuredClone(this.assembly);
  }

  /** Last continuum overlay (mesh + utilization). Cleared when a beam-only analysis runs. */
  private lastContinuumResult: ContinuumResult | null = null;
  private lastContinuumMesh: ContinuumMeshModel | null = null;

  /**
   * Geometric frame stability issues (epic 33) plus continuum over-utilization warnings.
   * Not FEA approval and not a building stamp.
   * Pass an assembly to check a fixture; omit to use the open session assembly.
   */
  stabilityIssues(assembly?: Assembly): StabilityIssue[] {
    const target = assembly ?? this.assembly;
    const waivers = (target.stabilityWaivers ?? []) as StabilityWaiver[];
    return computeStabilityIssues(target, waivers);
  }

  /**
   * Mesh and utilization from the last continuum `runAnalysis`, or null.
   * The colour plot is a warning overlay, not a building stamp.
   */
  continuumUtilizationOverlay(): {
    mesh: ContinuumMeshModel;
    result: ContinuumResult;
  } | null {
    if (!this.lastContinuumResult || !this.lastContinuumMesh) return null;
    return {
      mesh: structuredClone(this.lastContinuumMesh),
      result: structuredClone(this.lastContinuumResult),
    };
  }

  /** Member ids named by unwaived stability issues — for 3D tint. */
  stabilityTintMemberIds(assembly?: Assembly): string[] {
    return computeStabilityTintMemberIds(this.stabilityIssues(assembly));
  }

  /**
   * Waive a geometric stability warning with a written reason.
   * Errors cannot be waived. A waiver is not a building stamp and does not approve the frame.
   */
  waiveStabilityIssue(issueId: string, reason: string): StabilityIssue[] {
    const trimmed = reason.replace(/\s+/g, " ").trim();
    if (!trimmed) {
      throw new Error("A stability waiver needs a written reason. This is not a building stamp.");
    }
    const current = this.stabilityIssues();
    const issue = current.find((item) => item.id === issueId);
    if (!issue) throw new Error(`Unknown stability issue: ${issueId}`);
    if (issue.severity === "error") {
      throw new Error("Stability errors cannot be waived. This is not a building stamp.");
    }
    const existing = this.assembly.stabilityWaivers ?? [];
    this.assembly.stabilityWaivers = [
      ...existing.filter((w) => w.issueId !== issueId),
      { issueId, reason: trimmed },
    ];
    this.markProjectMutated();
    return this.stabilityIssues();
  }

  /**
   * Call the registered StructuralSolver stub. Always throws `not-implemented`.
   * Beam utilization goes through `runAnalysis`.
   */
  runStructuralSolver(model?: AnalysisModel): AnalysisResult {
    return solveWithDefaultStructuralSolver(model ?? { memberIds: this.assembly.members.map((m) => m.id) });
  }

  /**
   * Elastic utilization for a beam frame or a continuum mesh.
   * Lengths are millimetres and forces are newtons.
   * The ratio is not a design check and not a building stamp.
   * Mac and Chrome both call this same host command.
   */
  runAnalysis(
    model: BeamFrameModel | { continuum: ContinuumMeshModel; preferGpu?: boolean },
  ): BeamFrameResult | ContinuumResult {
    ensureStructuralSolverRegistry();
    if ("continuum" in model && model.continuum) {
      const solverId = model.preferGpu ? CONTINUUM_GPU_SOLVER_ID : CONTINUUM_CPU_SOLVER_ID;
      const summary = requireStructuralSolver(solverId).solve({
        memberIds: model.continuum.elements.map((element) => element.id),
        continuum: model.continuum,
        preferGpu: model.preferGpu,
      });
      if (!summary.continuumResult) throw new Error("continuum-model-required");
      this.lastContinuumResult = summary.continuumResult;
      this.lastContinuumMesh = structuredClone(model.continuum);
      this.assembly.continuumOverUtilization = summary.continuumResult.elements
        .filter((element) => element.utilization > 1)
        .map((element) => ({
          elementId: element.elementId,
          utilization: element.utilization,
        }));
      this.markProjectMutated();
      return summary.continuumResult;
    }
    this.clearContinuumOverlay();
    const beam = model as BeamFrameModel;
    const summary = requireStructuralSolver(FRAME_BEAM_SOLVER_ID).solve({
      memberIds: beam.members.map((member) => member.id),
      beam,
    });
    if (!summary.beamResult) throw new Error("beam-model-required");
    return summary.beamResult;
  }

  private clearContinuumOverlay(): void {
    this.lastContinuumResult = null;
    this.lastContinuumMesh = null;
    if (this.assembly.continuumOverUtilization?.length) {
      this.assembly.continuumOverUtilization = [];
      this.markProjectMutated();
    }
  }

  /** Every layer material with the characteristic numbers it publishes. */

  listJoineryTypes(filter?: {
    family?: JointTypeMeta["family"];
    status?: JointTypeMeta["status"];
    style?: "european" | "japanese" | "korean" | "voxel";
  }): JointTypeMeta[] {
    return this.withJointVideoPaths(listJoineryCatalog(filter));
  }

  /** Known joints grouped by style for the catalog gallery. */
  joineryStyleGallery(): JoineryStyleGallerySection[] {
    return buildJoineryStyleGallery().map((section) => ({
      ...section,
      types: this.withJointVideoPaths(section.types),
    }));
  }

  /** Absolute local hand-cut video path for a catalog joint, or null when unset. */
  getJointVideo(jointTypeId: string): string | null {
    const id = jointTypeId.trim();
    if (!id) return null;
    return this.jointVideos.get(id) ?? null;
  }

  /**
   * Attach a local .mp4 / .mov that exists on this machine to a joint type.
   * Rejects other extensions and missing files; leaves the previous path unchanged.
   * Persists the path string in app data (`joinery/videos.json`), not the video bytes.
   */
  async setJointVideo(
    jointTypeId: string,
    path: string,
  ): Promise<{ ok: boolean; reason?: string; videoPath?: string | null }> {
    ensureJoineryRegistry();
    const id = jointTypeId.trim();
    if (!id) return { ok: false, reason: "missing-id" };
    if (!getJointType(id)) return { ok: false, reason: "unknown" };
    const checked = validateJointVideoPath(path);
    if (!checked.ok) {
      return { ok: false, reason: checked.reason, videoPath: this.getJointVideo(id) };
    }
    this.jointVideos.set(id, checked.path);
    await this.persistJointVideos();
    return { ok: true, videoPath: checked.path };
  }

  /** Remove the local video path for a joint type (file on disk is not deleted). */
  async clearJointVideo(
    jointTypeId: string,
  ): Promise<{ ok: boolean; reason?: string; videoPath?: string | null }> {
    ensureJoineryRegistry();
    const id = jointTypeId.trim();
    if (!id) return { ok: false, reason: "missing-id" };
    if (!getJointType(id)) return { ok: false, reason: "unknown" };
    this.jointVideos.delete(id);
    await this.persistJointVideos();
    return { ok: true, videoPath: null };
  }

  private withJointVideoPaths(types: JointTypeMeta[]): JointTypeMeta[] {
    return types.map((meta) => {
      const path = this.jointVideos.get(meta.id);
      return { ...meta, videoPath: path ?? null };
    });
  }

  private async persistJointVideos(): Promise<void> {
    if (!this.appData) return;
    await writeJointVideos(this.appData, jointVideosDocumentFromMap(this.jointVideos));
  }

  /**
   * Adapt a parametric (Japanese) joint to workpiece stock dimensions and
   * return face marking layouts — cut dimensions drawn onto each piece.
   */
  adaptJoineryToStock(jointTypeId: string, input: AdaptJointInput): AdaptedJointLayout {
    return adaptJointToStock(jointTypeId, input);
  }

  /**
   * Read `woodstruct/references/joints/<id>.md` and register the joint when
   * the citation is complete and adapt passes two legal sections.
   */
  ingestJointSource(id: string): { ok: boolean; reason?: string; metaId?: string } {
    ensureJoineryRegistry();
    const markdown = readJointSourceFile(id);
    if (markdown == null) return { ok: false, reason: "missing-file" };
    return ingestJointSourceFromMarkdown(id, markdown);
  }

  /** Register from markdown already loaded (browser / tests). Same checks as ingestJointSource. */
  ingestJointSourceMarkdown(id: string, markdown: string): { ok: boolean; reason?: string; metaId?: string } {
    ensureJoineryRegistry();
    return ingestJointSourceFromMarkdown(id, markdown);
  }

  getJointParams(): JointParams {
    return structuredClone(primaryJoint(this.assembly));
  }

  getViewState(): HostViewState {
    return { ...this.view };
  }

  /** PNG of the open house. Lined and shaded share the same framing. Throws when no storey has a room. */

  evaluate(): EvaluationResult {
    if (this.view.catalogJointId && this.catalogLayout) {
      return evaluateCatalogJoint(this.catalogLayout);
    }
    return evaluateJoint(primaryJoint(this.assembly));
  }

  getMesh(): MeshData {
    if (this.view.catalogJointId && this.catalogLayout) {
      return buildCatalogJointPreview(this.catalogLayout, this.view.openRatio).mesh;
    }
    return buildJointMesh(primaryJoint(this.assembly), {
      openRatio: this.view.openRatio,
      evaluation: this.evaluate(),
      showFeedback: this.view.showFeedback,
      showContactTextures: this.view.showContactTextures,
      showFrictionTextures: this.view.showFrictionTextures,
      stabilityTintByTimber: this.stabilityTintByTimberIndex(),
    });
  }

  /** Map timber index → severity for members named by unwaived stability issues. */
  private stabilityTintByTimberIndex(): Map<number, StabilityIssueSeverity> {
    const issues = this.stabilityIssues();
    const map = new Map<number, StabilityIssueSeverity>();
    for (let i = 0; i < this.assembly.members.length; i++) {
      const member = this.assembly.members[i]!;
      const severity = stabilityTintSeverity(issues, member.id);
      if (severity) map.set(i, severity);
    }
    return map;
  }

  /** Tsugite-style outlines, open dashed links, and tip arrows. */
  getLineGeometry(): LineGeometry {
    if (this.view.catalogJointId && this.catalogLayout) {
      return emptyCatalogLineGeometry();
    }
    return buildLineGeometry(
      primaryJoint(this.assembly),
      this.view.openRatio,
      this.evaluate(),
    );
  }

  /** Dark hover quads for push/pull target faces (Show.selected). */
  getHoverHighlight(
    faces: HfFace[],
    fieldIndex: number,
    faceDir: 0 | 1 = 1,
  ): Array<Array<[number, number, number]>> {
    return hoverHighlightQuads(
      primaryJoint(this.assembly),
      faces,
      fieldIndex,
      faceDir,
      this.view.openRatio,
    );
  }

  getSuggestions(): JointSuggestion[] {
    if (!this.view.showSuggestions) return [];
    const evaluation = this.evaluate();
    if (evaluation.valid) return [];
    const params = primaryJoint(this.assembly);
    const key = suggestionCacheKey(params, this.view.rankBy);
    if (this.suggestionCache && this.suggestionCacheKey === key) {
      return this.suggestionCache;
    }
    const items = produceSuggestions(params, 4, 2, this.view.rankBy);
    this.suggestionCache = items;
    this.suggestionCacheKey = key;
    return items;
  }

  getToolpaths(): TimberToolpath[] {
    if (this.catalogJointActive()) return [];
    return generateToolpaths(primaryJoint(this.assembly));
  }

  getToolpathPreview(): Float32Array[] {
    if (this.catalogJointActive()) return [];
    return toolpathPreviewPositions(this.getToolpaths(), primaryJoint(this.assembly));
  }

  getOverlays(): FeedbackOverlays {
    const params = primaryJoint(this.assembly);
    return buildFeedbackOverlays(params, this.evaluate(), this.view.openRatio);
  }

  /** House-scale human timber codes for the primary joint (T-01…). */
  getTimberIdentities(): TimberIdentity[] {
    if (this.view.catalogJointId && this.catalogLayout) {
      return buildCatalogJointPreview(this.catalogLayout, this.view.openRatio).labels.map(
        (label, timberIndex) => ({
          timberIndex,
          memberId: `catalog-${timberIndex}`,
          code: label.code,
          label: label.code,
        }),
      );
    }
    return jointTimberIdentities(this.assembly);
  }

  /** Name on the joint-studio validity banner: catalog joint, else the assembly. */
  getStudioJointTitle(): string {
    if (this.view.catalogJointId) {
      ensureJoineryRegistry();
      const type = getJointType(this.view.catalogJointId);
      if (type) return type.meta.nameEn;
    }
    return this.assembly.name;
  }

  /** World positions for ID billboards at stub tips. */
  getTimberLabelAnchors(): Array<{ code: string; position: [number, number, number] }> {
    if (this.view.catalogJointId && this.catalogLayout) {
      return buildCatalogJointPreview(this.catalogLayout, this.view.openRatio).labels;
    }
    const params = primaryJoint(this.assembly);
    const ids = this.getTimberIdentities();
    return ids.map((id) => ({
      code: id.code,
      position: timberLabelAnchor(params, id.timberIndex, this.view.openRatio),
    }));
  }

  /** True when the viewport shows a catalog (parametric) joint instead of voxels. */
  catalogJointActive(): boolean {
    return this.view.catalogJointId != null && this.catalogLayout != null;
  }

  clearCatalogJoint(): void {
    this.view.catalogJointId = null;
    this.catalogLayout = null;
  }

  /**
   * Show a named catalog joint in the studio viewport (millimetre stock preview).
   * Voxel type clears catalog mode. Planned types refuse without changing the mesh.
   */
  applyCatalogJoint(jointTypeId: string): {
    ok: boolean;
    reason?: string;
    jointTypeId?: string;
    layout?: AdaptedJointLayout;
  } {
    ensureJoineryRegistry();
    const id = jointTypeId.trim();
    if (!id) return { ok: false, reason: "missing-id" };
    if (id === "tsugite-voxel") {
      this.clearCatalogJoint();
      this.view.galleryMode = false;
      return { ok: true, jointTypeId: id };
    }
    const type = getJointType(id);
    if (!type) return { ok: false, reason: "unknown" };
    if (type.meta.status === "planned") {
      return { ok: false, reason: "planned", jointTypeId: id };
    }
    const current = primaryJoint(this.assembly).timberDimsMm[0] ?? 60;
    const minStock = type.meta.minStockMm ?? 60;
    const maxStock = type.meta.maxStockMm ?? 300;
    const size = clampTimberDimMm(Math.min(maxStock, Math.max(minStock, Math.max(60, current))));
    const length = Math.max(400, Math.round(size * 4));
    const stock = type.meta.stockRoles.map((role, i) => ({
      id: `catalog-${i}`,
      widthMm: size,
      thicknessMm: size,
      lengthMm: length,
      role,
    }));
    try {
      const layout = adaptJointToStock(id, { stock });
      if (layout.issues && layout.issues.length > 0) {
        return { ok: false, reason: layout.issues[0]!.id, jointTypeId: id };
      }
      this.catalogLayout = layout;
      this.view.catalogJointId = id;
      this.view.galleryMode = false;
      this.view.activeTemplateId = null;
      // Open by default so the mating cuts (tenon / pocket) are readable.
      this.view.openJoint = true;
      this.view.openRatio = 0.85;
      return { ok: true, jointTypeId: id, layout };
    } catch {
      return { ok: false, reason: "adapt-failed", jointTypeId: id };
    }
  }

  /**
   * All unique valid joints found by the gallery search for this topology.
   * Optional `limit` only slices for callers that want a preview; cache always
   * stores the full calculated set so gallery mode can show everything.
   */
  getGallery(limit?: number): GalleryEntry[] {
    if (this.galleryCache && this.galleryRankBy !== this.view.rankBy) {
      this.galleryCache = rankGalleryEntries(this.galleryCache, this.view.rankBy);
      this.galleryRankBy = this.view.rankBy;
    }
    if (this.view.galleryLibrary === "mine") {
      const mine = this.listGalleryTemplatesForCurrent().map(templateToGalleryEntry);
      return limit === undefined ? mine : mine.slice(0, limit);
    }
    if (!this.galleryCache) {
      this.galleryRankBy = this.view.rankBy;
      if (this.view.gallerySearch === "agent") {
        this.galleryCache = [];
        this.galleryCacheSource = "agent";
      } else {
        this.galleryCache = buildGallery(primaryJoint(this.assembly), {
          attempts: 800,
          rankBy: this.view.rankBy,
        });
        this.galleryCacheSource = "local";
      }
    }
    const all = this.galleryCache.map((e) => structuredClone(e));
    return limit === undefined ? all : all.slice(0, limit);
  }

  private galleryAgentFetchImpl?: GalleryAgentFetch;

  /** Browser proxy fetch for provider calls. Node MCP uses global fetch when this is unset. */
  setGalleryAgentFetch(fetchImpl: GalleryAgentFetch): void {
    this.galleryAgentFetchImpl = fetchImpl;
  }

  /**
   * Live model ids for Cursor, Claude, DeepSeek, or Grok.
   * `url` is the chat or agents endpoint; the list URL is derived from it.
   */
  listAgentModels(input: { kind: string; url: string; apiKey: string }): Promise<string[]> {
    return listGalleryAgentModels({
      kind: input.kind,
      url: input.url,
      apiKey: input.apiKey,
      fetchImpl: this.galleryAgentFetchImpl,
    });
  }

  /**
   * Whether a saved agent provider answers.
   * Presets use the model list. A custom HTTP or prompt agent is asked with GET.
   * The key is sent and is not returned. This does not start a chat.
   */
  checkAgentProvider(input: {
    kind: string;
    url?: string;
    apiKey?: string;
    authorization?: string;
  }): Promise<GalleryAgentProbe> {
    return probeGalleryAgent({
      kind: input.kind,
      url: input.url,
      apiKey: input.apiKey,
      authorization: input.authorization,
      fetchImpl: this.galleryAgentFetchImpl,
    });
  }

  listGalleryAgents(): Array<{ id: string; label: string; kind: GalleryAgent["kind"] }> {
    return [...this.galleryAgents.values()].map((a) => ({
      id: a.id,
      label: a.label,
      kind: a.kind,
    }));
  }

  registerGalleryAgent(agent: GalleryAgent): void {
    this.galleryAgents.set(agent.id, agent);
    if (!this.view.activeGalleryAgentId) {
      this.view.activeGalleryAgentId = agent.id;
    }
  }

  /**
   * Rebuild the agent map in one step. Keeps the active selection when that id
   * is still present — unregister+register would fall back to local-search and
   * make Ask run the built-in proposer (up to 12 joints) instead of Claude/HTTP.
   */
  replaceGalleryAgents(agents: GalleryAgent[]): void {
    const keepId = this.view.activeGalleryAgentId;
    this.galleryAgents = new Map(agents.map((agent) => [agent.id, agent]));
    if (keepId && this.galleryAgents.has(keepId)) {
      this.view.activeGalleryAgentId = keepId;
      return;
    }
    this.view.activeGalleryAgentId = this.galleryAgents.keys().next().value ?? null;
  }

  unregisterGalleryAgent(id: string): void {
    if (isBuiltInGalleryAgentId(id)) return;
    this.galleryAgents.delete(id);
    if (this.view.activeGalleryAgentId === id) {
      this.view.activeGalleryAgentId = this.galleryAgents.keys().next().value ?? null;
    }
  }

  getGalleryAgentRequest(limit = 12): GalleryAgentRequest {
    const known =
      this.galleryCacheSource === "agent" && this.galleryCache
        ? rankGalleryEntries(this.galleryCache, this.view.rankBy)
        : [];
    const params = primaryJoint(this.assembly);
    const active = this.getActiveTemplate();
    const seedEntry = active
      ? templateToGalleryEntry(active)
      : undefined;
    const knownWithSeed =
      seedEntry && seedEntry.strengthScore > 0 && !known.some((e) => e.id === seedEntry.id)
        ? [seedEntry, ...known]
        : known;
    return buildGalleryAgentRequest(params, {
      rankBy: this.view.rankBy,
      limit,
      knownEntries: knownWithSeed,
      acceptAnyValid: params.timberCount >= 5 && knownWithSeed.length === 0,
      seedName: active?.name,
      seedEvaluation: this.evaluate(),
    });
  }

  /** Raise the voxel grid to a realistic size before asking an agent. */
  ensureAgentVoxelResolution(): { resolution: number; changed: boolean } {
    const params = primaryJoint(this.assembly);
    const resolution = resolutionForAgentGallery(params);
    if (resolution === params.resolution) return { resolution, changed: false };
    this.setResolution(resolution);
    return { resolution, changed: true };
  }

  getGalleryAgentStatus(): GalleryAgentStatus | null {
    return this.galleryAgentStatus ? { ...this.galleryAgentStatus } : null;
  }

  getGalleryAgentLog(): GalleryAgentLogEntry[] {
    return this.agentLog.map((e) => ({ ...e }));
  }

  appendGalleryAgentLog(
    partial: Omit<GalleryAgentLogEntry, "id" | "at"> & { at?: string },
  ): GalleryAgentLogEntry {
    this.agentLogSeq += 1;
    const entry = createGalleryAgentLogEntry(partial, `log-${this.agentLogSeq}`);
    this.agentLog.push(entry);
    return entry;
  }

  getAppDataPath(): string | null {
    return this.appData?.displayPath ?? null;
  }

  /**
   * The whole data folder as one ZIP, after writing the open project.
   * Unzip it into any folder, such as one OneDrive or iCloud Drive copies.
   */

  onGalleryAgentProgress(listener: (status: GalleryAgentStatus) => void): () => void {
    this.progressListeners.push(listener);
    return () => {
      this.progressListeners = this.progressListeners.filter((l) => l !== listener);
    };
  }


  async attachAppData(store: AppDataStore): Promise<void> {
    this.appData = store;
    try {
      const settings = await readAppDataSettings(store);
      if (settings.cloudFolder) setCloudFolder(settings.cloudFolder);
    } catch {}
    try {
      const doc = await readJointVideos(store);
      this.jointVideos = jointVideosMapFromDocument(doc);
    } catch {}
    try {
      const templates = await readGalleryTemplates(store);
      if (templates.length > 0) this.templates = templates;
    } catch {}
    try {
      const log = await readPersistedAgentLog(store);
      if (log.length > 0) this.agentLog = log;
    } catch {}
  }

  cloudFolderPath(): string | null {
    return getCloudFolder();
  }

  async setCloudFolderPath(path: string | null): Promise<void> {
    const next = path?.trim() ? path.trim() : null;
    setCloudFolder(next);
    if (this.appData) {
      const prev = await readAppDataSettings(this.appData).catch(() => ({} as AppDataSettings));
      await writeAppDataSettings(this.appData, { ...prev, cloudFolder: next });
    }
  }

  async adoptCloudFolder(
    store: AppDataStore,
    cloudPath?: string | null,
  ): Promise<{ copied: string[]; recognized: boolean; merged: boolean }> {
    await this.attachAppData(store);
    if (cloudPath !== undefined) await this.setCloudFolderPath(cloudPath);
    return { copied: [], recognized: true, merged: false };
  }

  listGalleryTemplates(): UserGalleryTemplate[] {
    return this.templates.map((t) => structuredClone(t));
  }

  listGalleryTemplatesForCurrent(): UserGalleryTemplate[] {
    const params = primaryJoint(this.assembly);
    return this.templates
      .filter((t) => templateMatchesTopology(t, params))
      .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
  }

  getActiveTemplate(): UserGalleryTemplate | null {
    const id = this.view.activeTemplateId;
    if (!id) return null;
    return this.templates.find((t) => t.id === id) ?? null;
  }

  isActiveTemplateDirty(): boolean {
    const active = this.getActiveTemplate();
    if (!active) return false;
    return isTemplateDirty(active, primaryJoint(this.assembly));
  }

  saveGalleryTemplate(name: string): UserGalleryTemplate {
    const template = templateFromJoint(primaryJoint(this.assembly), name, this.evaluate());
    this.templates = [template, ...this.templates];
    this.view.activeTemplateId = template.id;
    this.view.galleryLibrary = "mine";
    this.persistTemplates();
    return structuredClone(template);
  }

  updateGalleryTemplate(id: string, name?: string): UserGalleryTemplate {
    const index = this.templates.findIndex((t) => t.id === id);
    if (index < 0) throw new Error("Template not found");
    const previous = this.templates[index];
    const next = templateFromJoint(primaryJoint(this.assembly), name ?? previous.name, this.evaluate(), {
      id: previous.id,
      createdAt: previous.createdAt,
    });
    this.templates = this.templates.map((t, i) => (i === index ? next : t));
    this.view.activeTemplateId = next.id;
    this.view.galleryLibrary = "mine";
    this.persistTemplates();
    return structuredClone(next);
  }

  deleteGalleryTemplate(id: string): boolean {
    const before = this.templates.length;
    this.templates = this.templates.filter((t) => t.id !== id);
    if (this.templates.length === before) return false;
    if (this.view.activeTemplateId === id) this.view.activeTemplateId = null;
    this.persistTemplates();
    return true;
  }

  applyGalleryTemplate(id: string): boolean {
    const template = this.templates.find((t) => t.id === id);
    if (!template) return false;
    this.clearCatalogJoint();
    this.setJointParams(applyTemplateToParams(primaryJoint(this.assembly), template));
    this.view.activeTemplateId = template.id;
    this.view.galleryLibrary = "mine";
    return true;
  }

  private persistTemplates(): void {
    if (!this.appData) return;
    void writeGalleryTemplates(this.appData, this.templates);
  }

  listAgentGalleryTasks(): GalleryAgentTask[] {
    return this.agentTasks.map((task) => ({ ...task }));
  }

  async tryHydrateGalleryFromAppData(): Promise<boolean> {
    if (!this.appData) return false;
    const saved = await readPersistedGallery(this.appData, primaryJoint(this.assembly));
    if (!saved || saved.entries.length === 0) return false;
    const worthy = saved.entries.filter((entry) =>
      meetsSaveStrength(entry, primaryJoint(this.assembly).resolution),
    );
    if (worthy.length === 0) return false;
    this.galleryCache = worthy;
    this.galleryRankBy = this.view.rankBy;
    this.galleryCacheSource = "agent";
    this.view.gallerySearch = "agent";
    this.galleryAgentStatus = {
      agentId: saved.agentId ?? "saved",
      accepted: worthy.length,
      rejected: 0,
      added: 0,
      duplicates: worthy.length,
      tooWeak: saved.entries.length - worthy.length,
      phase: "done",
      message: `Loaded ${worthy.length} saved gallery joints from app data.`,
    };
    return true;
  }

  private emitAgentProgress(partial: Partial<GalleryAgentStatus> & Pick<GalleryAgentStatus, "agentId">): void {
    this.galleryAgentStatus = {
      accepted: this.galleryAgentStatus?.accepted ?? 0,
      rejected: this.galleryAgentStatus?.rejected ?? 0,
      ...this.galleryAgentStatus,
      ...partial,
    };
    const snapshot = { ...this.galleryAgentStatus };
    for (const listener of this.progressListeners) listener(snapshot);
    if (partial.message || partial.error) {
      this.appendGalleryAgentLog({
        level: partial.phase === "error" || partial.error ? "error" : "info",
        source: partial.phase === "error" ? "error" : "progress",
        message: partial.error ?? partial.message ?? "",
      });
    }
  }

  getGallerySource(): "local" | "agent" {
    return this.galleryCacheSource;
  }

  /** Apply agent proposals: evaluate, merge with saved joints, rank by strength. */
  ingestAgentGallery(raw: unknown, agentId = "manual"): IngestedGallery {
    const parsed = parseGalleryAgentResponse(raw);
    const previous =
      this.galleryCacheSource === "agent" && this.galleryCache ? this.galleryCache : [];
    this.adoptAgentProposalResolution(parsed.proposals);
    const dim = primaryJoint(this.assembly).resolution;
    const existing = previous.filter(
      (entry) => inferHeightFieldResolution(entry.heightFields) === dim,
    );
    const ingested = ingestGalleryProposals(
      primaryJoint(this.assembly),
      parsed.proposals,
      this.view.rankBy,
      existing,
      {
        // 5–6 timber cells are often empty; keep any geometrically valid hit.
        acceptAnyValid: primaryJoint(this.assembly).timberCount >= 5 && existing.length === 0,
      },
    );
    this.galleryCache = ingested.entries;
    this.galleryRankBy = this.view.rankBy;
    this.galleryCacheSource = "agent";
    this.view.gallerySearch = "agent";
    this.view.galleryLibrary = "suggested";
    this.galleryAgentStatus = {
      agentId,
      accepted: ingested.accepted,
      rejected: ingested.rejected,
      added: ingested.added,
      duplicates: ingested.duplicates,
      tooWeak: ingested.tooWeak,
      phase: "done",
      message: summarizeIngestedGallery(ingested, this.appData?.displayPath),
    };
    if (this.appData && ingested.entries.length > 0) {
      void writePersistedGallery(
        this.appData,
        primaryJoint(this.assembly),
        ingested.entries,
        agentId,
      );
    }
    return ingested;
  }

  private adoptAgentProposalResolution(
    proposals: Array<{ heightFields: unknown }>,
  ): void {
    const params = primaryJoint(this.assembly);
    const floor = agentVoxelResolution(params.timberCount);
    for (const proposal of proposals) {
      const inferred = inferHeightFieldResolution(proposal.heightFields);
      if (inferred == null || inferred === params.resolution) continue;
      if (inferred < floor) continue;
      this.setResolution(inferred);
      return;
    }
  }

  /** Fire-and-forget: start an agent ask that does not block the UI. */
  startAgentGalleryTask(agentId?: string): GalleryAgentTask {
    const id = agentId ?? this.view.activeGalleryAgentId;
    const agent = id ? this.galleryAgents.get(id) : undefined;
    if (!agent) {
      this.galleryAgentStatus = {
        agentId: id ?? "",
        accepted: 0,
        rejected: 0,
        error: "No gallery agent configured",
        phase: "error",
      };
      throw new Error("No gallery agent configured");
    }
    this.view.activeGalleryAgentId = agent.id;
    this.agentLog = [];
    this.agentLogSeq = 0;
    const grid = this.ensureAgentVoxelResolution();
    const noc = primaryJoint(this.assembly).timberCount;
    const slow = agent.kind === "cursor";
    const message = grid.changed
      ? `Using a ${grid.resolution}×${grid.resolution} voxel grid for ${noc} timbers. ${
          slow ? "This can take a few minutes." : `Sending joint request to ${agent.label}…`
        }`
      : slow
        ? "Sending request to Cursor. This can take a few minutes."
        : `Sending joint request to ${agent.label}…`;
    this.agentTaskSeq += 1;
    const task = createGalleryAgentTask({
      id: `task-${this.agentTaskSeq}`,
      agentId: agent.id,
      agentLabel: agent.label,
      topologyKey: galleryTopologyKey(primaryJoint(this.assembly)),
      message,
      slow,
    });
    this.agentTasks = [task, ...this.agentTasks].slice(0, 12);
    this.emitAgentProgress({
      agentId: agent.id,
      accepted: 0,
      rejected: 0,
      error: undefined,
      phase: "sending",
      slow,
      message,
    });
    const result = new Promise<IngestedGallery>((resolve, reject) => {
      this.agentTaskWaiters.set(task.id, { resolve, reject });
    });
    void result.catch(() => undefined);
    this.agentTaskResults.set(task.id, result);
    this.agentTaskControllers.set(task.id, new AbortController());
    void this.executeAgentTask(task.id);
    return this.requireAgentTask(task.id);
  }

  pauseAgentGalleryTask(taskId: string): GalleryAgentTask {
    const task = this.requireAgentTask(taskId);
    if (task.state !== "running") return { ...task };
    this.agentTaskControllers.get(taskId)?.abort();
    const next = this.patchAgentTask(taskId, {
      state: "paused",
      phase: "paused",
      message: "Paused. Resume to continue looking for joints.",
      slow: false,
    });
    this.emitAgentProgress({
      agentId: next.agentId,
      phase: "waiting",
      message: next.message,
      slow: false,
    });
    return { ...next };
  }

  resumeAgentGalleryTask(taskId: string): GalleryAgentTask {
    const task = this.requireAgentTask(taskId);
    if (task.state !== "paused" && task.state !== "error") return { ...task };
    const next = this.patchAgentTask(taskId, {
      state: "running",
      phase: "sending",
      message: `Resuming ${task.agentLabel}…`,
      error: undefined,
      slow: this.galleryAgents.get(task.agentId)?.kind === "cursor",
    });
    this.emitAgentProgress({
      agentId: next.agentId,
      phase: "sending",
      message: next.message,
      error: undefined,
      slow: next.slow,
    });
    this.agentTaskControllers.set(next.id, new AbortController());
    void this.executeAgentTask(next.id);
    return { ...next };
  }

  deleteAgentGalleryTask(taskId: string): boolean {
    const task = this.agentTasks.find((t) => t.id === taskId);
    if (!task) return false;
    this.agentTaskControllers.get(taskId)?.abort();
    this.agentTaskControllers.delete(taskId);
    this.agentTasks = this.agentTasks.filter((t) => t.id !== taskId);
    const waiter = this.agentTaskWaiters.get(taskId);
    this.agentTaskWaiters.delete(taskId);
    this.agentTaskResults.delete(taskId);
    waiter?.reject(new Error("Agent task deleted"));
    this.persistAgentTasks();
    return true;
  }

  async requestAgentGallery(agentId?: string): Promise<IngestedGallery> {
    const task = this.startAgentGalleryTask(agentId);
    return this.awaitAgentGalleryTask(task.id);
  }

  async awaitAgentGalleryTask(taskId: string): Promise<IngestedGallery> {
    const pending = this.agentTaskResults.get(taskId);
    if (pending) return pending;
    const existing = this.requireAgentTask(taskId);
    if (existing.state === "done") {
      return {
        entries: this.getGallery(),
        accepted: existing.accepted,
        rejected: existing.rejected,
        added: existing.added,
        duplicates: 0,
        tooWeak: existing.tooWeak,
      };
    }
    throw new Error("No gallery agent task");
  }

  private requireAgentTask(taskId: string): GalleryAgentTask {
    const task = this.agentTasks.find((t) => t.id === taskId);
    if (!task) throw new Error("No gallery agent task");
    return task;
  }

  private patchAgentTask(
    taskId: string,
    patch: Partial<Omit<GalleryAgentTask, "id" | "createdAt">>,
  ): GalleryAgentTask {
    this.agentTasks = this.agentTasks.map((task) =>
      task.id === taskId ? patchGalleryAgentTask(task, patch) : task,
    );
    this.persistAgentTasks();
    return this.requireAgentTask(taskId);
  }

  private persistAgentTasks(): void {
    if (this.appData) void writePersistedAgentTasks(this.appData, this.agentTasks);
  }

  private async executeAgentTask(taskId: string): Promise<void> {
    const started = this.agentTasks.find((t) => t.id === taskId);
    const agent = started ? this.galleryAgents.get(started.agentId) : undefined;
    if (!started || !agent || started.state !== "running") return;
    const controller = this.agentTaskControllers.get(taskId) ?? new AbortController();
    this.agentTaskControllers.set(taskId, controller);
    try {
      if (!this.galleryCache && this.appData) {
        await this.tryHydrateGalleryFromAppData();
      }
      if (this.getAgentTaskState(taskId) !== "running") return;
      const response = await agent.propose(
        this.getGalleryAgentRequest(),
        (progress) => {
          if (this.getAgentTaskState(taskId) !== "running") return;
          this.patchAgentTask(taskId, {
            phase: progress.phase,
            message: progress.message,
            slow: progress.slow,
          });
          this.emitAgentProgress({
            agentId: agent.id,
            phase: progress.phase,
            message: progress.message,
            slow: progress.slow,
            error: undefined,
          });
        },
        controller.signal,
      );
      if (this.getAgentTaskState(taskId) !== "running") return;
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
      if (this.getAgentTaskState(taskId) !== "running") return;
      this.patchAgentTask(taskId, {
        phase: "evaluating",
        message: "Checking validity and ranking by strength…",
        slow: false,
      });
      this.emitAgentProgress({
        agentId: agent.id,
        phase: "evaluating",
        message: "Checking validity and ranking by strength…",
        slow: false,
      });
      const ingested = this.ingestAgentGallery(response, agent.id);
      if (this.appData && ingested.entries.length > 0) {
        this.patchAgentTask(taskId, {
          phase: "saving",
          message: `Saving ${ingested.entries.length} joints to ${this.appData.displayPath}…`,
        });
        await writePersistedGallery(
          this.appData,
          primaryJoint(this.assembly),
          ingested.entries,
          agent.id,
        );
      }
      const summary = summarizeIngestedGallery(ingested, this.appData?.displayPath);
      this.patchAgentTask(taskId, {
        state: "done",
        phase: "done",
        message: summary,
        accepted: ingested.accepted,
        rejected: ingested.rejected,
        added: ingested.added,
        tooWeak: ingested.tooWeak,
        slow: false,
      });
      this.emitAgentProgress({
        agentId: agent.id,
        accepted: ingested.accepted,
        rejected: ingested.rejected,
        added: ingested.added,
        duplicates: ingested.duplicates,
        tooWeak: ingested.tooWeak,
        phase: "done",
        slow: false,
        message: summary,
      });
      this.appendGalleryAgentLog({
        level: "info",
        source: "result",
        message: summary,
      });
      this.agentTaskWaiters.get(taskId)?.resolve(ingested);
      this.agentTaskWaiters.delete(taskId);
    } catch (err) {
      if (isAbortError(err) || this.getAgentTaskState(taskId) !== "running") return;
      const message = err instanceof Error ? err.message : String(err);
      this.patchAgentTask(taskId, {
        state: "error",
        phase: "error",
        error: message,
        message,
        slow: false,
      });
      this.emitAgentProgress({
        agentId: agent.id,
        accepted: 0,
        rejected: 0,
        phase: "error",
        error: message,
        message,
      });
      this.agentTaskWaiters.get(taskId)?.reject(err instanceof Error ? err : new Error(message));
      this.agentTaskWaiters.delete(taskId);
    } finally {
      this.agentTaskControllers.delete(taskId);
      if (this.appData) void writePersistedAgentLog(this.appData, this.agentLog);
    }
  }

  private getAgentTaskState(taskId: string): GalleryAgentTask["state"] | null {
    return this.agentTasks.find((t) => t.id === taskId)?.state ?? null;
  }

  setHeightFields(heightFields: number[][][]): void {
    this.clearCatalogJoint();
    this.setJointParams({ ...primaryJoint(this.assembly), heightFields });
  }

  getSuggestionDiff(index: number): {
    added: Array<{ timber: number; cell: [number, number, number] }>;
    removed: Array<{ timber: number; cell: [number, number, number] }>;
  } | null {
    const params = primaryJoint(this.assembly);
    const sugs = this.getSuggestions();
    const after = sugs[index]?.heightFields;
    if (!after) return null;
    return suggestionVoxelDiff(params, params.heightFields, after);
  }

  // --- commands ---

  importTsu(text: string, name?: string): Assembly {
    this.assembly = importTsuToAssembly(text, name);
    this.galleryCache = null;
    this.suggestionCache = null;
    this.view.activeTemplateId = null;
    this.clearCatalogJoint();
    this.markProjectMutated();
    return this.getAssembly();
  }

  loadAssemblyJson(text: string): Assembly {
    this.assembly = parseAssemblyJson(text);
    this.galleryCache = null;
    this.suggestionCache = null;
    this.view.activeTemplateId = null;
    this.clearCatalogJoint();
    this.markProjectMutated();
    return this.getAssembly();
  }

  saveAssemblyJson(): string {
    return serializeAssembly(this.assembly);
  }

  setJointParams(params: JointParams): void {
    const prev = primaryJoint(this.assembly);
    this.assembly = assemblyFromJointParams(params, this.assembly.name);
    if (
      prev.timberCount !== params.timberCount ||
      prev.resolution !== params.resolution ||
      prev.slidingAxis !== params.slidingAxis ||
      JSON.stringify(prev.fixedSides) !== JSON.stringify(params.fixedSides)
    ) {
      this.galleryCache = null;
    }
    this.suggestionCache = null;
    this.markProjectMutated();
  }

  applyGalleryEntry(index: number): boolean {
    if (this.view.galleryLibrary === "mine") {
      const template = this.listGalleryTemplatesForCurrent()[index];
      return template ? this.applyGalleryTemplate(template.id) : false;
    }
    const gal = this.getGallery();
    const e = gal[index];
    if (!e) return false;
    this.view.activeTemplateId = null;
    this.clearCatalogJoint();
    this.setJointParams({ ...primaryJoint(this.assembly), heightFields: e.heightFields });
    return true;
  }

  refreshGallery(): GalleryEntry[] {
    this.galleryCache = null;
    this.galleryAgentStatus = null;
    if (this.view.gallerySearch === "agent") {
      return this.getGallery();
    }
    let gal = this.getGallery();
    // Stuck on an unseeded topology that *has* catalog seeds (e.g. 3_2→4):
    // snap sides to canonical for the *same* timber count — never change noc.
    if (gal.length === 0) {
      const params = primaryJoint(this.assembly);
      if (params.timberCount >= 3 && params.timberCount <= 4) {
        const canonical = defaultFixedSides(params.timberCount, params.slidingAxis);
        const candidate = {
          ...params,
          timberCount: params.timberCount,
          fixedSides: canonical,
        };
        const seed = pickCatalogSeed(candidate);
        if (seed) {
          this.setJointParams({ ...candidate, heightFields: seed });
          this.galleryCache = null;
          gal = this.getGallery();
        }
      }
    }
    return gal;
  }

  editFaces(input: {
    faces: Cell[];
    height: number;
    timberIndex: number;
    faceDir: 0 | 1;
    expandSameHeight?: boolean;
  }): void {
    let faces = input.faces;
    // Empty drag / no faces: leave the assembly unchanged.
    if (!faces.length) return;
    const params = primaryJoint(this.assembly);
    if (input.expandSameHeight && faces[0]) {
      const fieldIndex = input.timberIndex - input.faceDir;
      faces = getSameHeightNeighbors(params.heightFields[fieldIndex], faces[0]);
    }
    if (!faces.length) return;
    const fieldIndex = input.timberIndex - input.faceDir;
    const hf = params.heightFields[fieldIndex];
    const target = Math.max(0, Math.min(params.resolution, Math.round(input.height)));
    const unchanged =
      !!hf &&
      faces.every(([i, j]) => hf[i]?.[j] === target);
    if (unchanged) return;
    this.setJointParams(
      editHeightFields(params, faces, input.height, input.timberIndex, input.faceDir),
    );
  }

  randomize(): void {
    this.clearCatalogJoint();
    this.setJointParams(randomizeHeightFields(primaryJoint(this.assembly)));
  }

  clearGeometry(): void {
    this.clearCatalogJoint();
    this.setJointParams(clearHeightFields(primaryJoint(this.assembly)));
  }

  applySuggestion(index: number): boolean {
    const sugs = this.getSuggestions();
    const sug = sugs[index];
    if (!sug) return false;
    this.clearCatalogJoint();
    this.setJointParams({ ...primaryJoint(this.assembly), heightFields: sug.heightFields });
    return true;
  }

  setTimberCount(count: number): void {
    this.setJointParams(resizeTimberCount(primaryJoint(this.assembly), count));
  }

  setResolution(resolution: number): void {
    this.setJointParams(setResolution(primaryJoint(this.assembly), resolution));
  }

  setSlidingAxis(sax: Axis): void {
    const next = setSlidingAxis(primaryJoint(this.assembly), sax);
    if (next) this.setJointParams(next);
  }

  setAngle(angleDeg: number): void {
    const params = primaryJoint(this.assembly);
    this.setJointParams({ ...params, angleDeg: Math.max(-80, Math.min(80, angleDeg)) });
  }

  setTimberDims(dims: [number, number, number], cubic?: boolean): void {
    const params = primaryJoint(this.assembly);
    const clamped = dims.map((d) => clampTimberDimMm(d)) as [number, number, number];
    if (cubic) {
      const v = clamped[0];
      this.setJointParams({ ...params, timberDimsMm: [v, v, v] });
    } else {
      this.setJointParams({ ...params, timberDimsMm: clamped });
    }
  }

  /**
   * Open a valid interlocking joint on a shop-line solid section (default 60×60 mm).
   * Uses the strongest catalog entry for the current topology so the studio shows
   * a real beam size, not the 15 mm default.
   */
  loadShopBeamJoint(sectionId: ShopSolidSection["id"] = "sec-60x60"): {
    sectionId: ShopSolidSection["id"];
    widthMm: number;
    thicknessMm: number;
    applied: boolean;
  } {
    const section = SHOP_SOLID_SECTIONS.find((s) => s.id === sectionId) ?? SHOP_SOLID_SECTIONS.find((s) => s.id === "sec-60x60")!;
    const square = section.widthMm === section.thicknessMm;
    const dim = Math.max(section.widthMm, section.thicknessMm);
    const timberDimsMm: [number, number, number] = square
      ? [dim, dim, dim]
      : [section.widthMm, section.thicknessMm, section.widthMm];
    const params = primaryJoint(this.assembly);
    this.setJointParams({
      ...params,
      timberCount: Math.max(2, params.timberCount),
      resolution: Math.max(3, params.resolution),
      timberDimsMm: timberDimsMm.map((d) => clampTimberDimMm(d)) as [number, number, number],
    });
    this.assembly = { ...this.assembly, name: `Shop ${section.widthMm}×${section.thicknessMm}` };
    this.clearCatalogJoint();
    this.refreshGallery();
    const applied = this.applyGalleryEntry(0);
    return {
      sectionId: section.id,
      widthMm: section.widthMm,
      thicknessMm: section.thicknessMm,
      applied,
    };
  }

  setFab(partial: Partial<FabSettings>): void {
    const params = primaryJoint(this.assembly);
    this.setJointParams({ ...params, fab: { ...params.fab, ...partial } });
  }

  moveTimber(timberIndex: number, mode: "to-t" | "flip-l" | "to-l0" | "to-l1"): boolean {
    const params = primaryJoint(this.assembly);
    const proposed = proposeTimberMove(params.fixedSides[timberIndex] ?? [], mode);
    const next = setTimberFixedSides(params, timberIndex, proposed);
    if (!next) return false;
    this.setJointParams(next);
    return true;
  }

  rotateTimber(
    timberIndex: number,
    targetAx: Axis,
    clockwise: boolean,
    screenFlip = false,
  ): boolean {
    const params = primaryJoint(this.assembly);
    const proposed = proposeTimberRotate(
      params.fixedSides[timberIndex] ?? [],
      targetAx,
      clockwise,
      screenFlip,
    );
    const next = setTimberFixedSides(params, timberIndex, proposed);
    if (!next) return false;
    this.setJointParams(next);
    return true;
  }

  setFixedSides(timberIndex: number, sides: FixedSide[]): boolean {
    const next = setTimberFixedSides(primaryJoint(this.assembly), timberIndex, sides);
    if (!next) return false;
    this.setJointParams(next);
    return true;
  }

  exportCnc(id?: ExporterId): ExportResult {
    if (this.catalogJointActive()) return { files: {}, extension: "" };
    return exportCnc(primaryJoint(this.assembly), id);
  }

  /** @deprecated use exportCnc */
  exportGcode(): { files: Record<string, string> } {
    return this.exportCnc("grbl-gcode");
  }

  setView(partial: Partial<HostViewState>): void {
    const searchChanged =
      partial.gallerySearch !== undefined && partial.gallerySearch !== this.view.gallerySearch;
    this.view = { ...this.view, ...partial };
    if (partial.openJoint !== undefined) {
      this.view.openRatio = partial.openJoint ? 1 : 0;
    }
    if (searchChanged) {
      this.galleryCache = null;
      this.galleryAgentStatus = null;
    }
    if (partial.rankBy !== undefined) {
      this.suggestionCache = null;
    }
  }

  toggleOpenJoint(): void {
    this.setView({ openJoint: !this.view.openJoint });
  }

  /**
   * Seat the joint (0) or pull the pieces apart (1) along the assembly axis.
   * A fraction in between moves the pieces that far. The wood itself is unchanged.
   * A value outside 0…1 is refused and the view stays put.
   */
  setJointOpen(ratio: number): { openJoint: boolean; openRatio: number } {
    if (typeof ratio !== "number" || !Number.isFinite(ratio) || ratio < 0 || ratio > 1) {
      throw new Error("Joint opening must be a number from 0 to 1.");
    }
    this.view.openRatio = ratio;
    this.view.openJoint = ratio > 0;
    return { openJoint: this.view.openJoint, openRatio: this.view.openRatio };
  }

  /**
   * Assembly path the open slider plays for the studio joint.
   * Catalog sequences list each seating step. Voxel joints stay on the sliding axis.
   * Offsets are millimetres. An unknown joint id is refused.
   */
  getJointAssemblyPath(jointTypeId?: string): {
    jointTypeId: string | null;
    kind: "straight" | "sequence" | "voxel";
    openRatio: number;
    steps: Array<{ from: number; to: number; note: string; movers: number[] }>;
    step: { from: number; to: number; note: string; movers: number[] } | null;
    poses: Array<{ timber: number; offsetMm: [number, number, number] }>;
  } {
    const requested = jointTypeId?.trim();
    if (requested) {
      ensureJoineryRegistry();
      if (requested === "tsugite-voxel") {
        return this.voxelAssemblyPath();
      }
      const type = getJointType(requested);
      if (!type) throw new Error(`Unknown catalog joint: ${requested}`);
      const layout =
        this.view.catalogJointId === requested && this.catalogLayout
          ? this.catalogLayout
          : adaptJointToStock(requested, {
              stock: type.meta.stockRoles.map((role, i) => ({
                id: `path-${i}`,
                widthMm: type.meta.minStockMm ?? 60,
                thicknessMm: type.meta.minStockMm ?? 60,
                lengthMm: 420,
                role,
              })),
            });
      return this.catalogAssemblyPathState(requested, layout);
    }
    if (this.view.catalogJointId && this.catalogLayout) {
      return this.catalogAssemblyPathState(this.view.catalogJointId, this.catalogLayout);
    }
    return this.voxelAssemblyPath();
  }

  private catalogAssemblyPathState(
    jointTypeId: string,
    layout: AdaptedJointLayout,
  ): {
    jointTypeId: string | null;
    kind: "straight" | "sequence" | "voxel";
    openRatio: number;
    steps: Array<{ from: number; to: number; note: string; movers: number[] }>;
    step: { from: number; to: number; note: string; movers: number[] } | null;
    poses: Array<{ timber: number; offsetMm: [number, number, number] }>;
  } {
    const path = catalogAssemblyPathFor(jointTypeId, layout);
    const timbers = [...new Set(path.motions.map((m) => m.timber))].sort((a, b) => a - b);
    return {
      jointTypeId,
      kind: path.kind,
      openRatio: this.view.openRatio,
      steps: path.steps,
      step: catalogAssemblyStepAt(path, this.view.openRatio),
      poses: timbers.map((timber) => ({
        timber,
        offsetMm: catalogPieceOffsetMm(path, timber, this.view.openRatio),
      })),
    };
  }

  private voxelAssemblyPath(): {
    jointTypeId: string | null;
    kind: "straight" | "sequence" | "voxel";
    openRatio: number;
    steps: Array<{ from: number; to: number; note: string; movers: number[] }>;
    step: { from: number; to: number; note: string; movers: number[] } | null;
    poses: Array<{ timber: number; offsetMm: [number, number, number] }>;
  } {
    const step = {
      from: 0,
      to: 1,
      note: "Slide the pieces apart on the sliding axis.",
      movers: [] as number[],
    };
    return {
      jointTypeId: null,
      kind: "voxel",
      openRatio: this.view.openRatio,
      steps: [step],
      step: this.view.openRatio > 0 ? step : null,
      poses: [],
    };
  }


}

function suggestionCacheKey(params: JointParams, rankBy: RankBy): string {
  return `${rankBy}|${params.resolution}|${params.timberCount}|${params.slidingAxis}|${JSON.stringify(params.fixedSides)}|${JSON.stringify(params.heightFields)}`;
}


function readJointSourceFile(id: string): string | null {
  if (!/^[a-z0-9-]+$/i.test(id)) return null;
  const proc = globalThis.process as
    | {
        cwd?: () => string;
        getBuiltinModule?: (name: string) => unknown;
      }
    | undefined;
  const fs = proc?.getBuiltinModule?.("fs") as
    | { readFileSync?: (path: string, enc: string) => string; existsSync?: (path: string) => boolean }
    | undefined;
  const pathMod = proc?.getBuiltinModule?.("path") as
    | { join?: (...parts: string[]) => string; resolve?: (...parts: string[]) => string }
    | undefined;
  if (!fs?.readFileSync || !fs.existsSync || !pathMod?.join || !proc?.cwd) return null;
  const cwd = proc.cwd();
  const candidates = [
    pathMod.join(cwd, "references", "joints", `${id}.md`),
    pathMod.join(cwd, "woodstruct", "references", "joints", `${id}.md`),
    pathMod.join(cwd, "..", "references", "joints", `${id}.md`),
    pathMod.join(cwd, "..", "..", "references", "joints", `${id}.md`),
    pathMod.join(cwd, "..", "..", "..", "references", "joints", `${id}.md`),
  ];
  for (const file of candidates) {
    if (fs.existsSync(file)) return fs.readFileSync(file, "utf8");
  }
  return null;
}

/** Read a local image path for front intake (offline). */
