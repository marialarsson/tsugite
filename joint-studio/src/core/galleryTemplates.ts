import { galleryTopologyKey, type AppDataStore } from "./appData.js";
import { cloneHfs } from "./edit.js";
import type { GalleryEntry } from "./gallery.js";
import { isWellFormedHeightFields } from "./galleryAgent.js";
import { sidesKey, normalizeSidesToSax2 } from "./gallerySeeds.js";
import { areaScores } from "./suggestions.js";
import type { EvaluationResult, JointParams } from "./types.js";

export const GALLERY_TEMPLATES_PATH = "templates/gallery.json";
export const GALLERY_TEMPLATES_SCHEMA = 1 as const;

/** User-named starting joint stored in the local app-data folder. */
export interface UserGalleryTemplate {
  id: string;
  name: string;
  createdAt: string;
  updatedAt: string;
  timberCount: number;
  resolution: number;
  slidingAxis: JointParams["slidingAxis"];
  angleDeg: number;
  timberDimsMm: [number, number, number];
  fixedSides: JointParams["fixedSides"];
  heightFields: number[][][];
  topologyKey: string;
  sidesKey: string;
  valid: boolean;
  contactScore: number;
  frictionScore: number;
  strengthScore: number;
}

export interface PersistedGalleryTemplatesFile {
  schemaVersion: typeof GALLERY_TEMPLATES_SCHEMA;
  templates: UserGalleryTemplate[];
}

export function createGalleryTemplateId(): string {
  return `tmpl-${crypto.randomUUID()}`;
}

export function normalizeTemplateName(name: string): string {
  return name.trim().replace(/\s+/g, " ").slice(0, 80);
}

export function templateFromJoint(
  params: JointParams,
  name: string,
  evaluation: EvaluationResult,
  options: { id?: string; createdAt?: string; now?: string } = {},
): UserGalleryTemplate {
  const trimmed = normalizeTemplateName(name);
  if (!trimmed) throw new Error("Template name is required");
  if (!isWellFormedHeightFields(params.heightFields, params)) {
    throw new Error("Height fields do not match this joint");
  }
  const scores = areaScores(evaluation);
  const now = options.now ?? new Date().toISOString();
  return {
    id: options.id ?? createGalleryTemplateId(),
    name: trimmed,
    createdAt: options.createdAt ?? now,
    updatedAt: now,
    timberCount: params.timberCount,
    resolution: params.resolution,
    slidingAxis: params.slidingAxis,
    angleDeg: params.angleDeg,
    timberDimsMm: [...params.timberDimsMm] as [number, number, number],
    fixedSides: params.fixedSides.map((group) => group.map((s) => ({ ...s }))),
    heightFields: cloneHfs(params.heightFields),
    topologyKey: galleryTopologyKey(params),
    sidesKey: sidesKey(normalizeSidesToSax2(params.fixedSides, params.slidingAxis)),
    valid: evaluation.valid,
    contactScore: scores.contactScore,
    frictionScore: scores.frictionScore,
    strengthScore: scores.strengthScore,
  };
}

export function applyTemplateToParams(params: JointParams, template: UserGalleryTemplate): JointParams {
  return {
    ...params,
    timberCount: template.timberCount,
    resolution: template.resolution,
    slidingAxis: template.slidingAxis,
    angleDeg: template.angleDeg,
    timberDimsMm: [...template.timberDimsMm] as [number, number, number],
    fixedSides: template.fixedSides.map((group) => group.map((s) => ({ ...s }))),
    heightFields: cloneHfs(template.heightFields),
  };
}

export function templateToGalleryEntry(template: UserGalleryTemplate): GalleryEntry {
  return {
    id: `tmpl-${template.id}`,
    heightFields: cloneHfs(template.heightFields),
    label: template.name,
    contactScore: template.contactScore,
    frictionScore: template.frictionScore,
    strengthScore: template.strengthScore,
  };
}

export function templateMatchesTopology(
  template: UserGalleryTemplate,
  params: Pick<JointParams, "timberCount" | "resolution" | "slidingAxis" | "fixedSides">,
): boolean {
  return template.topologyKey === galleryTopologyKey(params);
}

export function isTemplateDirty(template: UserGalleryTemplate, params: JointParams): boolean {
  return (
    template.timberCount !== params.timberCount ||
    template.resolution !== params.resolution ||
    template.slidingAxis !== params.slidingAxis ||
    template.angleDeg !== params.angleDeg ||
    template.timberDimsMm.some((d, i) => d !== params.timberDimsMm[i]) ||
    JSON.stringify(template.fixedSides) !== JSON.stringify(params.fixedSides) ||
    JSON.stringify(template.heightFields) !== JSON.stringify(params.heightFields)
  );
}

export function parseGalleryTemplatesFile(text: string | null): UserGalleryTemplate[] {
  if (!text) return [];
  try {
    const parsed = JSON.parse(text) as PersistedGalleryTemplatesFile;
    if (parsed.schemaVersion !== GALLERY_TEMPLATES_SCHEMA || !Array.isArray(parsed.templates)) {
      return [];
    }
    return parsed.templates.filter(isUserGalleryTemplate);
  } catch {
    return [];
  }
}

export function serializeGalleryTemplates(templates: UserGalleryTemplate[]): string {
  const file: PersistedGalleryTemplatesFile = {
    schemaVersion: GALLERY_TEMPLATES_SCHEMA,
    templates,
  };
  return JSON.stringify(file, null, 2);
}

export async function readGalleryTemplates(store: AppDataStore): Promise<UserGalleryTemplate[]> {
  return parseGalleryTemplatesFile(await store.readText(GALLERY_TEMPLATES_PATH));
}

export async function writeGalleryTemplates(
  store: AppDataStore,
  templates: UserGalleryTemplate[],
): Promise<void> {
  await store.writeText(GALLERY_TEMPLATES_PATH, serializeGalleryTemplates(templates));
}

function isUserGalleryTemplate(value: unknown): value is UserGalleryTemplate {
  if (!value || typeof value !== "object") return false;
  const rec = value as Record<string, unknown>;
  return (
    typeof rec.id === "string" &&
    typeof rec.name === "string" &&
    typeof rec.topologyKey === "string" &&
    Array.isArray(rec.heightFields) &&
    typeof rec.timberCount === "number" &&
    typeof rec.resolution === "number"
  );
}
