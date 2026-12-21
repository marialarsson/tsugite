import type { JointType, JointTypeMeta } from "./types.js";

const registry = new Map<string, JointType>();

export function registerJointType(type: JointType): void {
  if (registry.has(type.meta.id)) {
    throw new Error(`Joinery type already registered: ${type.meta.id}`);
  }
  registry.set(type.meta.id, type);
}

/** Replace or insert — used when ingest promotes a planned stub from a source note. */
export function upsertJointType(type: JointType): void {
  registry.set(type.meta.id, type);
}

export function getJointType(id: string): JointType | undefined {
  return registry.get(id);
}

export function requireJointType(id: string): JointType {
  const t = registry.get(id);
  if (!t) throw new Error(`Unknown joinery type: ${id}`);
  return t;
}

export type JoineryStyleFilter = "european" | "japanese" | "korean" | "voxel";

export function listJointTypes(filter?: {
  family?: JointTypeMeta["family"];
  status?: JointTypeMeta["status"];
  style?: JoineryStyleFilter;
}): JointTypeMeta[] {
  let types = [...registry.values()].map((t) => t.meta);
  if (filter?.style) types = types.filter((m) => m.style === filter.style);
  if (filter?.family) types = types.filter((m) => m.family === filter.family);
  if (filter?.status) types = types.filter((m) => m.status === filter.status);
  return types.sort((a, b) => a.id.localeCompare(b.id));
}

/** Test helper — clears registrations (does not re-seed catalog). */
export function clearJointTypeRegistry(): void {
  registry.clear();
}
