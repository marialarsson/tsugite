/**
 * Low-level mesh helpers for catalog joint previews (boxes + angled polyhedra).
 */

import {
  NEUTRAL_WOOD,
  NEUTRAL_WOOD_END,
  timberBodyColor,
  timberEndColor,
  type MeshData,
} from "../types.js";

export const MM_TO_SCENE = 3 / 60;

export function mm(v: number): number {
  return v * MM_TO_SCENE;
}

export type Vec3 = [number, number, number];

export interface MeshBuffers {
  positions: number[];
  normals: number[];
  colors: number[];
  indices: number[];
  /** Active timber body / end-grain while a solid is drawn. */
  bodyColor: [number, number, number];
  endColor: [number, number, number];
}

export function emptyBuffers(): MeshBuffers {
  return {
    positions: [],
    normals: [],
    colors: [],
    indices: [],
    bodyColor: [...NEUTRAL_WOOD],
    endColor: [...NEUTRAL_WOOD_END],
  };
}

/** Set body/end colors for the timber about to be drawn into the buffers. */
export function setBufferTimberColors(b: MeshBuffers, timber: number): void {
  b.bodyColor = timberBodyColor(timber);
  b.endColor = timberEndColor(timber);
}

export function toMeshData(b: MeshBuffers): MeshData {
  return {
    positions: new Float32Array(b.positions),
    normals: new Float32Array(b.normals),
    colors: new Float32Array(b.colors),
    indices: new Uint32Array(b.indices),
  };
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function norm(v: Vec3): Vec3 {
  const L = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / L, v[1] / L, v[2] / L];
}

export function pushTriangle(
  b: MeshBuffers,
  a: Vec3,
  c: Vec3,
  d: Vec3,
  color?: [number, number, number],
): void {
  const rgb = color ?? b.bodyColor;
  const n = norm(cross(sub(c, a), sub(d, a)));
  const base = b.positions.length / 3;
  for (const p of [a, c, d]) {
    b.positions.push(p[0], p[1], p[2]);
    b.normals.push(...n);
    b.colors.push(...rgb);
  }
  b.indices.push(base, base + 1, base + 2);
}

export function pushQuad(
  b: MeshBuffers,
  corners: [Vec3, Vec3, Vec3, Vec3],
  color?: [number, number, number],
): void {
  const rgb = color ?? b.bodyColor;
  pushTriangle(b, corners[0], corners[1], corners[2], rgb);
  pushTriangle(b, corners[0], corners[2], corners[3], rgb);
}

/** Axis-aligned box. */
export function addBox(
  b: MeshBuffers,
  min: Vec3,
  max: Vec3,
  open: Vec3 = [0, 0, 0],
): void {
  const x0 = min[0] + open[0];
  const y0 = min[1] + open[1];
  const z0 = min[2] + open[2];
  const x1 = max[0] + open[0];
  const y1 = max[1] + open[1];
  const z1 = max[2] + open[2];
  const end = b.endColor;
  const body = b.bodyColor;
  pushQuad(b, [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], end);
  pushQuad(b, [[x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [x0, y0, z0]], end);
  pushQuad(b, [[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]], body);
  pushQuad(b, [[x0, y0, z1], [x0, y0, z0], [x1, y0, z0], [x1, y0, z1]], body);
  pushQuad(b, [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], body);
  pushQuad(b, [[x0, y1, z0], [x1, y1, z0], [x1, y0, z0], [x0, y0, z0]], body);
}

/**
 * Convex prism along +X from x0→x1. Cross-section is a polygon in YZ at each end
 * (same vertex count). Used for dovetail / scarf / gooseneck slopes.
 */
export function addPrism(
  b: MeshBuffers,
  x0: number,
  x1: number,
  section0: Vec3[],
  section1: Vec3[],
  open: Vec3 = [0, 0, 0],
): void {
  if (section0.length < 3 || section0.length !== section1.length) return;
  const n = section0.length;
  const s0 = section0.map((p): Vec3 => [p[0] + open[0], p[1] + open[1], p[2] + open[2]]);
  const s1 = section1.map((p): Vec3 => [p[0] + open[0], p[1] + open[1], p[2] + open[2]]);
  const end = b.endColor;
  const body = b.bodyColor;
  // Cap at x0 (reverse winding)
  for (let i = 1; i < n - 1; i++) {
    pushTriangle(b, s0[0]!, s0[i + 1]!, s0[i]!, end);
  }
  // Cap at x1
  for (let i = 1; i < n - 1; i++) {
    pushTriangle(b, s1[0]!, s1[i]!, s1[i + 1]!, end);
  }
  // Sides
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    pushQuad(b, [s0[i]!, s0[j]!, s1[j]!, s1[i]!], body);
  }
  void x0;
  void x1;
}

/** Move a YZ section to a given X (points are [x,y,z] already or we set x). */
export function sectionAtX(x: number, yz: Array<[number, number]>): Vec3[] {
  return yz.map(([y, z]) => [x, y, z] as Vec3);
}

/**
 * Y-up scarf band. Vertex order matches `addPrism` so the outer skin faces out.
 * A reversed ring hides the lap tops and the closed splice reads as a hollow beam.
 */
export function scarfBandSection(
  x: number,
  z0: number,
  z1: number,
  y0: number,
  y1: number,
): Vec3[] {
  return sectionAtX(x, [
    [y0, z0],
    [y1, z0],
    [y1, z1],
    [y0, z1],
  ]);
}

/**
 * How Open/close separates catalog pieces — matches assembly, not a one-size axial pull.
 * - x: pull along the splice / tenon (European mortise and tenon)
 * - y: pull along +Y (saoshachi tongue)
 * - drop: lift male on +Z (Sumiyoshi vertical drop-in splices)
 * - explode3: three-way bars move out on X / Y / Z
 */
export type CatalogOpenAxis = "x" | "y" | "drop" | "explode3";

export function timberOpenOffset(
  timber: number,
  openRatio: number,
  axis: CatalogOpenAxis = "x",
): Vec3 {
  if (openRatio <= 0) return [0, 0, 0];
  const mag = openRatio * 2.4;
  // Vertical drop-in: lift male and ease female down (must read on long Okkake/Kanawa).
  if (axis === "drop") {
    const lift = openRatio * 8;
    if (timber === 0) return [0, 0, lift];
    if (timber === 1) return [0, 0, -lift * 0.25];
    return [0, 0, 0];
  }
  if (axis === "explode3") {
    if (timber === 0) return [-mag, 0, 0];
    if (timber === 1) return [0, mag, 0];
    if (timber === 2) return [0, 0, mag];
    return [0, 0, 0];
  }
  if (axis === "y") {
    if (timber === 0) return [0, -mag, 0];
    if (timber === 1) return [0, mag, 0];
    return [0, 0, mag];
  }
  if (timber === 0) return [-mag, 0, 0];
  if (timber === 1) return [mag, 0, 0];
  return [0, mag, 0];
}

/**
 * True when any face normal is not axis-aligned (angled slope present).
 * Default eps 0.04 catches Sumiyoshi 1:20 scarfs (normal secondary ≈ 0.05).
 */
export function meshHasAngledFaces(mesh: MeshData, eps = 0.04): boolean {
  for (let i = 0; i + 2 < mesh.normals.length; i += 3) {
    const comps = [Math.abs(mesh.normals[i]!), Math.abs(mesh.normals[i + 1]!), Math.abs(mesh.normals[i + 2]!)];
    if (comps.filter((c) => c > eps).length >= 2) return true;
  }
  return false;
}

/** Centroid of all vertices belonging to triangles (whole mesh). */
export function meshCentroid(mesh: MeshData): Vec3 {
  let sx = 0;
  let sy = 0;
  let sz = 0;
  const n = mesh.positions.length / 3;
  if (n === 0) return [0, 0, 0];
  for (let i = 0; i < mesh.positions.length; i += 3) {
    sx += mesh.positions[i]!;
    sy += mesh.positions[i + 1]!;
    sz += mesh.positions[i + 2]!;
  }
  return [sx / n, sy / n, sz / n];
}

export function distance3(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}
