/**
 * Validity of a catalog preview. The voxel height field behind the studio
 * is a different joint; a seated catalog solid is judged on its own seating.
 */

import type { EvaluationResult } from "../types.js";
import { timberBodyColor } from "../types.js";
import { buildCatalogJointPreview } from "./catalogPreview.js";
import type { AdaptedJointLayout } from "./types.js";

function vertsForTimber(
  mesh: { positions: Float32Array; colors: Float32Array },
  timber: number,
): Array<[number, number, number]> {
  const tone = timberBodyColor(timber);
  const out: Array<[number, number, number]> = [];
  for (let i = 0; i < mesh.positions.length; i += 3) {
    const c = [mesh.colors[i]!, mesh.colors[i + 1]!, mesh.colors[i + 2]!];
    if (c.every((v, j) => Math.abs(v - tone[j]!) < 0.12)) {
      out.push([mesh.positions[i]!, mesh.positions[i + 1]!, mesh.positions[i + 2]!]);
    }
  }
  return out;
}

function bounds(verts: Array<[number, number, number]>) {
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (const v of verts) {
    for (let a = 0; a < 3; a++) {
      min[a] = Math.min(min[a]!, v[a]!);
      max[a] = Math.max(max[a]!, v[a]!);
    }
  }
  return { min, max };
}

function overlaps(
  a: ReturnType<typeof bounds>,
  b: ReturnType<typeof bounds>,
  eps = 0.08,
): boolean {
  for (let i = 0; i < 3; i++) {
    if (a.min[i]! > b.max[i]! + eps || b.min[i]! > a.max[i]! + eps) return false;
  }
  return true;
}

/** True when every catalog member is present and meets another member when closed. */
export function catalogPreviewSeats(layout: AdaptedJointLayout): boolean {
  if (layout.issues && layout.issues.length > 0) return false;
  const n = layout.pieces.length;
  if (n < 2) return false;
  const closed = buildCatalogJointPreview(layout, 0);
  const members = Array.from({ length: n }, (_, i) => vertsForTimber(closed.mesh, i));
  if (members.some((verts) => verts.length < 8)) return false;
  for (let i = 0; i < n; i++) {
    const mine = bounds(members[i]!);
    const meets = members.some((other, j) => j !== i && overlaps(mine, bounds(other)));
    if (!meets) return false;
  }
  return true;
}

function flags(n: number, value: boolean): boolean[] {
  return Array.from({ length: n }, () => value);
}

/** EvaluationResult for the catalog joint the studio is showing. */
export function evaluateCatalogJoint(layout: AdaptedJointLayout): EvaluationResult {
  const n = Math.max(1, layout.pieces.length);
  const seated = catalogPreviewSeats(layout);
  return {
    valid: seated,
    connected: flags(n, seated),
    bridged: flags(n, seated),
    interlock: seated,
    interlocks: flags(n, seated),
    fabDirectionOk: flags(n, true),
    fabDirections: Array.from({ length: n }, (_, i) => (i === 0 ? 0 : 1)),
    checker: flags(n, false),
    checkerVertices: Array.from({ length: n }, () => []),
    breakable: flags(n, false),
    breakableVoxels: Array.from({ length: n }, () => []),
    breakableOutlines: Array.from({ length: n }, () => []),
    slideCounts: Array.from({ length: n }, () => (seated ? 0 : 1)),
    slideDirections: Array.from({ length: n }, () => []),
    unconnectedVoxels: [],
    unbridgedParts: [],
    contactFaces: [],
    frictionFaces: [],
    contactCounts: Array.from({ length: n }, () => (seated ? 1 : -1)),
    frictionCounts: Array.from({ length: n }, () => (seated ? 1 : -1)),
  };
}
