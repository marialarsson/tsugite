/**
 * Kanawa Tsugi catalog preview: end-to-end splice, mating laps, drop on viewer Y.
 */
import { beforeEach, describe, expect, it } from "vitest";
import {
  adaptJointToStock,
  buildCatalogJointPreview,
  catalogOpenAxisFor,
  meshHasAngledFaces,
  resetJoineryRegistryForTests,
  timberBodyColor,
} from "../src/core/index.js";

beforeEach(() => {
  resetJoineryRegistryForTests();
});

function stock105() {
  return (["male", "female"] as const).map((role, i) => ({
    id: `s${i}`,
    widthMm: 105,
    thicknessMm: 105,
    lengthMm: 420,
    role,
  }));
}

function vertsForTimber(mesh: { positions: Float32Array; colors: Float32Array }, timber: number) {
  const tone = timberBodyColor(timber);
  const out: Array<[number, number, number]> = [];
  for (let i = 0; i < mesh.positions.length; i += 3) {
    const c = [mesh.colors[i]!, mesh.colors[i + 1]!, mesh.colors[i + 2]!];
    if (c.every((v, j) => Math.abs(v - tone[j]!) < 0.05)) {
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

describe("Kanawa Tsugi catalog preview", () => {
  it("draws an end-to-end scarf whose closed pieces overlap on the splice", () => {
    const layout = adaptJointToStock("jp-kanawa-tsugi", { stock: stock105() });
    expect(layout.issues ?? []).toEqual([]);
    expect(catalogOpenAxisFor("jp-kanawa-tsugi")).toBe("drop");
    const splice = (layout.resolvedParamsMm.spliceLengthMm ?? 356) * (3 / 60);
    const full = 105 * (3 / 60);
    const closed = buildCatalogJointPreview(layout, 0);
    const upper = vertsForTimber(closed.mesh, 0);
    const lower = vertsForTimber(closed.mesh, 1);
    // Inner splice only: the preview centres the splice on the origin.
    const halfSplice = splice / 2;
    const inSplice = (v: [number, number, number]) =>
      v[0] > -halfSplice + 0.2 && v[0] < halfSplice - 0.2;
    const upperSplice = upper.filter(inSplice);
    const lowerSplice = lower.filter(inSplice);
    expect(upperSplice.length).toBeGreaterThan(8);
    expect(lowerSplice.length).toBeGreaterThan(8);
    expect(overlaps(bounds(upperSplice), bounds(lowerSplice))).toBe(true);

    const uy = bounds(upperSplice);
    const ly = bounds(lowerSplice);
    // Each half is a lap, not a full-thickness plain stick.
    expect(uy.max[1]! - uy.min[1]!).toBeLessThan(full - 0.2);
    expect(ly.max[1]! - ly.min[1]!).toBeLessThan(full - 0.2);
    expect(uy.max[1]!).toBeGreaterThan(full / 2 - 0.15);
    expect(ly.min[1]!).toBeLessThan(-full / 2 + 0.15);
    expect(meshHasAngledFaces(closed.mesh)).toBe(true);
    const pin = vertsForTimber(closed.mesh, 2);
    expect(pin.length).toBeGreaterThan(8);
    for (const v of pin) {
      expect(Math.abs(v[1]!)).toBeLessThanOrEqual(full / 2 + 0.002);
    }

    const open = buildCatalogJointPreview(layout, 0.85);
    expect(open.labels[0]!.position[1]).toBeGreaterThan(closed.labels[0]!.position[1] + 2);
    // Shop path: after the pin is out the upper timber shifts along the scarf, then lifts.
    expect(open.labels[0]!.position[0]).toBeLessThan(closed.labels[0]!.position[0] - 0.05);
    expect(Math.abs(open.labels[1]!.position[0] - closed.labels[1]!.position[0])).toBeLessThan(0.05);
    const openUpper = vertsForTimber(open.mesh, 0).filter(inSplice);
    const openLower = vertsForTimber(open.mesh, 1).filter(inSplice);
    const ux = bounds(openUpper);
    const lx = bounds(openLower);
    expect(ux.min[0]!).toBeLessThan(lx.max[0]!);
    expect(lx.min[0]!).toBeLessThan(ux.max[0]!);
    expect(bounds(vertsForTimber(open.mesh, 0)).min[1]!).toBeGreaterThan(
      bounds(vertsForTimber(closed.mesh, 0)).min[1]! + 1,
    );
  });
});
