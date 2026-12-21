/**
 * Catalog assembly paths: sequences move pieces on different steps.
 * Closed poses overlap. Open poses separate. Straight slides stay for one-slide joints.
 */
import { beforeEach, describe, expect, it } from "vitest";
import {
  HostSession,
  adaptJointToStock,
  buildCatalogJointPreview,
  catalogAssemblyPathFor,
  catalogJointHasSequence,
  catalogPieceOffsetMm,
  resetJoineryRegistryForTests,
  timberBodyColor,
} from "../src/core/index.js";

beforeEach(() => {
  resetJoineryRegistryForTests();
});

function stockFor(count: number, size = 60, length = 400) {
  const roles =
    count >= 3 ? (["x-bar", "y-bar", "z-bar"] as const) : (["male", "female"] as const);
  return roles.slice(0, count).map((role, i) => ({
    id: `s${i}`,
    widthMm: size,
    thicknessMm: size,
    lengthMm: length,
    role,
  }));
}

function vertsForTimber(mesh: { positions: Float32Array; colors: Float32Array }, timber: number) {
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

function labelOf(
  preview: { labels: Array<{ code: string; position: [number, number, number] }> },
  code: string,
) {
  return preview.labels.find((l) => l.code === code)!;
}

type BoxMm = { min: [number, number, number]; max: [number, number, number] };

/** Viewer-space Sanpou boxes, matching the catalog solid after the Y/Z swap. */
function sanpouBoxesMm(side: number, wing: number): BoxMm[][] {
  const h = side / 2;
  return [
    [
      { min: [-wing - h, -h, -h], max: [-h, h, h] },
      { min: [h, -h, 0], max: [wing + h, h, h] },
      { min: [-h, -h, -h], max: [0, 0, h] },
      { min: [0, -h, 0], max: [h, 0, h] },
      { min: [0, 0, 0], max: [h, h, h] },
    ],
    [
      { min: [-h, -wing - h, -h], max: [h, -h, h] },
      { min: [-h, h, -h], max: [h, wing + h, h] },
      { min: [0, -h, -h], max: [h, h, 0] },
    ],
    [
      { min: [-h, -h, -wing - h], max: [h, h, -h] },
      { min: [-h, -h, h], max: [h, h, wing + h] },
      { min: [-h, 0, -h], max: [0, h, h] },
    ],
  ];
}

function shiftBox(box: BoxMm, offset: readonly number[]): BoxMm {
  return {
    min: [box.min[0] + offset[0]!, box.min[1] + offset[1]!, box.min[2] + offset[2]!],
    max: [box.max[0] + offset[0]!, box.max[1] + offset[1]!, box.max[2] + offset[2]!],
  };
}

function aabbOverlap(a: BoxMm, b: BoxMm, eps = 0.2): boolean {
  for (let i = 0; i < 3; i++) {
    if (a.min[i]! >= b.max[i]! - eps || b.min[i]! >= a.max[i]! - eps) return false;
  }
  return true;
}

function boundsOf(boxes: BoxMm[]): BoxMm {
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (const box of boxes) {
    for (let a = 0; a < 3; a++) {
      min[a] = Math.min(min[a]!, box.min[a]!);
      max[a] = Math.max(max[a]!, box.max[a]!);
    }
  }
  return { min, max };
}

function sanpouOverlapPairs(boxes: BoxMm[][], offsets: number[][]): string[] {
  const hits: string[] = [];
  for (const [ta, tb] of [
    [0, 1],
    [0, 2],
    [1, 2],
  ] as const) {
    for (const a of boxes[ta]!) {
      for (const b of boxes[tb]!) {
        if (aabbOverlap(shiftBox(a, offsets[ta]!), shiftBox(b, offsets[tb]!))) {
          hits.push(`T0${ta + 1}-T0${tb + 1}`);
        }
      }
    }
  }
  return hits;
}

describe("catalog assembly paths", () => {
  it("keeps a mortise on one straight slide", () => {
    expect(catalogJointHasSequence("european-mortise-tenon")).toBe(false);
    const path = catalogAssemblyPathFor("european-mortise-tenon");
    expect(path.kind).toBe("straight");
    expect(path.steps).toHaveLength(1);
    const a = catalogPieceOffsetMm(path, 0, 0.5);
    const b = catalogPieceOffsetMm(path, 1, 0.5);
    expect(a[0]).toBeLessThan(0);
    expect(b[0]).toBeGreaterThan(0);
    expect(a[1]).toBe(0);
  });

  it("opens Sanpou Shikuchi as a sequence: post first, then the crossing beam, then the first beam", () => {
    const layout = adaptJointToStock("jp-sanpou-shikuchi", { stock: stockFor(3, 60) });
    const path = catalogAssemblyPathFor("jp-sanpou-shikuchi", layout);
    expect(path.kind).toBe("sequence");
    expect(path.steps.length).toBeGreaterThan(1);

    const closed = buildCatalogJointPreview(layout, 0);
    expect(
      overlaps(bounds(vertsForTimber(closed.mesh, 0)), bounds(vertsForTimber(closed.mesh, 1))),
    ).toBe(true);

    const early = buildCatalogJointPreview(layout, 0.2);
    const postEarly = labelOf(early, "T-02");
    const beamEarly = labelOf(early, "T-01");
    const crossEarly = labelOf(early, "T-03");
    const postClosed = labelOf(closed, "T-02");
    const beamClosed = labelOf(closed, "T-01");
    const crossClosed = labelOf(closed, "T-03");
    expect(postEarly.position[0]).toBeGreaterThan(postClosed.position[0] + 0.4);
    expect(Math.abs(postEarly.position[1] - postClosed.position[1])).toBeLessThan(0.05);
    expect(Math.abs(beamEarly.position[0] - beamClosed.position[0])).toBeLessThan(0.05);
    expect(Math.abs(crossEarly.position[2] - crossClosed.position[2])).toBeLessThan(0.05);

    const mid = buildCatalogJointPreview(layout, 0.5);
    expect(labelOf(mid, "T-03").position[1]).toBeGreaterThan(crossClosed.position[1] + 0.2);
    expect(Math.abs(labelOf(mid, "T-01").position[0] - beamClosed.position[0])).toBeLessThan(0.05);

    const open = buildCatalogJointPreview(layout, 1);
    expect(labelOf(open, "T-01").position[0]).toBeLessThan(beamClosed.position[0] - 0.4);
    expect(labelOf(open, "T-02").position[0]).toBeGreaterThan(postClosed.position[0] + 0.4);
    expect(labelOf(open, "T-03").position[1]).toBeGreaterThan(crossClosed.position[1] + 0.4);
    const closedSpan = Math.hypot(
      beamClosed.position[0] - postClosed.position[0],
      beamClosed.position[1] - postClosed.position[1],
      beamClosed.position[2] - postClosed.position[2],
    );
    const openSpan = Math.hypot(
      labelOf(open, "T-01").position[0] - labelOf(open, "T-02").position[0],
      labelOf(open, "T-01").position[1] - labelOf(open, "T-02").position[1],
      labelOf(open, "T-01").position[2] - labelOf(open, "T-02").position[2],
    );
    expect(openSpan).toBeGreaterThan(closedSpan + 0.5);
  });

  it("opens Sanpou Shikuchi without driving one timber into another", () => {
    const layout = adaptJointToStock("jp-sanpou-shikuchi", { stock: stockFor(3, 60) });
    const side = layout.resolvedParamsMm.sideMm ?? 60;
    const wing = layout.resolvedParamsMm.wingMm ?? 170;
    const boxes = sanpouBoxesMm(side, wing);
    const path = catalogAssemblyPathFor("jp-sanpou-shikuchi", layout);
    for (const ratio of [0, 0.1, 0.2, 0.38, 0.5, 0.68, 0.85, 1]) {
      const offsets = [0, 1, 2].map((timber) => catalogPieceOffsetMm(path, timber, ratio));
      expect(sanpouOverlapPairs(boxes, offsets), `ratio ${ratio}`).toEqual([]);
    }
    const openOffsets = [0, 1, 2].map((timber) => catalogPieceOffsetMm(path, timber, 1));
    const openBoxes = boxes.map((timberBoxes, timber) =>
      timberBoxes.map((box) => shiftBox(box, openOffsets[timber]!)),
    );
    expect(aabbOverlap(boundsOf(openBoxes[0]!), boundsOf(openBoxes[1]!))).toBe(false);
    expect(aabbOverlap(boundsOf(openBoxes[0]!), boundsOf(openBoxes[2]!))).toBe(false);
    expect(aabbOverlap(boundsOf(openBoxes[1]!), boundsOf(openBoxes[2]!))).toBe(false);
  });

  it("opens Okkake Daisen Tsugi by drawing the pins before the scarf lifts", () => {
    const layout = adaptJointToStock("jp-okkake-daisen-tsugi", {
      stock: stockFor(2, 105, 420),
    });
    const path = catalogAssemblyPathFor("jp-okkake-daisen-tsugi", layout);
    expect(path.kind).toBe("sequence");

    const closed = buildCatalogJointPreview(layout, 0);
    expect(
      overlaps(bounds(vertsForTimber(closed.mesh, 0)), bounds(vertsForTimber(closed.mesh, 1))),
    ).toBe(true);
    expect(closed.labels.some((l) => l.code === "T-03")).toBe(true);

    const pinStep = buildCatalogJointPreview(layout, 0.15);
    expect(labelOf(pinStep, "T-03").position[1]).toBeGreaterThan(labelOf(closed, "T-03").position[1] + 0.3);
    expect(Math.abs(labelOf(pinStep, "T-01").position[1] - labelOf(closed, "T-01").position[1])).toBeLessThan(
      0.05,
    );

    const open = buildCatalogJointPreview(layout, 1);
    expect(labelOf(open, "T-01").position[1]).toBeGreaterThan(labelOf(closed, "T-01").position[1] + 2);
    expect(Math.abs(labelOf(open, "T-01").position[0] - labelOf(closed, "T-01").position[0])).toBeLessThan(
      0.05,
    );
  });

  it("opens Kanawa Tsugi by drawing the pin, shifting the scarf, then lifting", () => {
    const layout = adaptJointToStock("jp-kanawa-tsugi", { stock: stockFor(2, 105, 420) });
    expect(catalogAssemblyPathFor("jp-kanawa-tsugi", layout).kind).toBe("sequence");
    const closed = buildCatalogJointPreview(layout, 0);
    const pinOut = buildCatalogJointPreview(layout, 0.15);
    expect(labelOf(pinOut, "T-03").position[1]).toBeGreaterThan(labelOf(closed, "T-03").position[1] + 0.3);
    expect(Math.abs(labelOf(pinOut, "T-01").position[0] - labelOf(closed, "T-01").position[0])).toBeLessThan(
      0.05,
    );
    const shifted = buildCatalogJointPreview(layout, 0.4);
    expect(Math.abs(labelOf(shifted, "T-01").position[0] - labelOf(closed, "T-01").position[0])).toBeGreaterThan(
      0.05,
    );
    const open = buildCatalogJointPreview(layout, 1);
    expect(labelOf(open, "T-01").position[1]).toBeGreaterThan(labelOf(closed, "T-01").position[1] + 2);
  });

  it("keeps Ari kake on one vertical drop", () => {
    expect(catalogJointHasSequence("jp-ari-kake")).toBe(false);
    const layout = adaptJointToStock("jp-ari-kake", { stock: stockFor(2, 105, 420) });
    const closed = buildCatalogJointPreview(layout, 0);
    const open = buildCatalogJointPreview(layout, 1);
    expect(labelOf(open, "T-01").position[1]).toBeGreaterThan(labelOf(closed, "T-01").position[1] + 2);
    expect(Math.abs(labelOf(open, "T-01").position[0] - labelOf(closed, "T-01").position[0])).toBeLessThan(
      0.05,
    );
  });
});

describe("getJointAssemblyPath host and MCP", () => {

  it("names catalog pieces and the catalog joint while that preview is open", () => {
    const host = new HostSession();
    host.loadShopBeamJoint("sec-60x60");
    expect(host.getStudioJointTitle()).toMatch(/Shop 60/);
    expect(host.getTimberIdentities().map((t) => t.code)).toEqual(["T-01", "T-02"]);

    expect(host.applyCatalogJoint("jp-sanpou-shikuchi").ok).toBe(true);
    expect(host.getStudioJointTitle()).toBe("Sanpou Shikuchi");
    expect(host.getTimberIdentities().map((t) => t.code)).toEqual(["T-01", "T-02", "T-03"]);

    expect(host.applyCatalogJoint("jp-okkake-daisen-tsugi").ok).toBe(true);
    expect(host.getStudioJointTitle()).toBe("Okkake Daisen Tsugi");
    expect(host.getTimberIdentities().map((t) => t.code)).toEqual(["T-01", "T-02", "T-03", "T-04"]);
  });
});
