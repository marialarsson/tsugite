/**
 * Every book-inventory joint is implemented, opens on its assembly axis,
 * and Sumiyoshi plate mm match adaptToStock at the plate reference thickness.
 */
import { beforeEach, describe, expect, it } from "vitest";
import {
  BOOK_ENCODINGS,
  HostSession,
  JAPANESE_BOOK_INVENTORY,
  adaptJointToStock,
  buildCatalogJointPreview,
  catalogOpenAxisFor,
  catalogPieceSeparation,
  encodingById,
  listJoineryCatalog,
  resetJoineryRegistryForTests,
} from "../src/core/index.js";

beforeEach(() => {
  resetJoineryRegistryForTests();
});

function stockFor(meta: { memberCount: number; minStockMm?: number; maxStockMm?: number }) {
  const size = Math.max(meta.minStockMm ?? 60, 60);
  const roles =
    meta.memberCount >= 3
      ? (["x-bar", "y-bar", "z-bar"] as const)
      : (["male", "female"] as const);
  return roles.slice(0, meta.memberCount).map((role, i) => ({
    id: `s${i}`,
    widthMm: size,
    thicknessMm: size,
    lengthMm: Math.max(400, size * 4),
    role,
  }));
}

describe("Japanese book encodings — full catalog", () => {
  it("encodes every inventory joint (no planned stubs left)", () => {
    expect(BOOK_ENCODINGS).toHaveLength(56);
    const jp = listJoineryCatalog({ family: "japanese-parametric" });
    expect(jp).toHaveLength(JAPANESE_BOOK_INVENTORY.length);
    expect(jp.every((j) => j.status === "implemented")).toBe(true);
    expect(jp.every((j) => j.assemblyOpen != null)).toBe(true);
    for (const entry of JAPANESE_BOOK_INVENTORY) {
      expect(entry.implemented).toBe(true);
    }
  });

  const japanese = listJoineryCatalog({ family: "japanese-parametric" });

  for (const meta of japanese) {
    describe(meta.id, () => {
      it("adapts, builds a mesh, and opens along the assembly axis", () => {
        const layout = adaptJointToStock(meta.id, { stock: stockFor(meta) });
        expect(layout.issues ?? []).toEqual([]);
        expect(Object.keys(layout.resolvedParamsMm).length).toBeGreaterThan(2);
        const closed = buildCatalogJointPreview(layout, 0);
        const open = buildCatalogJointPreview(layout, 1);
        expect(closed.mesh.positions.length).toBeGreaterThan(36);
        expect(closed.labels.length).toBeGreaterThanOrEqual(meta.memberCount);
        const axis = catalogOpenAxisFor(meta.id);
        expect(axis).toBe(meta.assemblyOpen);
        if (axis === "drop") {
          const d =
            Math.abs(open.labels[0]!.position[1]! - open.labels[1]!.position[1]!) -
            Math.abs(closed.labels[0]!.position[1]! - closed.labels[1]!.position[1]!);
          expect(d).toBeGreaterThan(2);
        } else if (axis === "explode3") {
          expect(catalogPieceSeparation(layout, 1)).toBeGreaterThan(
            catalogPieceSeparation(layout, 0) + 0.5,
          );
        } else {
          expect(catalogPieceSeparation(layout, 1)).toBeGreaterThan(
            catalogPieceSeparation(layout, 0) + 0.5,
          );
        }
      });

      it("host applyCatalogJoint opens the joint", () => {
        const host = new HostSession();
        const result = host.applyCatalogJoint(meta.id);
        expect(result.ok).toBe(true);
        expect(host.getViewState().catalogJointId).toBe(meta.id);
        host.setView({ openJoint: false, openRatio: 0 });
        const closed = host.getTimberLabelAnchors();
        host.setView({ openJoint: true, openRatio: 1 });
        const opened = host.getTimberLabelAnchors();
        expect(opened.length).toBeGreaterThanOrEqual(2);
        const axis = catalogOpenAxisFor(meta.id);
        if (axis === "drop") {
          const d =
            Math.abs(opened[0]!.position[1]! - opened[1]!.position[1]!) -
            Math.abs(closed[0]!.position[1]! - closed[1]!.position[1]!);
          expect(d).toBeGreaterThan(2);
        } else {
          const dist = (a: { position: number[] }, b: { position: number[] }) =>
            Math.hypot(
              a.position[0]! - b.position[0]!,
              a.position[1]! - b.position[1]!,
              a.position[2]! - b.position[2]!,
            );
          expect(dist(opened[0]!, opened[1]!)).toBeGreaterThan(dist(closed[0]!, closed[1]!) + 0.5);
        }
      });
    });
  }

  it("SPLICE 06 cross tenon matches plate mm at 105", () => {
    const layout = adaptJointToStock("jp-sumiyoshi-splice-06-cross-tenon", {
      stock: stockFor({ memberCount: 2, minStockMm: 105 }),
    });
    expect(layout.resolvedParamsMm.crossArmWidthMm).toBe(30);
    expect(layout.resolvedParamsMm.shoulderMm).toBe(37.5);
    expect(layout.resolvedParamsMm.tenonLengthMm).toBe(30);
    expect(encodingById("jp-sumiyoshi-splice-06-cross-tenon")?.provenance).toBe(
      "sumiyoshi-plate",
    );
  });

  it("SPLICE 06 blind box tenon matches plate bands at 105", () => {
    const layout = adaptJointToStock("jp-sumiyoshi-splice-06-blind-tenon", {
      stock: stockFor({ memberCount: 2, minStockMm: 105 }),
    });
    expect(layout.resolvedParamsMm.outerRingMm).toBe(15);
    expect(layout.resolvedParamsMm.coreMm).toBe(45);
    expect(layout.resolvedParamsMm.innerSquareMm).toBe(75);
    expect(
      layout.resolvedParamsMm.outerRingMm! +
        layout.resolvedParamsMm.innerRingMm! +
        layout.resolvedParamsMm.coreMm! +
        layout.resolvedParamsMm.innerRingMm! +
        layout.resolvedParamsMm.outerRingMm!,
    ).toBe(105);
  });

  it("Miyajima splice length is 210 at 105 mm", () => {
    const layout = adaptJointToStock("jp-sumiyoshi-splice-07-miyajima", {
      stock: stockFor({ memberCount: 2, minStockMm: 105 }),
    });
    expect(layout.resolvedParamsMm.spliceLengthMm).toBe(210);
    expect(layout.resolvedParamsMm.endSegmentMm).toBe(52.5);
  });

  it("SPLICE 08 hako sen splice is 315 at 105 mm", () => {
    const layout = adaptJointToStock("jp-sumiyoshi-splice-08-blind-pin", {
      stock: stockFor({ memberCount: 2, minStockMm: 105 }),
    });
    expect(layout.resolvedParamsMm.spliceLengthMm).toBe(315);
  });

  it("column gooseneck joint length is 150 at 105 mm", () => {
    const layout = adaptJointToStock("jp-sumiyoshi-splice-09-four-faces-gooseneck", {
      stock: stockFor({ memberCount: 2, minStockMm: 105 }),
    });
    expect(layout.resolvedParamsMm.spliceLengthMm).toBe(150);
    expect(layout.resolvedParamsMm.headWidthMm).toBe(30);
  });
});
