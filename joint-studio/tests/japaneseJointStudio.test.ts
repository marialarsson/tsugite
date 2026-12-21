/**
 * Each Japanese catalog joint opens on the path its cuts allow.
 * A straight slide fails when a pin, key, wedge, plug, drop seat, or flare
 * would drive one timber through the other.
 */
import { beforeEach, describe, expect, it } from "vitest";
import {
  HostSession,
  adaptJointToStock,
  buildCatalogJointPreview,
  catalogAssemblyPathFor,
  catalogOpenAxisFor,
  catalogPieceOffsetMm,
  japaneseJointIsSplice,
  japaneseSeatingFor,
  listJoineryCatalog,
  resetJoineryRegistryForTests,
} from "../src/core/index.js";

beforeEach(() => {
  resetJoineryRegistryForTests();
});

function stockFor(meta: { memberCount: number; minStockMm?: number }) {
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

function labelOf(
  preview: { labels: Array<{ code: string; position: [number, number, number] }> },
  code: string,
) {
  return preview.labels.find((l) => l.code === code)!;
}

describe("Japanese joint studio seating", () => {
  const japanese = listJoineryCatalog({ style: "japanese", status: "implemented" });

  it("lists every Japanese catalog joint", () => {
    expect(japanese.length).toBe(64);
  });

  for (const meta of japanese) {
    describe(meta.id, () => {
      it("opens on the seating path, not a colliding straight slide", () => {
        const seating = japaneseSeatingFor(meta.id);
        expect(seating).not.toBeNull();
        expect(catalogOpenAxisFor(meta.id)).toBe(seating!.seat);

        const layout = adaptJointToStock(meta.id, { stock: stockFor(meta) });
        expect(layout.issues ?? []).toEqual([]);
        const path = catalogAssemblyPathFor(meta.id, layout);
        const closed = buildCatalogJointPreview(layout, 0);
        const open = buildCatalogJointPreview(layout, 1);

        if (seating!.lock) {
          expect(path.kind).toBe("sequence");
          expect(closed.labels.length).toBeGreaterThanOrEqual(meta.memberCount + seating!.lockCount);
          const lockStep = buildCatalogJointPreview(layout, 0.15);
          const lockClosed = labelOf(closed, "T-03");
          const lockEarly = labelOf(lockStep, "T-03");
          const lockMoved =
            Math.hypot(
              lockEarly.position[0] - lockClosed.position[0],
              lockEarly.position[1] - lockClosed.position[1],
              lockEarly.position[2] - lockClosed.position[2],
            ) > 0.2;
          expect(lockMoved).toBe(true);
          expect(
            Math.hypot(
              labelOf(lockStep, "T-01").position[0] - labelOf(closed, "T-01").position[0],
              labelOf(lockStep, "T-01").position[1] - labelOf(closed, "T-01").position[1],
              labelOf(lockStep, "T-01").position[2] - labelOf(closed, "T-01").position[2],
            ),
          ).toBeLessThan(0.08);
        } else if (seating!.seat === "explode3") {
          expect(path.kind).toBe("sequence");
          const early = buildCatalogJointPreview(layout, 0.2);
          const last = meta.id === "jp-sanpou-shikuchi" ? "T-02" : "T-03";
          expect(
            Math.hypot(
              labelOf(early, last).position[0] - labelOf(closed, last).position[0],
              labelOf(early, last).position[1] - labelOf(closed, last).position[1],
              labelOf(early, last).position[2] - labelOf(closed, last).position[2],
            ),
          ).toBeGreaterThan(0.3);
        } else {
          expect(path.kind).toBe("straight");
        }

        const a0 = labelOf(closed, "T-01").position;
        const b0 = labelOf(closed, "T-02").position;
        const a1 = labelOf(open, "T-01").position;
        const b1 = labelOf(open, "T-02").position;
        if (seating!.seat === "drop") {
          expect(a1[1] - a0[1]).toBeGreaterThan(1);
          if (meta.id !== "jp-kanawa-tsugi") {
            expect(Math.abs(a1[0] - a0[0])).toBeLessThan(0.2);
          }
        } else if (seating!.seat === "y") {
          expect(Math.abs(a1[1] - a0[1]) + Math.abs(b1[1] - b0[1])).toBeGreaterThan(1);
        } else if (seating!.seat === "x") {
          expect(Math.abs(a1[0] - a0[0]) + Math.abs(b1[0] - b0[0])).toBeGreaterThan(1);
        }

        if (japaneseJointIsSplice(meta.id) && seating!.seat !== "explode3" && seating!.seat !== "y") {
          expect(Math.abs(b0[0] - a0[0])).toBeGreaterThan(Math.abs(b0[2] - a0[2]));
        }

        const host = new HostSession();
        expect(host.applyCatalogJoint(meta.id).ok).toBe(true);
        host.setJointOpen(0.2);
        const live = host.getJointAssemblyPath();
        expect(live.jointTypeId).toBe(meta.id);
        if (seating!.lock || seating!.seat === "explode3") {
          expect(live.kind).toBe("sequence");
        }
        const travel = catalogPieceOffsetMm(path, 0, 1);
        expect(Math.hypot(travel[0], travel[1], travel[2])).toBeGreaterThan(20);
      });
    });
  }
});
