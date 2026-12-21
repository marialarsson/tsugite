/**
 * Japanese catalog solids whose cuts have to match the seating path.
 * A splice is two beams end to end. A connection is a beam entering a crossing
 * member. Drop joints keep the seat on viewer Y so a lift unseats them.
 */

import { addBox, addPrism, mm, sectionAtX, type MeshBuffers, type Vec3 } from "./catalogPreviewMesh.js";
import type { TimberSolid } from "./catalogPreviewSolids.js";
import type { AdaptedJointLayout } from "./types.js";
import { mortiseAndTenon, mortiseDims } from "./catalogPreviewShopSolids.js";
import { japaneseJointIsSplice, japaneseSeatingFor } from "./japanese/japaneseSeating.js";

function half(v: number): number {
  return v / 2;
}

function stockMm(layout: AdaptedJointLayout): number {
  return (
    layout.resolvedParamsMm.thicknessMm ??
    layout.resolvedParamsMm.sizeMm ??
    layout.resolvedParamsMm.memberThicknessMm ??
    105
  );
}

function beamStub(layout: AdaptedJointLayout): number {
  return mm(Math.max(stockMm(layout) * 1.5, 120));
}

function lockSizeMm(layout: AdaptedJointLayout): number {
  return Math.max(12, Math.round(stockMm(layout) / 7));
}

/** Loose pins, keys, wedges, or plugs. They leave on their own step. */
export function japaneseLockSolids(layout: AdaptedJointLayout): TimberSolid[] {
  const seating = japaneseSeatingFor(layout.jointTypeId);
  if (!seating?.lock || seating.lockCount < 1) return [];
  const t = mm(stockMm(layout));
  const lock = mm(lockSizeMm(layout));
  const halfT = half(t);
  const halfL = half(lock);
  const splice = layout.jointTypeId.includes("splice") || japaneseJointIsSplice(layout.jointTypeId);
  return Array.from({ length: seating.lockCount }, (_, i) => {
    const spread = (i - (seating.lockCount - 1) / 2) * lock * 2.2;
    const x = splice ? spread : mm(8);
    const z = splice ? 0 : spread;
    return {
      timber: 2 + i,
      labelAt: [x, halfT + 0.25, z] as Vec3,
      draw: (b: MeshBuffers, open: Vec3) => {
        if (seating.lock === "wedge") {
          addPrism(
            b,
            x - halfL,
            x + halfL,
            sectionAtX(x - halfL, [
              [-halfT, z - halfL],
              [halfT, z - halfL * 0.4],
              [halfT, z + halfL * 0.4],
              [-halfT, z + halfL],
            ]),
            sectionAtX(x + halfL, [
              [-halfT, z - halfL],
              [halfT, z - halfL * 0.4],
              [halfT, z + halfL * 0.4],
              [-halfT, z + halfL],
            ]),
            open,
          );
          return;
        }
        addBox(b, [x - halfL, -halfT, z - halfL], [x + halfL, halfT, z + halfL], open);
      },
    };
  });
}

/** End-to-end tenon splice: the tenon leaves along the beam. */
export function spliceTenonSolids(layout: AdaptedJointLayout): TimberSolid[] {
  const d = mortiseDims(layout);
  const W = mm(d.memberWidthMm);
  const T = mm(d.memberThicknessMm);
  const t = mm(Math.min(d.tenonThicknessMm, d.memberThicknessMm / 2));
  const L = mm(Math.max(d.tenonLengthMm, stockMm(layout) * 0.4));
  const tw = mm(Math.min(d.tenonWidthMm, d.memberWidthMm - 4));
  const beam = beamStub(layout);
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, -half(T), -half(W)], [0, half(T), half(W)], open);
        addBox(b, [0, -half(t), -half(tw)], [L, half(t), half(tw)], open);
      },
    },
    {
      timber: 1,
      labelAt: [beam + L + 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [0, -half(T), -half(W)], [L, -half(T), half(W)], open);
        addBox(b, [0, half(t), -half(W)], [L, half(T), half(W)], open);
        addBox(b, [0, -half(t), -half(W)], [L, half(t), -half(tw)], open);
        addBox(b, [0, -half(t), half(tw)], [L, half(t), half(W)], open);
        addBox(b, [L, -half(T), -half(W)], [beam + L, half(T), half(W)], open);
      },
    },
  ];
}

/** Housed splice that seats by a vertical drop. The housing is open on top. */
export function housedDropTenonSolids(layout: AdaptedJointLayout): TimberSolid[] {
  const tMm = stockMm(layout);
  const t = mm(tMm);
  const halfT = half(t);
  const tenon = mm(layout.resolvedParamsMm.tenonLengthMm ?? tMm / 3);
  const neck = mm(layout.resolvedParamsMm.neckWidthMm ?? tMm / 3);
  const beam = beamStub(layout);
  const yMid = 0;
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, -halfT, -halfT], [0, halfT, halfT], open);
        addBox(b, [0, yMid, -half(neck)], [tenon, halfT, half(neck)], open);
      },
    },
    {
      timber: 1,
      labelAt: [beam + tenon + 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [0, -halfT, -halfT], [tenon, yMid, halfT], open);
        addBox(b, [0, yMid, -halfT], [tenon, halfT, -half(neck)], open);
        addBox(b, [0, yMid, half(neck)], [tenon, halfT, halfT], open);
        addBox(b, [tenon, -halfT, -halfT], [beam + tenon, halfT, halfT], open);
      },
    },
  ];
}

/** Half-lap with the seat on Y so a drop unseats the shelves. */
export function dropLapSolids(layout: AdaptedJointLayout): TimberSolid[] {
  const t = mm(stockMm(layout));
  const lap = mm(layout.resolvedParamsMm.lapMm ?? stockMm(layout) / 2);
  const overlap = mm(layout.resolvedParamsMm.overlapMm ?? stockMm(layout));
  const beam = beamStub(layout);
  const halfT = half(t);
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, -halfT, -halfT], [0, halfT, halfT], open);
        addBox(b, [0, -halfT + lap, -halfT], [overlap, halfT, halfT], open);
      },
    },
    {
      timber: 1,
      labelAt: [beam + overlap + 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [0, -halfT, -halfT], [overlap, -halfT + lap, halfT], open);
        addBox(b, [overlap, -halfT, -halfT], [beam + overlap, halfT, halfT], open);
      },
    },
  ];
}

/** Halved scarf that seats by a vertical drop. */
export function dropScarfSolids(layout: AdaptedJointLayout): TimberSolid[] {
  const t = mm(stockMm(layout));
  const splice = mm(layout.resolvedParamsMm.spliceLengthMm ?? stockMm(layout) * 2);
  const beam = beamStub(layout);
  const halfT = half(t);
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, -halfT, -halfT], [0, halfT, halfT], open);
        addBox(b, [0, 0, -halfT], [splice, halfT, halfT], open);
      },
    },
    {
      timber: 1,
      labelAt: [beam + splice + 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [0, -halfT, -halfT], [splice, 0, halfT], open);
        addBox(b, [splice, -halfT, -halfT], [beam + splice, halfT, halfT], open);
      },
    },
  ];
}

/**
 * Fan tenon: the flare cannot leave a closed mortise on the beam axis.
 * The pocket is open on +Y so the tenon lifts out.
 */
export function fanTenonSolids(layout: AdaptedJointLayout): TimberSolid[] {
  const t = mm(stockMm(layout));
  const halfT = half(t);
  const neck = mm(stockMm(layout) / 3);
  const flare = mm(stockMm(layout) / 2);
  const length = mm(stockMm(layout) * 0.7);
  const beam = beamStub(layout);
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, -halfT, -halfT], [0, halfT, halfT], open);
        addPrism(
          b,
          0,
          length,
          sectionAtX(0, [
            [-halfT, -half(neck)],
            [halfT, -half(neck)],
            [halfT, half(neck)],
            [-halfT, half(neck)],
          ]),
          sectionAtX(length, [
            [-halfT, -half(flare)],
            [halfT, -half(flare)],
            [halfT, half(flare)],
            [-halfT, half(flare)],
          ]),
          open,
        );
      },
    },
    {
      timber: 1,
      labelAt: [0, -beam - 0.2, 0],
      draw: (b, open) => {
        addBox(b, [0, -beam, -halfT], [length + halfT, -halfT, halfT], open);
        addBox(b, [length, -halfT, -halfT], [length + halfT, halfT, halfT], open);
        addBox(b, [0, -halfT, -halfT], [length, halfT, -half(flare)], open);
        addBox(b, [0, -halfT, half(flare)], [length, halfT, halfT], open);
      },
    },
  ];
}

/** Crossing dovetail: the beam drops into a sill pocket open on top. */
export function crossingDropDovetailSolids(layout: AdaptedJointLayout): TimberSolid[] {
  const t = mm(stockMm(layout));
  const halfT = half(t);
  const neck = mm(layout.resolvedParamsMm.neckWidthMm ?? stockMm(layout) * 0.28);
  const tail = mm(layout.resolvedParamsMm.tailWidthMm ?? stockMm(layout) * 0.48);
  const reach = mm(layout.resolvedParamsMm.overlapMm ?? stockMm(layout) * 0.7);
  const beam = beamStub(layout);
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, -halfT, -halfT], [0, halfT, halfT], open);
        addPrism(
          b,
          0,
          reach,
          sectionAtX(0, [
            [0, -half(neck)],
            [halfT, -half(neck)],
            [halfT, half(neck)],
            [0, half(neck)],
          ]),
          sectionAtX(reach, [
            [0, -half(tail)],
            [halfT, -half(tail)],
            [halfT, half(tail)],
            [0, half(tail)],
          ]),
          open,
        );
      },
    },
    {
      timber: 1,
      labelAt: [0, 0, beam + 0.2],
      draw: (b, open) => {
        addBox(b, [0, -halfT, -beam], [reach + halfT, halfT, -halfT], open);
        addBox(b, [0, -halfT, halfT], [reach + halfT, halfT, beam], open);
        addBox(b, [reach, -halfT, -halfT], [reach + halfT, halfT, halfT], open);
        addBox(b, [0, -halfT, -halfT], [reach, 0, halfT], open);
        // Flared dovetail socket cheeks on upper half (open on +Y).
        addPrism(
          b,
          0,
          reach,
          sectionAtX(0, [
            [0, -halfT],
            [0, -half(neck)],
            [halfT, -half(neck)],
            [halfT, -halfT],
          ]),
          sectionAtX(reach, [
            [0, -halfT],
            [0, -half(tail)],
            [halfT, -half(tail)],
            [halfT, -halfT],
          ]),
          open,
        );
        addPrism(
          b,
          0,
          reach,
          sectionAtX(0, [
            [0, half(neck)],
            [0, halfT],
            [halfT, halfT],
            [halfT, half(neck)],
          ]),
          sectionAtX(reach, [
            [0, half(tail)],
            [0, halfT],
            [halfT, halfT],
            [halfT, half(tail)],
          ]),
          open,
        );
      },
    },
  ];
}

/** Connecting tenon stays a rail into a post; splice tenons meet end to end. */
export function japaneseTenonSolids(layout: AdaptedJointLayout): TimberSolid[] {
  if (japaneseJointIsSplice(layout.jointTypeId)) return spliceTenonSolids(layout);
  return mortiseAndTenon(layout);
}
