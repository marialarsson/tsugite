/**
 * Three-timber catalog solids: Igeta well-curb, Sanpou, and a seating crossing
 * for other three-way family cards. Cuts follow lestrrat ratios (CC BY 2.0).
 * The post stands on Y so the studio camera reads a vertical member.
 */

import {
  addBox,
  mm,
  pushQuad,
  pushTriangle,
  type MeshBuffers,
  type Vec3,
} from "./catalogPreviewMesh.js";
import type { TimberSolid } from "./catalogPreviewSolids.js";
import type { AdaptedJointLayout } from "./types.js";

function half(v: number): number {
  return v / 2;
}

function barArm(size: number): number {
  return Math.max(size * 2, mm(120));
}

/**
 * Igeta Shikuchi — three square bars occupy one crossing.
 * Finger width is size/3. The upright post keeps four corner fingers;
 * each beam keeps a middle tongue that fills the post voids.
 */
export function igetaShikuchiSolid(layout: AdaptedJointLayout): TimberSolid[] {
  const size = mm(layout.resolvedParamsMm.sizeMm ?? layout.resolvedParamsMm.sideMm ?? 60);
  const finger = mm(layout.resolvedParamsMm.fingerMm ?? (layout.resolvedParamsMm.sizeMm ?? 60) / 3);
  return wellCurbCrossing(size, finger);
}

/**
 * Other three-way cards share the same seating: three full bars, notches that
 * the neighbouring timber occupies. A thin peg through a gap is not a crossing.
 */
export function threeWayCrossingSolid(layout: AdaptedJointLayout): TimberSolid[] {
  const sizeMm = layout.resolvedParamsMm.sizeMm ?? layout.resolvedParamsMm.sideMm ?? 60;
  const size = mm(sizeMm);
  const finger = mm(layout.resolvedParamsMm.fingerMm ?? sizeMm / 3);
  return wellCurbCrossing(size, finger);
}

function wellCurbCrossing(size: number, finger: number): TimberSolid[] {
  const halfS = half(size);
  const f2 = half(finger);
  const arm = barArm(size);
  const x0 = -halfS;
  const x1 = halfS;
  const y0 = -halfS;
  const y1 = halfS;
  const z0 = -halfS;
  const z1 = halfS;
  return [
    {
      timber: 0,
      labelAt: [-arm - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-arm, y0, z0], [x0, y1, z1], open);
        addBox(b, [x1, y0, z0], [arm, y1, z1], open);
        // Lower half: middle tongue along X, filling the post cheeks.
        addBox(b, [x0, y0, -f2], [x1, 0, f2], open);
        // Upper half: tongues at both ends of the crossing.
        addBox(b, [x0, 0, -f2], [x0 + finger, y1, f2], open);
        addBox(b, [x1 - finger, 0, -f2], [x1, y1, f2], open);
      },
    },
    {
      timber: 1,
      labelAt: [0, arm + 0.2, 0],
      draw: (b, open) => {
        addBox(b, [x0, -arm, z0], [x1, y0, z1], open);
        addBox(b, [x0, y1, z0], [x1, arm, z1], open);
        // Four corner fingers through the crossing.
        for (const x of [x0, x1 - finger] as const) {
          for (const z of [z0, z1 - finger] as const) {
            addBox(b, [x, y0, z], [x + finger, y1, z + finger], open);
          }
        }
      },
    },
    {
      timber: 2,
      labelAt: [0, 0, arm + 0.2],
      draw: (b, open) => {
        addBox(b, [x0, y0, -arm], [x1, y1, z0], open);
        addBox(b, [x0, y0, z1], [x1, y1, arm], open);
        // Upper half: middle tongue along Z.
        addBox(b, [-f2, 0, z0], [f2, y1, z1], open);
        // Lower half: tongues at both ends of the crossing.
        addBox(b, [-f2, y0, z0], [f2, 0, z0 + finger], open);
        addBox(b, [-f2, y0, z1 - finger], [f2, 0, z1], open);
      },
    },
  ];
}

/**
 * Sanpou Shikuchi — three cuboids, half-laps, and a peg (lestrrat).
 * Drawn with the post on Y so the studio camera reads a vertical member.
 * The post is one timber: wings plus the peg-quarter housing the beams leave
 * open. A pair of wings joined only by the peg is the OpenSCAD puzzle, not
 * the timber.
 * The first beam carries a slot through its far wing so the post waist can
 * slide out sideways. The shafts stay above and below the beams.
 */
export function sanpouShikuchiSolid(layout: AdaptedJointLayout): TimberSolid[] {
  const sideMm = layout.resolvedParamsMm.sideMm ?? layout.resolvedParamsMm.sizeMm ?? 60;
  const side = mm(sideMm);
  const wing = mm(Math.max(layout.resolvedParamsMm.wingMm ?? 120, sideMm));
  const peg = mm(layout.resolvedParamsMm.pegRadiusMm ?? sideMm / 4);
  const h = half(side);
  const pegX = side / 4;
  const pegY = -side / 4;
  return [
    {
      timber: 0,
      labelAt: [-wing - 0.2, 0, 0],
      draw: (b, open) => {
        addBoxL(b, [-wing - h, -h, -h], [-h, h, h], open);
        // Far wing keeps the half the waist does not travel through.
        addBoxL(b, [h, 0, -h], [wing + h, h, h], open);
        // Lower half-lap, leaving the lower-right quadrant open for the peg.
        addBoxL(b, [-h, -h, -h], [0, h, 0], open);
        addBoxL(b, [0, 0, -h], [h, h, 0], open);
        // Inner block on the upper half locks the crossing beam.
        addBoxL(b, [0, 0, 0], [h, h, h], open);
      },
    },
    {
      timber: 1,
      labelAt: [0, wing + 0.2, 0],
      draw: (b, open) => {
        addBoxL(b, [-h, -h, -wing - h], [h, h, -h], open);
        addBoxL(b, [-h, -h, h], [h, h, wing + h], open);
        // Peg quarter the beams leave open: x [0,h], y [-h,0], through the crossing.
        addBoxL(b, [0, -h, -h], [h, 0, h], open);
        addPegY(b, -h, h, pegX, pegY, peg, open);
      },
    },
    {
      timber: 2,
      labelAt: [0, 0, wing + 0.2],
      draw: (b, open) => {
        addBoxL(b, [-h, -wing - h, -h], [h, -h, h], open);
        addBoxL(b, [-h, h, -h], [h, wing + h, h], open);
        addBoxL(b, [-h, -h, 0], [0, h, h], open);
      },
    },
  ];
}

/** Box in lestrrat centred axes, drawn with Y/Z swapped so the post stands up. */
function addBoxL(b: MeshBuffers, min: Vec3, max: Vec3, open: Vec3): void {
  addBox(b, [min[0], min[2], min[1]], [max[0], max[2], max[1]], open);
}

/** Octagonal peg along viewer Y. Arguments x/z are lestrrat X/Y, swapped here. */
function addPegY(
  b: MeshBuffers,
  y0: number,
  y1: number,
  lestrratX: number,
  lestrratY: number,
  r: number,
  open: Vec3,
): void {
  const x = lestrratX;
  const z = lestrratY;
  const ya = Math.min(y0, y1);
  const yb = Math.max(y0, y1);
  const sides = 8;
  const ring = (y: number): Vec3[] =>
    Array.from({ length: sides }, (_, i) => {
      const a = (i / sides) * Math.PI * 2 + Math.PI / 8;
      return [x + Math.cos(a) * r, y, z + Math.sin(a) * r] as Vec3;
    });
  const s0 = ring(ya).map((p): Vec3 => [p[0] + open[0], p[1] + open[1], p[2] + open[2]]);
  const s1 = ring(yb).map((p): Vec3 => [p[0] + open[0], p[1] + open[1], p[2] + open[2]]);
  const end = b.endColor;
  for (let i = 1; i < sides - 1; i++) {
    pushTriangle(b, s0[0]!, s0[i + 1]!, s0[i]!, end);
    pushTriangle(b, s1[0]!, s1[i]!, s1[i + 1]!, end);
  }
  for (let i = 0; i < sides; i++) {
    const j = (i + 1) % sides;
    pushQuad(b, [s0[i]!, s0[j]!, s1[j]!, s1[i]!]);
  }
}
