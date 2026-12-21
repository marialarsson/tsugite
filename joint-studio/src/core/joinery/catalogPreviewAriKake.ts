/**
 * Ari kake catalog solids — Sumiyoshi SPLICE 01.
 * Stepped dovetail splice: half-depth seat and a short tip ari.
 * Viewer Y is up. Male drops onto the female seat. No axial shift.
 * Ratios from woodstruct/references/joints/jp-ari-kake.md.
 */

import {
  addBox,
  addPrism,
  mm,
  sectionAtX,
  type MeshBuffers,
  type Vec3,
} from "./catalogPreviewMesh.js";
import type { TimberSolid } from "./catalogPreviewSolids.js";
import type { AdaptedJointLayout } from "./types.js";

function half(v: number): number {
  return v / 2;
}

function scaleBook(at105: number, layout: AdaptedJointLayout): number {
  const t = layout.resolvedParamsMm.thicknessMm ?? 105;
  return (at105 * t) / 105;
}

function beamStub(layout: AdaptedJointLayout): number {
  const tMm = layout.resolvedParamsMm.thicknessMm ?? 105;
  return mm(Math.max(tMm * 1.5, 120));
}

function cheekSection(
  x: number,
  y0: number,
  y1: number,
  zOuter: number,
  zInner: number,
): Vec3[] {
  return sectionAtX(x, [
    [y0, zOuter],
    [y0, zInner],
    [y1, zInner],
    [y1, zOuter],
  ]);
}

/**
 * Overlap 75 = step lap 60 + tip ari 15 at 105 mm.
 * Neck 30 → tail 50. Half-depth seat on Y.
 */
export function ariKakeSolids(layout: AdaptedJointLayout): TimberSolid[] {
  const tMm = layout.resolvedParamsMm.thicknessMm ?? 105;
  const t = mm(tMm);
  const halfD = mm(layout.resolvedParamsMm.halfDepthMm ?? tMm / 2);
  const overlap = mm(layout.resolvedParamsMm.overlapMm ?? scaleBook(75, layout));
  const step = mm(layout.resolvedParamsMm.stepLengthMm ?? scaleBook(60, layout));
  const doveLen = mm(layout.resolvedParamsMm.dovetailLengthMm ?? scaleBook(15, layout));
  const neck = mm(layout.resolvedParamsMm.neckWidthMm ?? scaleBook(30, layout));
  const tail = mm(layout.resolvedParamsMm.tailWidthMm ?? scaleBook(50, layout));
  const beam = beamStub(layout);
  const halfT = half(t);
  const neckH = half(neck);
  const tailH = half(tail);
  const ySeat = -halfT;
  const yMid = ySeat + halfD;
  const yTop = halfT;
  const dove0 = step;
  const dove1 = step + doveLen;

  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, ySeat, -halfT], [0, yTop, halfT], open);
        // Upper overhang shelf over the female seat.
        addBox(b, [0, yMid, -halfT], [dove0, yTop, halfT], open);
        // Tip dovetail drops from the upper half into the open-top female socket.
        addPrism(
          b,
          dove0,
          dove1,
          sectionAtX(dove0, [
            [ySeat, -neckH],
            [ySeat, neckH],
            [yTop, neckH],
            [yTop, -neckH],
          ]),
          sectionAtX(dove1, [
            [ySeat, -tailH],
            [ySeat, tailH],
            [yTop, tailH],
            [yTop, -tailH],
          ]),
          open,
        );
      },
    },
    {
      timber: 1,
      labelAt: [beam + overlap + 0.2, 0, 0],
      draw: (b: MeshBuffers, open: Vec3) => {
        addBox(b, [overlap, ySeat, -halfT], [beam + overlap, yTop, halfT], open);
        // Lower seat supporting the male shelf.
        addBox(b, [0, ySeat, -halfT], [dove0, yMid, halfT], open);
        // Female dovetail socket cheeks flanking the tip ari (open on +Y).
        addPrism(
          b,
          dove0,
          dove1,
          cheekSection(dove0, ySeat, yTop, -halfT, -neckH),
          cheekSection(dove1, ySeat, yTop, -halfT, -tailH),
          open,
        );
        addPrism(
          b,
          dove0,
          dove1,
          cheekSection(dove0, ySeat, yTop, halfT, neckH),
          cheekSection(dove1, ySeat, yTop, halfT, tailH),
          open,
        );
      },
    },
  ];
}
