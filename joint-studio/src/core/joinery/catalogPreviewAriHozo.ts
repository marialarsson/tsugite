/**
 * Ari hozo sashi — dovetail tenon into a post of the same section.
 * The tip is wider than the neck, so the tenon cannot enter a closed hole
 * along the beam. The socket is open on +Y and the beam drops in.
 * Ratios from the lestrrat OpenSCAD layout (CC BY 2.0). Viewer Y is up.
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

export interface AriHozoDims {
  sizeMm: number;
  tipWidthMm: number;
  rootWidthMm: number;
  tenonHeightMm: number;
  tenonLengthMm: number;
}

/** Millimetre sizes of the dovetail tenon and the neck it locks behind. */
export function ariHozoDims(layout: AdaptedJointLayout): AriHozoDims {
  const sizeMm = layout.resolvedParamsMm.sizeMm ?? 60;
  const tipWidthMm = layout.resolvedParamsMm.ariTopWidthMm ?? (11 * sizeMm) / 15;
  const slantDeg = layout.resolvedParamsMm.ariTopSlantDeg ?? 7;
  const flareMm = Math.tan((slantDeg * Math.PI) / 180) * sizeMm;
  const rootWidthMm = Math.max(tipWidthMm * 0.55, tipWidthMm - 2 * flareMm);
  return {
    sizeMm,
    tipWidthMm,
    rootWidthMm,
    tenonHeightMm: sizeMm / 2,
    tenonLengthMm: sizeMm,
  };
}

function tenonSection(x: number, halfW: number, tenonHalfH: number): Vec3[] {
  return sectionAtX(x, [
    [-tenonHalfH, -halfW],
    [tenonHalfH, -halfW],
    [tenonHalfH, halfW],
    [-tenonHalfH, halfW],
  ]);
}

/**
 * Beam along X, post along Y. Tip wider than the root.
 * Seat cheeks follow the flare. Above the seat the post is open on +Y
 * and at least as wide as the tip, so the tenon can drop in and lift out.
 */
export function ariHozoSolids(layout: AdaptedJointLayout): TimberSolid[] {
  const dims = ariHozoDims(layout);
  const size = mm(dims.sizeMm);
  const halfS = half(size);
  const tenonLen = mm(dims.tenonLengthMm);
  const tipHalf = half(mm(dims.tipWidthMm));
  const rootHalf = half(mm(dims.rootWidthMm));
  const tenonHalfH = half(mm(dims.tenonHeightMm));
  const maleBody = size * 2;
  const femaleArm = size * 2.5;

  return [
    {
      timber: 0,
      labelAt: [-maleBody - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-maleBody, -halfS, -halfS], [0, halfS, halfS], open);
        addPrism(b, 0, tenonLen, tenonSection(0, rootHalf, tenonHalfH), tenonSection(tenonLen, tipHalf, tenonHalfH), open);
      },
    },
    {
      timber: 1,
      labelAt: [tenonLen + 0.25, 0, 0],
      draw: (b: MeshBuffers, open: Vec3) => {
        // Post below the seat, and the floor the tenon drops onto.
        addBox(b, [0, -femaleArm, -halfS], [tenonLen, -tenonHalfH, halfS], open);
        // Slot above the seat, open to the top of the post and as wide as the tip.
        addBox(b, [0, tenonHalfH, -halfS], [tenonLen, femaleArm, -tipHalf], open);
        addBox(b, [0, tenonHalfH, tipHalf], [tenonLen, femaleArm, halfS], open);
        // Seat cheeks follow the dovetail: neck at the beam face, tip at the far face.
        addPrism(
          b,
          0,
          tenonLen,
          sectionAtX(0, [
            [-tenonHalfH, -halfS],
            [tenonHalfH, -halfS],
            [tenonHalfH, -rootHalf],
            [-tenonHalfH, -rootHalf],
          ]),
          sectionAtX(tenonLen, [
            [-tenonHalfH, -halfS],
            [tenonHalfH, -halfS],
            [tenonHalfH, -tipHalf],
            [-tenonHalfH, -tipHalf],
          ]),
          open,
        );
        addPrism(
          b,
          0,
          tenonLen,
          sectionAtX(0, [
            [-tenonHalfH, rootHalf],
            [tenonHalfH, rootHalf],
            [tenonHalfH, halfS],
            [-tenonHalfH, halfS],
          ]),
          sectionAtX(tenonLen, [
            [-tenonHalfH, tipHalf],
            [tenonHalfH, tipHalf],
            [tenonHalfH, halfS],
            [-tenonHalfH, halfS],
          ]),
          open,
        );
      },
    },
  ];
}
