/**
 * Koshikake kamatsugi catalog solids — Sumiyoshi SPLICE 02.
 * Stepped gooseneck splice: half-depth seat, neck, flared head.
 * Viewer Y is up. The female keeps the seat and a pocket open on top.
 * The male gooseneck drops in from above. No axial slide.
 * Ratios from woodstruct/references/joints/jp-koshikake-kamatsugi.md.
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
 * Tongue 150 = tip seat 15 + neck 75 + flare 60 at 105 mm.
 * Neck 30 → head 46. Half-depth seat on Y.
 * Male is the upper timber. Female is the lower timber with the open pocket.
 */
export function koshikakeSolids(layout: AdaptedJointLayout): TimberSolid[] {
  const tMm = layout.resolvedParamsMm.thicknessMm ?? 105;
  const t = mm(tMm);
  const neck = mm(layout.resolvedParamsMm.neckWidthMm ?? scaleBook(30, layout));
  const head = mm(layout.resolvedParamsMm.headWidthMm ?? scaleBook(46, layout));
  const seat = mm(layout.resolvedParamsMm.seatDepthMm ?? layout.resolvedParamsMm.halfDepthMm ?? tMm / 2);
  const tip = mm(layout.resolvedParamsMm.tipMm ?? scaleBook(15, layout));
  const mid = mm(layout.resolvedParamsMm.midSegmentMm ?? scaleBook(75, layout));
  const flare = mm(layout.resolvedParamsMm.flareLengthMm ?? scaleBook(60, layout));
  const beam = beamStub(layout);
  const halfT = half(t);
  const yLow = -halfT;
  const yMid = yLow + seat;
  const yHigh = halfT;
  const neck0 = -half(neck);
  const neck1 = half(neck);
  const head0 = -half(head);
  const head1 = half(head);
  const x1 = tip;
  const x2 = tip + mid;
  const x3 = tip + mid + flare;

  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, yLow, -halfT], [0, yHigh, halfT], open);
        // Upper half over the tip seat; the gooseneck drops into the pocket below.
        addBox(b, [0, yMid, -halfT], [x1, yHigh, halfT], open);
        addBox(b, [x1, yMid, neck0], [x2, yHigh, neck1], open);
        addPrism(
          b,
          x2,
          x3,
          sectionAtX(x2, [
            [yMid, neck0],
            [yMid, neck1],
            [yHigh, neck1],
            [yHigh, neck0],
          ]),
          sectionAtX(x3, [
            [yMid, head0],
            [yMid, head1],
            [yHigh, head1],
            [yHigh, head0],
          ]),
          open,
        );
      },
    },
    {
      timber: 1,
      labelAt: [beam + x3 + 0.2, 0, 0],
      draw: (b: MeshBuffers, open: Vec3) => {
        // Lower seat under the whole tongue, with the pocket walls open on top.
        addBox(b, [0, yLow, -halfT], [x3, yMid, halfT], open);
        addBox(b, [x1, yMid, -halfT], [x2, yHigh, neck0], open);
        addBox(b, [x1, yMid, neck1], [x2, yHigh, halfT], open);
        addPrism(
          b,
          x2,
          x3,
          cheekSection(x2, yMid, yHigh, -halfT, neck0),
          cheekSection(x3, yMid, yHigh, -halfT, head0),
          open,
        );
        addPrism(
          b,
          x2,
          x3,
          cheekSection(x2, yMid, yHigh, halfT, neck1),
          cheekSection(x3, yMid, yHigh, halfT, head1),
          open,
        );
        addBox(b, [x3, yLow, -halfT], [beam + x3, yHigh, halfT], open);
      },
    },
  ];
}
