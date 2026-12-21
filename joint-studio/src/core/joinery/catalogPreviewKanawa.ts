/**
 * Kanawa tsugi catalog solids — Sumiyoshi SPLICE 04.
 * Mortised rabbeted oblique splice: two timbers end-to-end, 1:20 scarf,
 * half-depth lap, end rabbets, stub necks, one centre draw-pin mortise.
 * Viewer Y is up. Ratios from woodstruct/references/joints/jp-kanawa-tsugi.md.
 */

import {
  addBox,
  addPrism,
  mm,
  scarfBandSection,
  type MeshBuffers,
  type Vec3,
} from "./catalogPreviewMesh.js";
import type { AdaptedJointLayout } from "./types.js";

export interface KanawaTimberSolid {
  timber: number;
  draw: (b: MeshBuffers, open: Vec3) => void;
  labelAt: Vec3;
}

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

/** Lower meeting face: 1:20 fall across the inner scarf. */
function lowerFaceY(
  x: number,
  rabbet: number,
  splice: number,
  yMid: number,
  rise: number,
): number {
  const run = Math.max(splice - 2 * rabbet, 1e-6);
  const t = Math.min(1, Math.max(0, (x - rabbet) / run));
  return yMid + rise / 2 - t * rise;
}

function drawSlopedBand(
  b: MeshBuffers,
  x0: number,
  x1: number,
  z0: number,
  z1: number,
  y0a: number,
  y1a: number,
  y0b: number,
  y1b: number,
  open: Vec3,
): void {
  if (x1 - x0 < 1e-5 || z1 - z0 < 1e-5) return;
  if (Math.abs(y1a - y0a) < 1e-5 && Math.abs(y1b - y0b) < 1e-5) return;
  addPrism(
    b,
    x0,
    x1,
    scarfBandSection(x0, z0, z1, y0a, y1a),
    scarfBandSection(x1, z0, z1, y0b, y1b),
    open,
  );
}

/**
 * Lower lap along the splice, with a rectangular pin mortise through the lap.
 * Cheeks stay; the pin volume is left empty.
 */
function drawLowerLap(
  b: MeshBuffers,
  x0: number,
  x1: number,
  halfW: number,
  yLow: number,
  face0: number,
  face1: number,
  pinX: number,
  pinHalf: number,
  open: Vec3,
): void {
  const pin0 = pinX - pinHalf;
  const pin1 = pinX + pinHalf;
  const lerp = (x: number) => face0 + ((face1 - face0) * (x - x0)) / Math.max(x1 - x0, 1e-6);
  const drawFull = (a: number, c: number) => {
    drawSlopedBand(b, a, c, -halfW, halfW, yLow, lerp(a), yLow, lerp(c), open);
  };
  if (pin0 > x0 + 1e-4) drawFull(x0, Math.min(pin0, x1));
  if (pin1 < x1 - 1e-4) drawFull(Math.max(pin1, x0), x1);
  const p0 = Math.max(pin0, x0);
  const p1 = Math.min(pin1, x1);
  if (p1 - p0 > 1e-4) {
    drawSlopedBand(b, p0, p1, -halfW, -pinHalf, yLow, lerp(p0), yLow, lerp(p1), open);
    drawSlopedBand(b, p0, p1, pinHalf, halfW, yLow, lerp(p0), yLow, lerp(p1), open);
  }
}

function drawUpperLap(
  b: MeshBuffers,
  x0: number,
  x1: number,
  halfW: number,
  yHigh: number,
  face0: number,
  face1: number,
  pinX: number,
  pinHalf: number,
  open: Vec3,
): void {
  const pin0 = pinX - pinHalf;
  const pin1 = pinX + pinHalf;
  const lerp = (x: number) => face0 + ((face1 - face0) * (x - x0)) / Math.max(x1 - x0, 1e-6);
  const drawFull = (a: number, c: number) => {
    drawSlopedBand(b, a, c, -halfW, halfW, lerp(a), yHigh, lerp(c), yHigh, open);
  };
  if (pin0 > x0 + 1e-4) drawFull(x0, Math.min(pin0, x1));
  if (pin1 < x1 - 1e-4) drawFull(Math.max(pin1, x0), x1);
  const p0 = Math.max(pin0, x0);
  const p1 = Math.min(pin1, x1);
  if (p1 - p0 > 1e-4) {
    drawSlopedBand(b, p0, p1, -halfW, -pinHalf, lerp(p0), yHigh, lerp(p1), yHigh, open);
    drawSlopedBand(b, p0, p1, pinHalf, halfW, lerp(p0), yHigh, lerp(p1), yHigh, open);
  }
}

export function kanawaTsugiSolids(layout: AdaptedJointLayout): KanawaTimberSolid[] {
  const tMm = layout.resolvedParamsMm.thicknessMm ?? 105;
  const t = mm(tMm);
  const splice = mm(layout.resolvedParamsMm.spliceLengthMm ?? scaleBook(356, layout));
  const rabbet = mm(layout.resolvedParamsMm.rabbetMm ?? scaleBook(15, layout));
  const pin = mm(layout.resolvedParamsMm.drawPinDiameterMm ?? scaleBook(15, layout));
  const rise = mm(layout.resolvedParamsMm.slopeRiseMm ?? scaleBook(17.8, layout));
  const neck = Math.min(t, mm(layout.resolvedParamsMm.neckWidthMm ?? scaleBook(30, layout)));
  const halfD = mm(layout.resolvedParamsMm.halfDepthMm ?? tMm / 2);
  const beam = beamStub(layout);
  const halfT = half(t);
  const yLow = -halfT;
  const yHigh = halfT;
  const yMid = yLow + halfD;
  const pinX = splice / 2;
  const pinHalf = half(pin);
  const neckHalf = half(neck);
  const scarf0 = rabbet;
  const scarf1 = splice - rabbet;
  const face0 = lowerFaceY(scarf0, rabbet, splice, yMid, rise);
  const face1 = lowerFaceY(scarf1, rabbet, splice, yMid, rise);
  const stubRise = Math.min(rabbet, yHigh - face0 - mm(1));
  const stubDrop = Math.min(rabbet, face1 - yLow - mm(1));

  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        // Left beam, upper wood of the splice.
        addBox(b, [-beam, yLow, -halfT], [0, yHigh, halfT], open);
        // Start rabbet: upper wood over the lower stub, with a neck mortise.
        addBox(b, [0, face0, -halfT], [rabbet, yHigh, -neckHalf], open);
        addBox(b, [0, face0, neckHalf], [rabbet, yHigh, halfT], open);
        addBox(b, [0, face0 + stubRise, -neckHalf], [rabbet, yHigh, neckHalf], open);
        drawUpperLap(b, scarf0, scarf1, halfT, yHigh, face0, face1, pinX, pinHalf, open);
        // Far rabbet and stub neck that enters the lower mortise.
        addBox(b, [scarf1, face1, -halfT], [splice, yHigh, halfT], open);
        addBox(b, [scarf1, face1 - stubDrop, -neckHalf], [splice, face1, neckHalf], open);
      },
    },
    {
      timber: 1,
      labelAt: [beam + splice + 0.2, 0, 0],
      draw: (b, open) => {
        // Right beam, lower wood of the splice.
        addBox(b, [splice, yLow, -halfT], [beam + splice, yHigh, halfT], open);
        // Tip cheeks rise to the upper lip; the neck enters the upper mortise.
        addBox(b, [0, yLow, -halfT], [rabbet, face0, halfT], open);
        addBox(b, [0, face0, -neckHalf], [rabbet, face0 + stubRise, neckHalf], open);
        drawLowerLap(b, scarf0, scarf1, halfT, yLow, face0, face1, pinX, pinHalf, open);
        // Far rabbet: lower wood under the upper stub, with a neck mortise.
        addBox(b, [scarf1, yLow, -halfT], [splice, face1, -neckHalf], open);
        addBox(b, [scarf1, yLow, neckHalf], [splice, face1, halfT], open);
        addBox(b, [scarf1, yLow, -neckHalf], [splice, face1 - stubDrop, neckHalf], open);
      },
    },
  ];
}
