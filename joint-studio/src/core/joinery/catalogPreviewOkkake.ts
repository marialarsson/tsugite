/**
 * Okkake daisen tsugi catalog solids — Sumiyoshi SPLICE 03.
 * Rabbeted oblique scarf: two identical timbers end to end, 1:20 meeting face,
 * half-depth lap, end rabbets, centre hook, two draw-pin mortises.
 * Viewer Y is up. Ratios from woodstruct/references/joints/jp-okkake-daisen-tsugi.md.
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

export interface OkkakeTimberSolid {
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

function clampMm(value: number, max: number): number {
  return Math.min(Math.max(value, 0), max);
}

/** Lower meeting face: 1:20 fall across the inner scarf, then the centre hook. */
function meetingFaceY(
  x: number,
  rabbet: number,
  splice: number,
  yMid: number,
  rise: number,
  hook: number,
): number {
  const run = Math.max(splice - 2 * rabbet, 1e-6);
  const t = Math.min(1, Math.max(0, (x - rabbet) / run));
  const base = yMid + rise / 2 - t * rise;
  return x + 1e-9 < splice / 2 ? base : base + hook;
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

function drawLap(
  b: MeshBuffers,
  x0: number,
  x1: number,
  halfW: number,
  yOuter: number,
  face0: number,
  face1: number,
  pins: number[],
  pinHalf: number,
  upper: boolean,
  open: Vec3,
): void {
  if (x1 - x0 < 1e-5) return;
  const lerp = (x: number) => face0 + ((face1 - face0) * (x - x0)) / Math.max(x1 - x0, 1e-6);
  const drawFull = (a: number, c: number) => {
    if (upper) drawSlopedBand(b, a, c, -halfW, halfW, lerp(a), yOuter, lerp(c), yOuter, open);
    else drawSlopedBand(b, a, c, -halfW, halfW, yOuter, lerp(a), yOuter, lerp(c), open);
  };
  const cuts = pins
    .map((px) => [px - pinHalf, px + pinHalf] as const)
    .filter(([a, c]) => c > x0 + 1e-4 && a < x1 - 1e-4)
    .sort((p, q) => p[0] - q[0]);
  let cursor = x0;
  for (const [raw0, raw1] of cuts) {
    const p0 = Math.max(raw0, x0);
    const p1 = Math.min(raw1, x1);
    if (p0 > cursor + 1e-4) drawFull(cursor, p0);
    if (p1 - p0 > 1e-4) {
      if (upper) {
        drawSlopedBand(b, p0, p1, -halfW, -pinHalf, lerp(p0), yOuter, lerp(p1), yOuter, open);
        drawSlopedBand(b, p0, p1, pinHalf, halfW, lerp(p0), yOuter, lerp(p1), yOuter, open);
      } else {
        drawSlopedBand(b, p0, p1, -halfW, -pinHalf, yOuter, lerp(p0), yOuter, lerp(p1), open);
        drawSlopedBand(b, p0, p1, pinHalf, halfW, yOuter, lerp(p0), yOuter, lerp(p1), open);
      }
    }
    cursor = Math.max(cursor, p1);
  }
  if (x1 > cursor + 1e-4) drawFull(cursor, x1);
}

export function okkakeDaisenSolids(
  layout: AdaptedJointLayout,
  opts?: { singleCentrePin?: boolean },
): OkkakeTimberSolid[] {
  const tMm = layout.resolvedParamsMm.thicknessMm ?? 105;
  const t = mm(tMm);
  const spliceMm = layout.resolvedParamsMm.spliceLengthMm ?? scaleBook(356, layout);
  const splice = mm(spliceMm);
  const quarter = mm(layout.resolvedParamsMm.quarterMm ?? spliceMm / 4);
  const rabbet = mm(clampMm(layout.resolvedParamsMm.rabbetMm ?? scaleBook(15, layout), tMm / 3));
  const pin = mm(clampMm(layout.resolvedParamsMm.drawPinDiameterMm ?? scaleBook(15, layout), tMm / 3));
  const rise = mm(clampMm(layout.resolvedParamsMm.slopeRiseMm ?? scaleBook(17.8, layout), tMm / 2));
  const halfD = mm(clampMm(layout.resolvedParamsMm.halfDepthMm ?? tMm / 2, tMm / 2));
  const neck = mm(clampMm(layout.resolvedParamsMm.neckWidthMm ?? scaleBook(30, layout), tMm));
  const hookMm = layout.resolvedParamsMm.midStepMm;
  const hook = mm(
    hookMm == null ? 0 : clampMm(hookMm, Math.max(0, tMm / 2 - (layout.resolvedParamsMm.rabbetMm ?? 15))),
  );
  const beam = beamStub(layout);
  const halfT = half(t);
  const yLow = -halfT;
  const yHigh = halfT;
  const yMid = yLow + halfD;
  const pinHalf = half(pin);
  const neckHalf = half(neck);
  const scarf0 = rabbet;
  const scarf1 = splice - rabbet;
  const mid = splice / 2;
  const pins = opts?.singleCentrePin ? [mid] : [quarter / 2, splice - quarter / 2];
  const face = (x: number) => meetingFaceY(x, rabbet, splice, yMid, rise, hook);
  const face0 = face(scarf0);
  const faceMidL = face(mid - 1e-6);
  const faceMidR = face(mid + 1e-6);
  const face1 = face(scarf1);
  const stubRise = Math.min(rabbet, Math.max(0, yHigh - face0 - mm(1)));
  const stubDrop = Math.min(rabbet, Math.max(0, face1 - yLow - mm(1)));

  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, yLow, -halfT], [0, yHigh, halfT], open);
        addBox(b, [0, face0, -halfT], [rabbet, yHigh, -neckHalf], open);
        addBox(b, [0, face0, neckHalf], [rabbet, yHigh, halfT], open);
        addBox(b, [0, face0 + stubRise, -neckHalf], [rabbet, yHigh, neckHalf], open);
        drawLap(b, scarf0, mid, halfT, yHigh, face0, faceMidL, pins, pinHalf, true, open);
        drawLap(b, mid, scarf1, halfT, yHigh, faceMidR, face1, pins, pinHalf, true, open);
        addBox(b, [scarf1, face1, -halfT], [splice, yHigh, halfT], open);
        addBox(b, [scarf1, face1 - stubDrop, -neckHalf], [splice, face1, neckHalf], open);
      },
    },
    {
      timber: 1,
      labelAt: [beam + splice + 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [splice, yLow, -halfT], [beam + splice, yHigh, halfT], open);
        // Tip cheeks rise to the upper lip. A 15 mm stub leaves a hole through the rabbet.
        addBox(b, [0, yLow, -halfT], [rabbet, face0, halfT], open);
        addBox(b, [0, face0, -neckHalf], [rabbet, face0 + stubRise, neckHalf], open);
        drawLap(b, scarf0, mid, halfT, yLow, face0, faceMidL, pins, pinHalf, false, open);
        drawLap(b, mid, scarf1, halfT, yLow, faceMidR, face1, pins, pinHalf, false, open);
        addBox(b, [scarf1, yLow, -halfT], [splice, face1, -neckHalf], open);
        addBox(b, [scarf1, yLow, neckHalf], [splice, face1, halfT], open);
        addBox(b, [scarf1, yLow, -neckHalf], [splice, face1 - stubDrop, neckHalf], open);
      },
    },
  ];
}
