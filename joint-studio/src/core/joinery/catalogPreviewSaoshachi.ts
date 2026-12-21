/**
 * Saoshachi tsugi catalog solids — lestrrat keyed scarf.
 * Straight tongue of size/5, matching socket, two stub tenons, angled stopper keys.
 * Viewer Y is up. The shoulders meet; the tongue leaves along the beam after the keys.
 * Ratios from woodstruct/third_party/lestrrat-joints/saoshachi-tsugi.scad.
 */

import {
  addBox,
  mm,
  pushQuad,
  type MeshBuffers,
  type Vec3,
} from "./catalogPreviewMesh.js";
import type { TimberSolid } from "./catalogPreviewSolids.js";
import type { AdaptedJointLayout } from "./types.js";

function half(v: number): number {
  return v / 2;
}

export interface SaoshachiDims {
  sizeMm: number;
  size: number;
  halfS: number;
  leeway: number;
  tongue: number;
  tongueHalf: number;
  z0: number;
  z1: number;
  overlap: number;
  notch: number;
  beam: number;
  angle: number;
  keyThick: number;
  keyAlong: number;
  keyYs: [number, number];
  socketHalf: number;
  femaleEnd: number;
}

export function saoshachiDims(layout: AdaptedJointLayout): SaoshachiDims {
  const sizeMm = layout.resolvedParamsMm.sizeMm ?? 60;
  const size = mm(sizeMm);
  const leewayMm = layout.resolvedParamsMm.leewayMm ?? Math.max(0.1, sizeMm * 0.025);
  const leeway = mm(leewayMm);
  const tongue = mm(layout.resolvedParamsMm.tongueWidthMm ?? sizeMm / 5);
  const halfS = half(size);
  const overlap = mm(layout.resolvedParamsMm.overlapMm ?? sizeMm * 2);
  const z0 = -halfS + size / 3;
  const z1 = z0 + mm(layout.resolvedParamsMm.tongueHeightMm ?? (sizeMm * 2) / 3);
  const beam = mm(Math.max(sizeMm * 1.5, 120));
  const angle = Math.atan((1 + leewayMm) / (sizeMm / 5 + leewayMm));
  const keyThick = mm(Math.max(1 + leewayMm, sizeMm / 20));
  const keyAlong = tongue + leeway;
  const keyYs: [number, number] = [
    mm(sizeMm / 5),
    mm(sizeMm / 5 + Math.cos(angle) * (sizeMm / 5) + leewayMm),
  ];
  return {
    sizeMm,
    size,
    halfS,
    leeway,
    tongue,
    tongueHalf: half(tongue),
    z0,
    z1,
    overlap,
    notch: size / 10,
    beam,
    angle,
    keyThick,
    keyAlong,
    keyYs,
    socketHalf: half(tongue + leeway),
    femaleEnd: beam + overlap,
  };
}

function addYawBox(
  b: MeshBuffers,
  cx: number,
  cy: number,
  cz: number,
  hx: number,
  hy: number,
  hz: number,
  yaw: number,
  open: Vec3,
): void {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  const p = (sx: number, sy: number, sz: number): Vec3 => {
    const x = sx * hx;
    const y = sy * hy;
    return [cx + x * c - y * s + open[0], cy + x * s + y * c + open[1], cz + sz * hz + open[2]];
  };
  const end = b.endColor;
  const body = b.bodyColor;
  pushQuad(b, [p(1, -1, -1), p(1, 1, -1), p(1, 1, 1), p(1, -1, 1)], end);
  pushQuad(b, [p(-1, -1, 1), p(-1, 1, 1), p(-1, 1, -1), p(-1, -1, -1)], end);
  pushQuad(b, [p(-1, 1, -1), p(-1, 1, 1), p(1, 1, 1), p(1, 1, -1)], body);
  pushQuad(b, [p(-1, -1, 1), p(-1, -1, -1), p(1, -1, -1), p(1, -1, 1)], body);
  pushQuad(b, [p(-1, -1, 1), p(1, -1, 1), p(1, 1, 1), p(-1, 1, 1)], body);
  pushQuad(b, [p(-1, 1, -1), p(1, 1, -1), p(1, -1, -1), p(-1, -1, -1)], body);
}

function keySpanY(d: SaoshachiDims): number {
  return half(d.keyAlong * Math.cos(d.angle) + d.keyThick * Math.sin(d.angle)) + d.leeway;
}

function keySpanX(d: SaoshachiDims): number {
  return half(d.keyThick * Math.cos(d.angle) + d.keyAlong * Math.sin(d.angle)) + d.leeway;
}

function drawSplitY(
  b: MeshBuffers,
  y0: number,
  y1: number,
  gaps: Array<[number, number]>,
  draw: (a: number, c: number) => void,
): void {
  const cuts = gaps
    .map(([a, c]) => [Math.max(a, y0), Math.min(c, y1)] as [number, number])
    .filter(([a, c]) => c > a + 1e-5)
    .sort((p, q) => p[0] - q[0]);
  let cursor = y0;
  for (const [a, c] of cuts) {
    if (a > cursor + 1e-5) draw(cursor, a);
    cursor = Math.max(cursor, c);
  }
  if (y1 > cursor + 1e-5) draw(cursor, y1);
}

function keyGaps(d: SaoshachiDims): Array<[number, number]> {
  const span = keySpanY(d);
  return d.keyYs.map((y) => [y - span, y + span]);
}

function drawMale(b: MeshBuffers, d: SaoshachiDims, open: Vec3): void {
  const { halfS, z0, z1, notch, beam, tongueHalf } = d;
  addBox(b, [-halfS, -beam, -halfS], [halfS, -notch, halfS], open);
  // Meeting band: two stub mortises beside the tongue root.
  const notchA0 = -halfS + d.size / 5;
  const notchA1 = -halfS + (d.size * 2) / 5;
  const notchB0 = -halfS + (d.size * 3) / 5;
  const notchB1 = -halfS + (d.size * 4) / 5;
  addBox(b, [-halfS, -notch, -halfS], [notchA0, 0, halfS], open);
  addBox(b, [notchB1, -notch, -halfS], [halfS, 0, halfS], open);
  addBox(b, [notchA1, -notch, -halfS], [notchB0, 0, halfS], open);
  for (const [x0, x1] of [
    [notchA0, notchA1],
    [notchB0, notchB1],
  ] as const) {
    addBox(b, [x0, -notch, -halfS], [x1, 0, z0], open);
    if (z1 < halfS - 1e-5) addBox(b, [x0, -notch, z1], [x1, 0, halfS], open);
  }
  drawSplitY(b, 0, d.overlap, keyGaps(d), (a, c) => {
    addBox(b, [-tongueHalf, a, z0], [tongueHalf, c, z1], open);
  });
  // Key seats through the tongue: wood remains beside each thin slot.
  const slotX = keySpanX(d);
  for (const [a, c] of keyGaps(d)) {
    const y0 = Math.max(0, a);
    const y1 = Math.min(d.overlap, c);
    if (y1 <= y0 + 1e-5) continue;
    if (slotX < tongueHalf - 1e-5) {
      addBox(b, [-tongueHalf, y0, z0], [-slotX, y1, z1], open);
      addBox(b, [slotX, y0, z0], [tongueHalf, y1, z1], open);
    }
  }
}

function drawFemale(b: MeshBuffers, d: SaoshachiDims, open: Vec3): void {
  const { halfS, z0, z1, overlap, femaleEnd, socketHalf, notch, leeway } = d;
  const gaps = keyGaps(d);
  // Outer cheeks, with key slots through the socket band.
  drawSplitY(b, 0, overlap, gaps, (a, c) => {
    addBox(b, [-halfS, a, -halfS], [-socketHalf, c, halfS], open);
    addBox(b, [socketHalf, a, -halfS], [halfS, c, halfS], open);
  });
  for (const [a, c] of gaps) {
    const y0 = Math.max(0, a);
    const y1 = Math.min(overlap, c);
    if (y1 <= y0 + 1e-5) continue;
    addBox(b, [-halfS, y0, -halfS], [-socketHalf, y1, z0], open);
    addBox(b, [socketHalf, y0, -halfS], [halfS, y1, z0], open);
    const cheekBite = socketHalf + d.keyThick;
    if (cheekBite < halfS - 1e-5) {
      addBox(b, [-halfS, y0, z0], [-cheekBite, y1, z1], open);
      addBox(b, [cheekBite, y0, z0], [halfS, y1, z1], open);
    }
    if (z1 < halfS - 1e-5) {
      addBox(b, [-halfS, y0, z1], [-socketHalf, y1, halfS], open);
      addBox(b, [socketHalf, y0, z1], [halfS, y1, halfS], open);
    }
  }
  // Floor under the tongue and the wall past the tongue tip.
  addBox(b, [-socketHalf, 0, -halfS], [socketHalf, overlap + leeway, z0], open);
  addBox(b, [-halfS, overlap, -halfS], [halfS, femaleEnd, halfS], open);
  // Stub tenons that seat in the male mortises.
  const tenonD = Math.max(notch - leeway, notch * 0.6);
  const inset = leeway;
  addBox(
    b,
    [-halfS + d.size / 5 + inset, -tenonD, z0],
    [-halfS + (d.size * 2) / 5 - inset, 0, z1],
    open,
  );
  addBox(
    b,
    [-halfS + (d.size * 3) / 5 + inset, -tenonD, z0],
    [-halfS + (d.size * 4) / 5 - inset, 0, z1],
    open,
  );
}

export function saoshachiStopperSolids(layout: AdaptedJointLayout): TimberSolid[] {
  const d = saoshachiDims(layout);
  return [0, 1].map((i) => {
    const y = d.keyYs[i]!;
    const yaw = i === 0 ? d.angle : -d.angle;
    const timber = 2 + i;
    return {
      timber,
      labelAt: [i === 0 ? -d.halfS - 0.2 : d.halfS + 0.2, y, 0] as Vec3,
      draw: (b, open) => {
        addYawBox(
          b,
          0,
          y,
          (d.z0 + d.z1) / 2,
          d.socketHalf + d.keyThick,
          half(d.keyAlong),
          half(d.z1 - d.z0),
          yaw,
          open,
        );
      },
    };
  });
}

export function saoshachiSolids(layout: AdaptedJointLayout): TimberSolid[] {
  const d = saoshachiDims(layout);
  return [
    {
      timber: 0,
      labelAt: [0, -d.beam - 0.3, 0],
      draw: (b, open) => drawMale(b, d, open),
    },
    {
      timber: 1,
      labelAt: [0, d.femaleEnd + 0.3, 0],
      draw: (b, open) => drawFemale(b, d, open),
    },
    ...saoshachiStopperSolids(layout),
  ];
}
