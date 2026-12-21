/**
 * European shop solids for the catalog preview.
 * Both pieces share one centreline. Cuts follow the shop rule in millimetres.
 */

import { biscuitCentersMm, lamelloBiscuitFor } from "../structure/sheetJoint.js";
import {
  addBox,
  addPrism,
  mm,
  sectionAtX,
  type MeshBuffers,
  type Vec3,
} from "./catalogPreviewMesh.js";
import type { TimberSolid } from "./catalogPreviewSolids.js";
import { DOWEL_DIAMETER_MM, dowelGridMm } from "./european/dowelLayout.js";
import type { AdaptedJointLayout, StockFaceId } from "./types.js";

function half(v: number): number {
  return v / 2;
}

function faceSize(
  layout: AdaptedJointLayout,
  role: string,
  face: StockFaceId,
): [number, number] | null {
  const piece = layout.pieces.find((p) => p.role === role);
  return piece?.faces.find((f) => f.face === face)?.sizeMm ?? null;
}

/** Member section and tenon sizes. Japanese layouts store the full section in sizeMm. */
export function mortiseDims(layout: AdaptedJointLayout): {
  memberWidthMm: number;
  memberThicknessMm: number;
  tenonThicknessMm: number;
  tenonLengthMm: number;
  tenonWidthMm: number;
  receivingWidthMm: number;
} {
  const p = layout.resolvedParamsMm;
  const maleEnd = faceSize(layout, "male", "end-a");
  const memberWidthMm = p.memberWidthMm ?? maleEnd?.[0] ?? p.sizeMm ?? p.widthMm ?? 60;
  const memberThicknessMm =
    p.memberThicknessMm ?? maleEnd?.[1] ?? p.sizeMm ?? memberWidthMm;
  let tenonThicknessMm = p.tenonThicknessMm;
  if (tenonThicknessMm == null) {
    const stored = p.thicknessMm;
    const fullSection =
      p.sizeMm != null && (stored == null || Math.abs(stored - p.sizeMm) < 0.5);
    if (fullSection || stored == null || stored >= memberThicknessMm * 0.7) {
      tenonThicknessMm = memberThicknessMm / 3;
    } else {
      tenonThicknessMm = stored;
    }
  }
  const receivingWidthMm = p.receivingWidthMm ?? memberWidthMm;
  const tenonLengthMm = p.lengthMm ?? p.tenonLengthMm ?? (receivingWidthMm * 2) / 3;
  const tenonWidthMm = Math.min(memberWidthMm, p.tenonWidthMm ?? memberWidthMm);
  return {
    memberWidthMm,
    memberThicknessMm,
    tenonThicknessMm,
    tenonLengthMm,
    tenonWidthMm,
    receivingWidthMm,
  };
}

/**
 * Mortise and tenon: rail on X, post on Z.
 * Tenon thickness is one third of the rail. Length is two thirds of the receiving width.
 */
export function mortiseAndTenon(layout: AdaptedJointLayout): TimberSolid[] {
  const d = mortiseDims(layout);
  const W = mm(d.memberWidthMm);
  const T = mm(d.memberThicknessMm);
  const t = mm(d.tenonThicknessMm);
  const L = Math.min(mm(d.tenonLengthMm), mm(d.receivingWidthMm) - mm(2));
  const tw = mm(d.tenonWidthMm);
  const recv = mm(d.receivingWidthMm);
  const beam = mm(180);
  const face = -recv / 2;
  return [
    {
      timber: 0,
      labelAt: [face - beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [face - beam, -half(T), -half(W)], [face, half(T), half(W)], open);
        addBox(b, [face, -half(t), -half(tw)], [face + L, half(t), half(tw)], open);
      },
    },
    {
      timber: 1,
      labelAt: [0, half(T) + 0.35, 0],
      draw: (b, open) => {
        const x0 = -recv / 2;
        const x1 = recv / 2;
        const y0 = -half(T);
        const y1 = half(T);
        const z0 = -beam;
        const z1 = beam;
        const py0 = -half(t);
        const py1 = half(t);
        const pz0 = -half(tw);
        const pz1 = half(tw);
        const pocketEnd = Math.min(x1, x0 + L);
        addBox(b, [x0, y0, z0], [x1, y1, pz0], open);
        addBox(b, [x0, y0, pz1], [x1, y1, z1], open);
        addBox(b, [x0, y0, pz0], [x1, py0, pz1], open);
        addBox(b, [x0, py1, pz0], [x1, y1, pz1], open);
        if (pocketEnd < x1 - 1e-4) {
          addBox(b, [pocketEnd, py0, pz0], [x1, py1, pz1], open);
        }
      },
    },
  ];
}

/** Bridle: tongue and cheeks each one third, open slot on the end. */
export function bridle(layout: AdaptedJointLayout): TimberSolid[] {
  const maleEnd = faceSize(layout, "male", "end-a");
  const stockMm = layout.resolvedParamsMm.sizeMm ?? maleEnd?.[1] ?? 60;
  const widthMm = maleEnd?.[0] ?? stockMm;
  const tongueMm = layout.resolvedParamsMm.tongueMm ?? stockMm / 3;
  const depthMm = layout.resolvedParamsMm.depthMm ?? widthMm;
  const stock = mm(stockMm);
  const width = mm(widthMm);
  const tongue = mm(tongueMm);
  const depth = mm(depthMm);
  const beam = mm(140);
  const cheek = (stock - tongue) / 2;
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, -half(stock), -half(width)], [0, half(stock), half(width)], open);
        addBox(b, [0, -half(tongue), -half(width)], [depth, half(tongue), half(width)], open);
      },
    },
    {
      timber: 1,
      labelAt: [beam + depth + 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [0, -half(stock), -half(width)], [depth, -half(stock) + cheek, half(width)], open);
        addBox(b, [0, half(stock) - cheek, -half(width)], [depth, half(stock), half(width)], open);
        addBox(b, [depth, -half(stock), -half(width)], [beam + depth, half(stock), half(width)], open);
      },
    },
  ];
}

/**
 * Through dovetail, softwood 1:6.
 * The tail widens through the pin board. One tail and two half-pins share the board width.
 */
export function throughDovetail(layout: AdaptedJointLayout): TimberSolid[] {
  const maleEnd = faceSize(layout, "male", "end-a");
  const thicknessMm = layout.resolvedParamsMm.thicknessMm ?? maleEnd?.[1] ?? 60;
  const widthMm = maleEnd?.[0] ?? thicknessMm;
  const pinNarrowMm = layout.resolvedParamsMm.pinBaseMm ?? thicknessMm / 3;
  const runMm = layout.resolvedParamsMm.slopeRunMm ?? thicknessMm / 6;
  const t = mm(thicknessMm);
  const w = mm(widthMm);
  const run = mm(runMm);
  const depth = t;
  const beam = mm(140);
  const halfT = half(t);
  const halfW = half(w);
  let pinN = mm(pinNarrowMm);
  let pinWide = pinN + run;
  const minTail = Math.max(mm(12), w * 0.34);
  if (w - 2 * pinWide < minTail) {
    pinWide = Math.max(run + mm(6), (w - minTail) / 2);
    pinN = Math.max(mm(6), pinWide - run);
  }
  const tailNarrow = Math.max(mm(8), w - 2 * pinWide);
  const tailWide = Math.min(w - mm(4), tailNarrow + 2 * run);
  // Y is thickness, Z is width. Shoulder at x=0, outer face at x=depth.
  const tailAt = (x: number, span: number): Vec3[] =>
    sectionAtX(x, [
      [-halfT, -half(span)],
      [halfT, -half(span)],
      [halfT, half(span)],
      [-halfT, half(span)],
    ]);
  const leftPin = (x: number, pinW: number): Vec3[] =>
    sectionAtX(x, [
      [-halfT, -halfW],
      [halfT, -halfW],
      [halfT, -halfW + pinW],
      [-halfT, -halfW + pinW],
    ]);
  const rightPin = (x: number, pinW: number): Vec3[] =>
    sectionAtX(x, [
      [-halfT, halfW - pinW],
      [halfT, halfW - pinW],
      [halfT, halfW],
      [-halfT, halfW],
    ]);
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, -halfT, -halfW], [0, halfT, halfW], open);
        addPrism(b, 0, depth, tailAt(0, tailNarrow), tailAt(depth, tailWide), open);
      },
    },
    {
      timber: 1,
      labelAt: [beam + depth + 0.2, 0, 0],
      draw: (b, open) => {
        addPrism(b, 0, depth, leftPin(0, pinWide), leftPin(depth, pinN), open);
        addPrism(b, 0, depth, rightPin(0, pinWide), rightPin(depth, pinN), open);
        addBox(b, [depth, -halfT, -halfW], [beam + depth, halfT, halfW], open);
      },
    },
  ];
}

/** Faceted dowel along X. */
function addDowel(
  b: MeshBuffers,
  x0: number,
  x1: number,
  y: number,
  z: number,
  r: number,
  open: Vec3,
): void {
  const sides = 10;
  const ring = (x: number): Vec3[] =>
    Array.from({ length: sides }, (_, i) => {
      const a = (i / sides) * Math.PI * 2;
      return [x, y + Math.cos(a) * r, z + Math.sin(a) * r] as Vec3;
    });
  addPrism(b, x0, x1, ring(x0), ring(x1), open);
}

/** Board along X with square bores on the meeting face. */
function addBoardWithBores(
  b: MeshBuffers,
  x0: number,
  x1: number,
  y0: number,
  y1: number,
  z0: number,
  z1: number,
  bores: Array<{ y: number; z: number; r: number }>,
  open: Vec3,
): void {
  const ys = [y0, y1];
  const zs = [z0, z1];
  for (const hole of bores) {
    ys.push(hole.y - hole.r, hole.y + hole.r);
    zs.push(hole.z - hole.r, hole.z + hole.r);
  }
  const yCuts = [...new Set(ys.map((v) => Math.round(v * 1e6) / 1e6))].sort((a, c) => a - c);
  const zCuts = [...new Set(zs.map((v) => Math.round(v * 1e6) / 1e6))].sort((a, c) => a - c);
  for (let i = 0; i < yCuts.length - 1; i++) {
    for (let j = 0; j < zCuts.length - 1; j++) {
      const ya = yCuts[i]!;
      const yb = yCuts[i + 1]!;
      const za = zCuts[j]!;
      const zb = zCuts[j + 1]!;
      if (yb - ya < 1e-6 || zb - za < 1e-6) continue;
      const cy = (ya + yb) / 2;
      const cz = (za + zb) / 2;
      const inHole = bores.some(
        (hole) => Math.abs(cy - hole.y) < hole.r - 1e-4 && Math.abs(cz - hole.z) < hole.r - 1e-4,
      );
      if (inHole) continue;
      addBox(b, [x0, ya, za], [x1, yb, zb], open);
    }
  }
}

/**
 * Dowel joint. Count comes from the meeting face: Ø8, inset and pitch from the span.
 */
export function dowelJoint(layout: AdaptedJointLayout): TimberSolid[] {
  const maleEnd = faceSize(layout, "male", "end-a");
  const widthMm = maleEnd?.[0] ?? layout.resolvedParamsMm.sizeMm ?? 60;
  const thickMm = maleEnd?.[1] ?? widthMm;
  const diameterMm = layout.resolvedParamsMm.diameterMm ?? DOWEL_DIAMETER_MM;
  const grid = dowelGridMm(widthMm, thickMm, diameterMm);
  const width = mm(widthMm);
  const thick = mm(thickMm);
  const r = mm(diameterMm / 2);
  const embed = mm(diameterMm * 2.5);
  const beam = mm(120);
  const bores = grid.map((g) => ({
    y: mm(g.yMm) - half(thick),
    z: mm(g.zMm) - half(width),
    r: r + mm(0.3),
  }));
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, -half(thick), -half(width)], [0, half(thick), half(width)], open);
        for (const hole of bores) {
          addDowel(b, -mm(2), embed, hole.y, hole.z, r, open);
        }
      },
    },
    {
      timber: 1,
      labelAt: [beam + 0.2, 0, 0],
      draw: (b, open) => {
        addBoardWithBores(
          b,
          0,
          beam,
          -half(thick),
          half(thick),
          -half(width),
          half(width),
          bores,
          open,
        );
      },
    },
  ];
}

/**
 * Shoulder housing. Receiver housed one third of its thickness.
 * Arriving end is cut at the drawn angle so it seats in the housing.
 */
export function shoulderHousing(layout: AdaptedJointLayout): TimberSolid[] {
  const maleEnd = faceSize(layout, "male", "end-a");
  const thickMm = maleEnd?.[1] ?? layout.resolvedParamsMm.sizeMm ?? 60;
  const widthMm = maleEnd?.[0] ?? thickMm;
  const housingMm = layout.resolvedParamsMm.housingMm ?? thickMm / 3;
  const angleDeg = layout.resolvedParamsMm.angleDeg ?? 45;
  const t = mm(thickMm);
  const w = mm(widthMm);
  const housing = mm(housingMm);
  const beam = mm(150);
  const halfT = half(t);
  const halfW = half(w);
  const angle = (angleDeg * Math.PI) / 180;
  const run = Math.max(housing, housing / Math.max(0.2, Math.tan(angle)));
  const seat = halfT - housing;
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [-beam, -halfT, -halfW], [-halfW - run, halfT, halfW], open);
        // Arriving end cut at the drawn angle, then the shoulder that seats in the housing.
        addPrism(
          b,
          -halfW - run,
          -halfW,
          sectionAtX(-halfW - run, [
            [-halfW, -halfT],
            [halfW, -halfT],
            [halfW, halfT],
            [-halfW, halfT],
          ]),
          sectionAtX(-halfW, [
            [-halfW, seat],
            [halfW, seat],
            [halfW, halfT],
            [-halfW, halfT],
          ]),
          open,
        );
        addBox(b, [-halfW, seat, -halfW], [halfW, halfT, halfW], open);
      },
    },
    {
      timber: 1,
      labelAt: [0, halfT + 0.35, 0],
      draw: (b, open) => {
        // Receiver along Z. Housing is a notch in the top, one third deep.
        const z0 = -beam;
        const z1 = beam;
        addBox(b, [-halfW, -halfT, z0], [halfW, seat, z1], open);
        addBox(b, [-halfW, seat, z0], [halfW, halfT, -halfW], open);
        addBox(b, [-halfW, seat, halfW], [halfW, halfT, z1], open);
      },
    },
  ];
}

/** Lamello biscuit. Size from the board; count from the shared edge. */
export function lamelloBiscuit(layout: AdaptedJointLayout): TimberSolid[] {
  const p = layout.resolvedParamsMm;
  const thickMm = p.boardMm ?? 60;
  const edgeMm = p.edgeMm ?? 400;
  const biscuit =
    lamelloBiscuitFor(thickMm, edgeMm) ??
    lamelloBiscuitFor(thickMm, Math.max(edgeMm, 56));
  const size = biscuit ?? {
    size: "0" as const,
    lengthMm: 47,
    widthMm: 15,
    thicknessMm: 4,
    depthMm: 8,
    minBoardMm: 9,
  };
  const centers = biscuitCentersMm(edgeMm, size);
  const thick = mm(thickMm);
  const edge = mm(edgeMm);
  const slot = mm(size.thicknessMm);
  const depth = mm(size.depthMm);
  const halfLen = mm(size.lengthMm / 2);
  const beam = mm(Math.max(40, thickMm));
  const halfT = half(thick);
  const halfSlot = half(slot);
  return [
    {
      timber: 0,
      labelAt: [-beam - 0.2, 0, 0],
      draw: (b, open) => {
        // Board along the edge (Z). Slot band is the biscuit thickness.
        addBox(b, [-beam, -halfT, -half(edge)], [0, -halfSlot, half(edge)], open);
        addBox(b, [-beam, halfSlot, -half(edge)], [0, halfT, half(edge)], open);
        // Middle band, solid between slots.
        let cursor = -half(edge);
        for (const c of centers) {
          const z = mm(c) - half(edge);
          addBox(b, [-beam, -halfSlot, cursor], [0, halfSlot, z - halfLen], open);
          addBox(b, [-beam, -halfSlot, z - halfLen], [-depth, halfSlot, z + halfLen], open);
          cursor = z + halfLen;
        }
        addBox(b, [-beam, -halfSlot, cursor], [0, halfSlot, half(edge)], open);
      },
    },
    {
      timber: 1,
      labelAt: [beam + 0.2, 0, 0],
      draw: (b, open) => {
        addBox(b, [0, -halfT, -half(edge)], [beam, -halfSlot, half(edge)], open);
        addBox(b, [0, halfSlot, -half(edge)], [beam, halfT, half(edge)], open);
        let cursor = -half(edge);
        for (const c of centers) {
          const z = mm(c) - half(edge);
          addBox(b, [0, -halfSlot, cursor], [beam, halfSlot, z - halfLen], open);
          addBox(b, [depth, -halfSlot, z - halfLen], [beam, halfSlot, z + halfLen], open);
          cursor = z + halfLen;
        }
        addBox(b, [0, -halfSlot, cursor], [beam, halfSlot, half(edge)], open);
      },
    },
    {
      timber: 2,
      labelAt: [0, halfT + 0.25, 0],
      draw: (b, open) => {
        for (const c of centers) {
          const z = mm(c) - half(edge);
          addBox(
            b,
            [-depth, -halfSlot + mm(0.2), z - halfLen + mm(1)],
            [depth, halfSlot - mm(0.2), z + halfLen - mm(1)],
            open,
          );
        }
      },
    },
  ];
}
