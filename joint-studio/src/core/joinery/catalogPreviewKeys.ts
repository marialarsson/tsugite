/**
 * Loose keys, draw pins, and biscuits for catalog previews.
 * These pieces seat last, so the assembly path moves them on their own step.
 */

import { addBox, mm, type MeshBuffers, type Vec3 } from "./catalogPreviewMesh.js";
import type { AdaptedJointLayout } from "./types.js";

export { saoshachiStopperSolids } from "./catalogPreviewSaoshachi.js";

interface KeySolid {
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

/** Square draw pin through a Y-up splice, centred on the meeting. */
export function scarfDrawPinSolids(
  layout: AdaptedJointLayout,
  pinXsMm: number[],
  timberStart: number,
): KeySolid[] {
  const tMm = layout.resolvedParamsMm.thicknessMm ?? 105;
  const t = mm(tMm);
  const splice = mm(layout.resolvedParamsMm.spliceLengthMm ?? scaleBook(356, layout));
  const pin = mm(layout.resolvedParamsMm.drawPinDiameterMm ?? scaleBook(15, layout));
  const dx = -splice / 2;
  const halfT = half(t);
  const pinHalf = half(pin);
  return pinXsMm.map((pinXMm, i) => {
    const x = mm(pinXMm) + dx;
    return {
      timber: timberStart + i,
      labelAt: [x, halfT + 0.25, 0] as Vec3,
      draw: (b: MeshBuffers, open: Vec3) => {
        addBox(b, [x - pinHalf, -halfT, -pinHalf], [x + pinHalf, halfT, pinHalf], open);
      },
    };
  });
}

export function okkakePinXsMm(layout: AdaptedJointLayout, singleCentrePin: boolean): number[] {
  const splice = layout.resolvedParamsMm.spliceLengthMm ?? scaleBook(356, layout);
  if (singleCentrePin) return [splice / 2];
  const quarter = layout.resolvedParamsMm.quarterMm ?? splice / 4;
  return [quarter / 2, splice - quarter / 2];
}

export function kanawaPinXsMm(layout: AdaptedJointLayout): number[] {
  const splice = layout.resolvedParamsMm.spliceLengthMm ?? scaleBook(356, layout);
  return [splice / 2];
}

