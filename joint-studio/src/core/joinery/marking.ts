import type { DimensionLabel, FaceMarkingLayout, MarkingPrimitive, StockFaceId } from "./types.js";
import { roundMm } from "./stock.js";

export function faceLayout(
  face: StockFaceId,
  sizeMm: [number, number],
  marks: MarkingPrimitive[],
  dimensions: DimensionLabel[],
): FaceMarkingLayout {
  return {
    face,
    sizeMm: [roundMm(sizeMm[0]), roundMm(sizeMm[1])],
    marks,
    dimensions: dimensions.map((d) => ({ ...d, valueMm: roundMm(d.valueMm) })),
  };
}

export function rect(
  x: number,
  y: number,
  w: number,
  h: number,
  opts?: { depthMm?: number; label?: string },
): MarkingPrimitive {
  return {
    kind: "rect",
    points: [
      [roundMm(x), roundMm(y)],
      [roundMm(x + w), roundMm(y + h)],
    ],
    depthMm: opts?.depthMm !== undefined ? roundMm(opts.depthMm) : undefined,
    label: opts?.label,
  };
}

export function dim(name: string, valueMm: number): DimensionLabel {
  return { name, valueMm: roundMm(valueMm) };
}
