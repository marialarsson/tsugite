/**
 * How flat furniture sheets meet end to face.
 * Tenon and groove keeps a tenon on the stopping blank.
 * A biscuit is a slot in each finished edge, so that tenon length is not bought.
 *
 * Sizes are Lamello original wood biscuits (Lamello System brochure).
 * Cutting depths are the Zeta P2 operating instructions: 12.3, 10, and 8 mm.
 */

export type SheetJointMethod = "tenon-groove" | "biscuit";

export interface LamelloBiscuit {
  size: "20" | "10" | "0";
  /** Along the edge, millimetres. */
  lengthMm: number;
  /** Across the joint, millimetres. */
  widthMm: number;
  /** Groove width, millimetres. */
  thicknessMm: number;
  /** Cutting depth into each board, millimetres. */
  depthMm: number;
  /** Thinnest board the brochure lists for this size, millimetres. */
  minBoardMm: number;
}

/** Largest size first. The solver picks the first one the board and the edge can hold. */
export const LAMELLO_BISCUITS: readonly LamelloBiscuit[] = [
  { size: "20", lengthMm: 56, widthMm: 23, thicknessMm: 4, depthMm: 12.3, minBoardMm: 13 },
  { size: "10", lengthMm: 53, widthMm: 19, thicknessMm: 4, depthMm: 10, minBoardMm: 11 },
  { size: "0", lengthMm: 47, widthMm: 15, thicknessMm: 4, depthMm: 8, minBoardMm: 9 },
];

export function parseSheetJointMethod(value: unknown): SheetJointMethod {
  return value === "biscuit" ? "biscuit" : "tenon-groove";
}

/**
 * Biscuit centres along a shared edge, millimetres from the low end.
 * Each biscuit stays on the wood. Spacing leaves about 40 mm between biscuits.
 * A shorter edge that can still hold one biscuit gets one, centred.
 */
export function biscuitCentersMm(edgeMm: number, biscuit: LamelloBiscuit): number[] {
  if (edgeMm + 0.01 < biscuit.lengthMm) return [];
  const end = biscuit.lengthMm / 2 + 8;
  if (edgeMm < end * 2 + 0.01) return [edgeMm / 2];
  const usable = edgeMm - 2 * end;
  const pitch = biscuit.lengthMm + 40;
  const gaps = Math.max(0, Math.floor(usable / pitch));
  const count = gaps + 1;
  if (count === 1) return [edgeMm / 2];
  const step = usable / gaps;
  return Array.from({ length: count }, (_, i) => end + i * step);
}

/** Largest published biscuit that fits the board and the shared edge. */
export function lamelloBiscuitFor(boardMm: number, sharedEdgeMm: number): LamelloBiscuit | null {
  return (
    LAMELLO_BISCUITS.find(
      (item) => boardMm + 0.01 >= item.minBoardMm && sharedEdgeMm + 0.01 >= item.lengthMm,
    ) ?? null
  );
}

/**
 * Extra length on the arriving blank beyond the finished face.
 * A biscuit adds none. Tenon and groove uses one third of the thickness,
 * the shop rule when the boards only touch.
 */
export function sheetEndAllowanceMm(method: SheetJointMethod, stockThicknessMm: number): number {
  if (method === "biscuit") return 0;
  return Math.max(1, Math.round(stockThicknessMm / 3));
}

export function biscuitJointTypeId(size: LamelloBiscuit["size"]): string {
  return `lamello-biscuit-${size}`;
}
