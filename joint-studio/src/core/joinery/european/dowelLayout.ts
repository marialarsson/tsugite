/**
 * Dowel count for a meeting face.
 * Ø8 mm. 30 mm from each edge when the face can hold that inset and a second dowel.
 * Otherwise the inset shrinks so a short face still gets the dowels that fit,
 * at least 32 mm apart and no more than 120 mm apart.
 */

export const DOWEL_DIAMETER_MM = 8;
export const DOWEL_PREFERRED_INSET_MM = 30;
export const DOWEL_MIN_PITCH_MM = 32;
export const DOWEL_MAX_PITCH_MM = 120;
export const DOWEL_PREFERRED_PITCH_MM = 80;

/** Centres along one span, millimetres from the low edge. */
export function dowelCentersMm(spanMm: number, diameterMm = DOWEL_DIAMETER_MM): number[] {
  if (!(spanMm > diameterMm)) return [Math.max(0, spanMm) / 2];
  const minInset = Math.max(diameterMm * 1.5, 12);
  let best: number[] = [spanMm / 2];
  let bestScore = Number.POSITIVE_INFINITY;
  for (let count = 2; count <= 24; count++) {
    const insetBudget = spanMm - (count - 1) * DOWEL_MIN_PITCH_MM;
    if (insetBudget < minInset * 2) break;
    const inset = Math.min(
      DOWEL_PREFERRED_INSET_MM,
      Math.max(minInset, insetBudget / 2),
    );
    const usable = spanMm - 2 * inset;
    const pitch = usable / (count - 1);
    if (pitch + 0.01 < DOWEL_MIN_PITCH_MM) break;
    if (pitch > DOWEL_MAX_PITCH_MM + 0.01) continue;
    const score = Math.abs(pitch - DOWEL_PREFERRED_PITCH_MM);
    if (score < bestScore) {
      bestScore = score;
      best = Array.from({ length: count }, (_, i) => inset + i * pitch);
    }
  }
  return best;
}

/** Dowel centres on a rectangular face, millimetres from the face corner. */
export function dowelGridMm(
  widthMm: number,
  thicknessMm: number,
  diameterMm = DOWEL_DIAMETER_MM,
): Array<{ yMm: number; zMm: number }> {
  const ys = dowelCentersMm(widthMm, diameterMm);
  const zs = dowelCentersMm(thicknessMm, diameterMm);
  const grid: Array<{ yMm: number; zMm: number }> = [];
  for (const yMm of ys) {
    for (const zMm of zs) grid.push({ yMm, zMm });
  }
  return grid;
}
