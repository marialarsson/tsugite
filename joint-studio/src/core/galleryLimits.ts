/**
 * Phase-1 gallery / joint studio limits.
 *
 * Voxel validity depends on timber **count** and **resolution**, not physical
 * cross-section. Physical size is capped separately for fabrication UI.
 */

/** Number of timbers in one joint (Tsugite: up to six cube faces). */
export const TIMBER_COUNT_MIN = 2;
export const TIMBER_COUNT_MAX = 6;

/** Uniform voxel resolution of the joint cube. */
export const RESOLUTION_MIN = 2;
export const RESOLUTION_MAX = 5;

/**
 * Timber cross-section in mm (square section uses X for all axes).
 * Upper bound 300 mm = 30 cm as the current design max.
 */
export const TIMBER_DIM_MM_MIN = 10;
export const TIMBER_DIM_MM_MAX = 300;
/** Default square timber cross-section for a new studio joint. */
export const DEFAULT_TIMBER_DIM_MM = 15;

export function clampTimberCount(n: number): number {
  return Math.max(TIMBER_COUNT_MIN, Math.min(TIMBER_COUNT_MAX, Math.round(n)));
}

export function clampResolution(n: number): number {
  return Math.max(RESOLUTION_MIN, Math.min(RESOLUTION_MAX, Math.round(n)));
}

export function clampTimberDimMm(n: number): number {
  return Math.max(TIMBER_DIM_MM_MIN, Math.min(TIMBER_DIM_MM_MAX, n));
}
