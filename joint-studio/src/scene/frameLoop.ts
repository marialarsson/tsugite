/**
 * Idle 3D views must not schedule frames.
 * A continuous loop keeps Playwright from finishing a click when several
 * browsers share one machine. Orbit, a camera move, and a React update each
 * request a frame. A moving camera keeps frames only while it is still coasting.
 */
export const SCENE_FRAMELOOP = "demand" as const;
