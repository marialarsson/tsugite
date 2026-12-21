/**
 * Distinct feedback colors for overlays a–h + structural drawing.
 * Structural timber outlines stay dark so diagnostic reds/oranges remain readable
 * (Show.py uses black outlines; red is reserved for interlock / too-free cues).
 */

/** Structural line drawing (not feedback). */
export const DRAWING_COLORS = {
  outline: "#222222",
  hatch: "#555555",
  openDash: "#777777",
  arrowOk: "#222222",
  arrowAlert: "#c0392b",
} as const;

/**
 * Overlay a–h palette — each entry is visually distinct from the others and
 * from black outlines. Tuned for a white viewport.
 */
export const OVERLAY_COLORS = {
  /** a) Unconnected voxels — peach (Show.unconnected light red-orange) */
  unconnected: "#ff9970",
  /** b) Unbridged — see UNBRIDGE_COLORS; legend swatch */
  unbridgedLegend: "#e74c3c",
  /** c) Unfabricatable — soft orange (Show.unfabricatable) */
  unfab: "#ffb347",
  /** d) Checker — violet (was colliding with outline red) */
  checker: "#8e44ad",
  /** e) Valid slide arrows — black (Show.arrows interlocked) */
  slidesOk: "#222222",
  /** e) Too free — crimson, only for failed interlock */
  tooFree: "#c0392b",
  /** f) Weak / breakable grain — amber (higher chroma than pale yellow) */
  weak: "#e6b800",
  /** g) Glue / contact — light pattern ink (dots), not a face fill */
  contact: "#666666",
  /** h) Friction — light pattern ink (triangles), not a face fill */
  friction: "#666666",
} as const;

/** Face-tint RGB (0–1). Only weak (f) tints the body; g/h use line patterns. */
export const OVERLAY_FACE_RGB = {
  weak: [0.9, 0.72, 0.05] as [number, number, number],
  /** @deprecated g/h no longer tint mesh faces */
  strongFriction: [0.22, 0.22, 0.22] as [number, number, number],
  /** @deprecated g/h no longer tint mesh faces */
  strongContact: [0.22, 0.22, 0.22] as [number, number, number],
  unconnected: [1.0, 0.6, 0.44] as [number, number, number],
  checker: [0.56, 0.27, 0.68] as [number, number, number],
  unfab: [1.0, 0.7, 0.28] as [number, number, number],
};

/** Ensure legend / docs stay in sync with renderer. */
export const OVERLAY_LEGEND: ReadonlyArray<{ id: string; label: string; color: string }> = [
  { id: "a", label: "a unconnected", color: OVERLAY_COLORS.unconnected },
  { id: "b", label: "b unbridged", color: OVERLAY_COLORS.unbridgedLegend },
  { id: "c", label: "c unfab", color: OVERLAY_COLORS.unfab },
  { id: "d", label: "d checker", color: OVERLAY_COLORS.checker },
  { id: "e-ok", label: "e slides", color: OVERLAY_COLORS.slidesOk },
  { id: "e-free", label: "e too free", color: OVERLAY_COLORS.tooFree },
  { id: "f", label: "f weak grain", color: OVERLAY_COLORS.weak },
  { id: "g", label: "g contact", color: OVERLAY_COLORS.contact },
  { id: "h", label: "h friction", color: OVERLAY_COLORS.friction },
];
