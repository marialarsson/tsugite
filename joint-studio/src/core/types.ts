/** Axis index: 0=X, 1=Y, 2=Z */
export type Axis = 0 | 1 | 2;

/** Face direction on an axis: 0=min, 1=max */
export type Dir = 0 | 1;

export interface FixedSide {
  ax: Axis;
  dir: Dir;
}

export interface FabSettings {
  bitDiameterMm: number;
  toleranceMm: number;
  feedMmMin: number;
  spindleRpm: number;
  incremental: boolean;
  arcInterpolation: boolean;
  alignAxis: number;
  exporterId: "grbl-gcode" | "roland-nc" | "shopbot-sbp";
}

export interface JointParams {
  slidingAxis: Axis;
  timberCount: number;
  resolution: number;
  angleDeg: number;
  timberDimsMm: [number, number, number];
  fixedSides: FixedSide[][];
  heightFields: number[][][];
  fab: FabSettings;
}

export interface Member {
  id: string;
  label: string;
  sectionId: string;
  materialId: string;
  /** Cross-section thickness for geometric stability (mm). */
  thicknessMm?: number;
  /** Clear length along the member axis (mm). */
  lengthMm?: number;
  /** Frame role for geometric stability checks. */
  role?: "post" | "beam" | "brace" | "other";
  /** World-space end A in millimetres when known. */
  endAMm?: [number, number, number];
  /** World-space end B in millimetres when known. */
  endBMm?: [number, number, number];
}

export interface JointInstance {
  id: string;
  /** Registered joinery plugin id (`tsugite-voxel`, `jp-igeta-shikuchi`, …). */
  typeId: string;
  memberIds: string[];
  params: JointParams;
  /** Motion / release tags for geometric stability (e.g. sliding). */
  tags?: Array<"sliding" | "rigid" | "pinned">;
  /** How this joint is used in the frame (e.g. post-base). */
  structuralRole?: "post-base" | "beam-end" | "brace" | "other";
  /** Which end of each memberIds entry participates (same length as memberIds). */
  memberEnds?: Array<"a" | "b">;
}

/** Fixed support, wall bearing, or bearing from another member (epic 33). */
export interface AssemblySupport {
  id: string;
  memberId: string;
  end: "a" | "b";
  kind: "support" | "wall" | "member";
  otherMemberId?: string;
}

/** Written waiver for a stability warning. Not a building stamp. */
export interface StabilityWaiverRecord {
  issueId: string;
  reason: string;
}

/** Written waiver for a safety recommendation warning. Not a building stamp or permit. */
export interface SafetyWaiverRecord {
  recommendationId: string;
  reason: string;
}

/** Continuum element that exceeded utilization 1 on the last CPU solve. Not a stamp. */
export interface ContinuumOverUtilizationRecord {
  elementId: string;
  utilization: number;
}

export interface Assembly {
  schemaVersion: 1;
  name: string;
  units: "mm";
  members: Member[];
  joints: JointInstance[];
  supports: AssemblySupport[];
  loadCases: unknown[];
  /** Waived geometric stability warnings (reason required). Not a building stamp. */
  stabilityWaivers?: StabilityWaiverRecord[];
  /** Waived safety recommendation warnings (reason required). Not a permit; never sponsored. */
  safetyWaivers?: SafetyWaiverRecord[];
  /**
   * Continuum elements over utilization 1 from the last `continuum-cpu` solve.
   * Stability-domain warnings only. Not a building stamp.
   */
  continuumOverUtilization?: ContinuumOverUtilizationRecord[];
}

export interface FaceMark {
  timber: number;
  ax: Axis;
  /** Voxel index of the face (cell coords + which side) */
  cell: [number, number, number];
  dir: Dir;
}

export interface EvaluationResult {
  valid: boolean;
  connected: boolean[];
  bridged: boolean[];
  interlock: boolean;
  interlocks: boolean[];
  fabDirectionOk: boolean[];
  fabDirections: number[];
  checker: boolean[];
  /** Checker sites per timber (for red line glyphs) */
  checkerVertices: Array<Array<[number, number, number]>>;
  breakable: boolean[];
  breakableVoxels: Array<Array<[number, number, number]>>;
  /** Weak-grain outline vertex indices (for yellow edge lines) */
  breakableOutlines: Array<Array<[number, number, number]>>;
  slideCounts: number[];
  /** Per timber list of free slide directions [ax, dir] */
  slideDirections: Array<Array<[Axis, 0 | 1]>>;
  /** a) Voxels not attached to fixed sides */
  unconnectedVoxels: Array<{ timber: number; cell: [number, number, number] }>;
  /** b) Unbridged split parts (T-joints) */
  unbridgedParts: Array<{
    timber: number;
    part: 0 | 1;
    cells: Array<[number, number, number]>;
  }>;
  contactFaces: FaceMark[];
  frictionFaces: FaceMark[];
  /** -1 when timber has no slide directions (Tsugite locked case) */
  contactCounts: number[];
  /** -1 when timber has no slide directions (Tsugite locked case) */
  frictionCounts: number[];
}

export interface MeshData {
  positions: Float32Array;
  normals: Float32Array;
  colors: Float32Array;
  indices: Uint32Array;
}

/**
 * Near-white fill for outline-only previews. Prefer timberBodyColor for studio meshes.
 */
export const NEUTRAL_WOOD: [number, number, number] = [0.97, 0.97, 0.97];

/** Slightly warmer end-grain companion to NEUTRAL_WOOD. */
export const NEUTRAL_WOOD_END: [number, number, number] = [0.92, 0.9, 0.88];

/**
 * Distinct wood tones per timber so mating pieces read in the open joint view.
 * Oak / walnut / cherry / maple / teak / rosewood — not neon identity hues.
 */
export const TIMBER_BODY_COLORS: ReadonlyArray<{
  body: [number, number, number];
  end: [number, number, number];
}> = [
  { body: [0.9, 0.78, 0.55], end: [0.78, 0.66, 0.44] }, // light oak
  { body: [0.48, 0.32, 0.2], end: [0.38, 0.24, 0.14] }, // walnut
  { body: [0.72, 0.42, 0.28], end: [0.58, 0.32, 0.2] }, // cherry
  { body: [0.88, 0.82, 0.7], end: [0.76, 0.7, 0.58] }, // maple
  { body: [0.62, 0.5, 0.3], end: [0.5, 0.4, 0.22] }, // teak
  { body: [0.55, 0.28, 0.22], end: [0.42, 0.2, 0.16] }, // rosewood
];

/** Body RGB for timber index (wraps). */
export function timberBodyColor(timber: number): [number, number, number] {
  const tone = TIMBER_BODY_COLORS[((timber % TIMBER_BODY_COLORS.length) + TIMBER_BODY_COLORS.length) % TIMBER_BODY_COLORS.length]!;
  return [...tone.body];
}

/** End-grain RGB for timber index (wraps). */
export function timberEndColor(timber: number): [number, number, number] {
  const tone = TIMBER_BODY_COLORS[((timber % TIMBER_BODY_COLORS.length) + TIMBER_BODY_COLORS.length) % TIMBER_BODY_COLORS.length]!;
  return [...tone.end];
}

/**
 * @deprecated Neon debug palette — use TIMBER_BODY_COLORS / timberBodyColor for studio meshes.
 */
export const TIMBER_COLORS: ReadonlyArray<[number, number, number]> = [
  [0.95, 0.2, 0.15],
  [0.12, 0.72, 0.28],
  [0.15, 0.35, 0.95],
  [0.95, 0.72, 0.1],
  [0.72, 0.22, 0.78],
  [0.1, 0.75, 0.78],
];

/** @deprecated Prefer OVERLAY_FACE_RGB from overlayPalette.ts */
export const FEEDBACK_COLORS = {
  weak: [0.9, 0.72, 0.05] as [number, number, number],
  strongFriction: [0.08, 0.56, 0.47] as [number, number, number],
  strongContact: [0.15, 0.68, 0.38] as [number, number, number],
  unconnected: [1.0, 0.6, 0.44] as [number, number, number],
  checker: [0.56, 0.27, 0.68] as [number, number, number],
  unfab: [1.0, 0.7, 0.28] as [number, number, number],
};

export function defaultFab(): FabSettings {
  return {
    // Must fit the default 15 mm timber at resolution 3 (voxel 5 mm) or CNC export is empty.
    bitDiameterMm: 5,
    toleranceMm: 0.15,
    feedMmMin: 400,
    spindleRpm: 6000,
    incremental: false,
    arcInterpolation: true,
    alignAxis: 0,
    exporterId: "grbl-gcode",
  };
}
