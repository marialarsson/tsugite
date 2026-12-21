/**
 * Plane-stress continuum model for the CPU StructuralSolver plugin.
 * Lengths are millimetres, forces are newtons, stress is N/mm².
 * Utilization is an elastic ratio, not a design check and not a building stamp.
 */

/** Named tolerance for fixture reaction (N) and utilization ratio checks. */
export const CONTINUUM_CPU_TOLERANCE = 1e-3;

/** Alias used by GPU parity tests against the CPU oracle. */
export const CONTINUUM_UTILIZATION_TOLERANCE = CONTINUUM_CPU_TOLERANCE;

export const CONTINUUM_CPU_SOLVER_ID = "continuum-cpu";
export const CONTINUUM_GPU_SOLVER_ID = "continuum-gpu";

export const CONTINUUM_CPU_NOT_A_STAMP =
  "Elastic continuum stress divided by the reference strength. Not a design check and not a building stamp.";

/** Shared stamp wording for continuum results and over-utilization issues. */
export const CONTINUUM_NOT_A_STAMP = CONTINUUM_CPU_NOT_A_STAMP;

/** Uniaxial patch fixture: σx = 2 N/mm², strength 4 → utilization 0.5. */
export const UNIAXIAL_PATCH_STRENGTH_MPA = 4;
export const UNIAXIAL_PATCH_STRESS_MPA = 2;
export const UNIAXIAL_PATCH_EXPECTED_UTILIZATION = UNIAXIAL_PATCH_STRESS_MPA / UNIAXIAL_PATCH_STRENGTH_MPA;
/** Total right-edge force (N) for the uniaxial patch. */
export const UNIAXIAL_PATCH_FORCE_N = UNIAXIAL_PATCH_STRESS_MPA * 100 * 200;
/** Expected sum of support fx reactions (N). */
export const UNIAXIAL_PATCH_EXPECTED_REACTION_FX_N = -UNIAXIAL_PATCH_FORCE_N;

export interface ContinuumNode {
  id: string;
  xMm: number;
  yMm: number;
}

/** Constant-strain triangle. Node ids are ordered counter-clockwise in the plane. */
export interface ContinuumElement {
  id: string;
  nodeIds: [string, string, string];
}

export interface ContinuumSupport {
  nodeId: string;
  fixUx: boolean;
  fixUy: boolean;
}

export interface ContinuumNodalLoad {
  nodeId: string;
  fxN?: number;
  fyN?: number;
}

/** Optional nested material block (flat fields on the model are also accepted). */
export interface ContinuumMaterial {
  elasticModulusMpa: number;
  poisson: number;
  referenceStrengthMpa: number;
}

export interface ContinuumModel {
  nodes: ContinuumNode[];
  elements: ContinuumElement[];
  /** Out-of-plane thickness, millimetres. */
  thicknessMm: number;
  /** Young's modulus, N/mm². */
  elasticModulusMpa: number;
  poisson: number;
  /**
   * Denominator for the stress ratio, N/mm².
   * The caller supplies this. The solver does not look up a grade.
   */
  referenceStrengthMpa: number;
  supports: ContinuumSupport[];
  loads: ContinuumNodalLoad[];
}

/** Alias kept for host / GPU call sites. */
export type ContinuumMeshModel = ContinuumModel;

export interface ContinuumNodeDisplacement {
  nodeId: string;
  uxMm: number;
  uyMm: number;
}

export interface ContinuumReaction {
  nodeId: string;
  fxN: number;
  fyN: number;
}

export interface ContinuumElementResult {
  elementId: string;
  stressXMpa: number;
  stressYMpa: number;
  shearXyMpa: number;
  /** Plane-stress von Mises stress, N/mm². */
  vonMisesMpa: number;
  /** von Mises divided by the model reference strength. */
  utilization: number;
}

export interface ContinuumResult {
  /** True when the linear system solved. This is not approval of the mesh. */
  ok: true;
  /** True when every element utilization is at most 1. Still not a building stamp. */
  passed: boolean;
  maxUtilization: number;
  notABuildingStamp: true;
  message: string;
  solverId: typeof CONTINUUM_CPU_SOLVER_ID | typeof CONTINUUM_GPU_SOLVER_ID;
  /** Which backend produced the numbers. GPU falls back to CPU when no API exists. */
  backend: "cpu" | "gpu";
  nodes: ContinuumNodeDisplacement[];
  reactions: ContinuumReaction[];
  elements: ContinuumElementResult[];
}

