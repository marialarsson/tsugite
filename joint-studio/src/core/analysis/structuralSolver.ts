/**
 * Structural load solver registry. Geometric stability lives in `stability.ts`.
 * `not-implemented` stays registered. `frame-beam` is the Euler beam solver.
 * Continuum CPU is the oracle; continuum GPU falls back to CPU when no API exists.
 * CUDA is not registered.
 */

import { FRAME_BEAM_SOLVER_ID, solveBeamFrame } from "./beamFrame.js";
import {
  CONTINUUM_CPU_SOLVER_ID,
  CONTINUUM_GPU_SOLVER_ID,
  solveContinuumCpu,
} from "./continuumCpu.js";
import { solveContinuumGpu } from "./continuumGpu.js";
import type { AnalysisModel, AnalysisResult } from "./types.js";

export const STRUCTURAL_SOLVER_NOT_IMPLEMENTED = "not-implemented";

export interface StructuralSolver {
  id: string;
  /**
   * Run a load / stress solve. The stub always throws `not-implemented`.
   */
  solve(model: AnalysisModel): AnalysisResult;
}

const registry = new Map<string, StructuralSolver>();

export function registerStructuralSolver(solver: StructuralSolver): void {
  if (registry.has(solver.id)) {
    throw new Error(`Structural solver already registered: ${solver.id}`);
  }
  registry.set(solver.id, solver);
}

export function getStructuralSolver(id: string): StructuralSolver | undefined {
  return registry.get(id);
}

export function requireStructuralSolver(id: string): StructuralSolver {
  const solver = registry.get(id);
  if (!solver) throw new Error(`Unknown structural solver: ${id}`);
  return solver;
}

export function listStructuralSolvers(): string[] {
  return [...registry.keys()].sort();
}

/** Test helper — clears registrations (does not re-seed the stub). */
export function clearStructuralSolverRegistry(): void {
  registry.clear();
}

/**
 * Stub solver registered as `not-implemented`.
 * Always throws with message `not-implemented`.
 */
export const stubStructuralSolver: StructuralSolver = {
  id: STRUCTURAL_SOLVER_NOT_IMPLEMENTED,
  solve(_model: AnalysisModel): AnalysisResult {
    const err = new Error(STRUCTURAL_SOLVER_NOT_IMPLEMENTED) as Error & { code?: string };
    err.code = STRUCTURAL_SOLVER_NOT_IMPLEMENTED;
    throw err;
  },
};

/**
 * Direct-stiffness beam solver. Utilization is an elastic ratio, not a permit.
 * A model without `beam` throws `beam-model-required`.
 */
export const frameBeamSolver: StructuralSolver = {
  id: FRAME_BEAM_SOLVER_ID,
  solve(model: AnalysisModel): AnalysisResult {
    if (!model.beam) throw new Error("beam-model-required");
    const beamResult = solveBeamFrame(model.beam);
    return {
      ok: true,
      maxUtilization: beamResult.maxUtilization,
      passed: beamResult.passed,
      notABuildingStamp: true,
      message: beamResult.message,
      beamResult,
    };
  },
};

/**
 * Continuum CPU oracle. Utilization is an elastic ratio, not a permit.
 */
export const continuumCpuSolver: StructuralSolver = {
  id: CONTINUUM_CPU_SOLVER_ID,
  solve(model: AnalysisModel): AnalysisResult {
    if (!model.continuum) throw new Error("continuum-model-required");
    const continuumResult = solveContinuumCpu(model.continuum);
    return {
      ok: true,
      maxUtilization: continuumResult.maxUtilization,
      passed: continuumResult.passed,
      notABuildingStamp: true,
      message: continuumResult.message,
      continuumResult,
    };
  },
};

/**
 * Continuum GPU plugin. Falls back to the CPU oracle when WebGPU / wgpu is absent.
 */
export const continuumGpuSolver: StructuralSolver = {
  id: CONTINUUM_GPU_SOLVER_ID,
  solve(model: AnalysisModel): AnalysisResult {
    if (!model.continuum) throw new Error("continuum-model-required");
    const continuumResult = solveContinuumGpu(model.continuum);
    return {
      ok: true,
      maxUtilization: continuumResult.maxUtilization,
      passed: continuumResult.passed,
      notABuildingStamp: true,
      message: continuumResult.message,
      continuumResult,
    };
  },
};

let seeded = false;

/** Register stub, beam, and continuum solvers once (idempotent). */
export function ensureStructuralSolverRegistry(): void {
  if (
    seeded &&
    registry.has(stubStructuralSolver.id) &&
    registry.has(frameBeamSolver.id) &&
    registry.has(continuumCpuSolver.id) &&
    registry.has(continuumGpuSolver.id)
  ) {
    return;
  }
  if (!registry.has(stubStructuralSolver.id)) {
    registerStructuralSolver(stubStructuralSolver);
  }
  if (!registry.has(frameBeamSolver.id)) {
    registerStructuralSolver(frameBeamSolver);
  }
  if (!registry.has(continuumCpuSolver.id)) {
    registerStructuralSolver(continuumCpuSolver);
  }
  if (!registry.has(continuumGpuSolver.id)) {
    registerStructuralSolver(continuumGpuSolver);
  }
  seeded = true;
}

/** Call the default stub solver (throws `not-implemented`). */
export function solveWithDefaultStructuralSolver(model: AnalysisModel): AnalysisResult {
  ensureStructuralSolverRegistry();
  return requireStructuralSolver(STRUCTURAL_SOLVER_NOT_IMPLEMENTED).solve(model);
}

ensureStructuralSolverRegistry();
