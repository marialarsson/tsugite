/**
 * CPU continuum StructuralSolver: constant-strain triangles, plane stress.
 * Oracle for any later GPU path. Does not require a GPU API.
 */

import { solveLinearSystem } from "./linearSolve.js";
import {
  assembleContinuumSystem,
  continuumResultFromFreeDisplacements,
  denseFromCsr,
  csrMatVec,
  type ContinuumCsr,
} from "./continuumAssemble.js";
import {
  CONTINUUM_CPU_NOT_A_STAMP,
  CONTINUUM_CPU_SOLVER_ID,
  CONTINUUM_GPU_SOLVER_ID,
  CONTINUUM_NOT_A_STAMP,
  UNIAXIAL_PATCH_EXPECTED_REACTION_FX_N,
  UNIAXIAL_PATCH_FORCE_N,
  UNIAXIAL_PATCH_STRENGTH_MPA,
  type ContinuumMeshModel,
  type ContinuumModel,
  type ContinuumResult,
} from "./continuumModel.js";

export {
  CONTINUUM_CPU_NOT_A_STAMP,
  CONTINUUM_CPU_SOLVER_ID,
  CONTINUUM_CPU_TOLERANCE,
  CONTINUUM_GPU_SOLVER_ID,
  CONTINUUM_NOT_A_STAMP,
  CONTINUUM_UTILIZATION_TOLERANCE,
  UNIAXIAL_PATCH_EXPECTED_REACTION_FX_N,
  UNIAXIAL_PATCH_EXPECTED_UTILIZATION,
  UNIAXIAL_PATCH_FORCE_N,
  UNIAXIAL_PATCH_STRENGTH_MPA,
  type ContinuumElement,
  type ContinuumElementResult,
  type ContinuumMaterial,
  type ContinuumMeshModel,
  type ContinuumModel,
  type ContinuumNodalLoad,
  type ContinuumNode,
  type ContinuumNodeDisplacement,
  type ContinuumReaction,
  type ContinuumResult,
  type ContinuumSupport,
} from "./continuumModel.js";

export {
  assembleContinuumSystem,
  continuumResultFromFreeDisplacements,
  packContinuumGpuBuffers,
  postprocessContinuumDisplacements,
  scatterFreeDisplacements,
  type ContinuumAssembled,
  type ContinuumGpuBuffers,
} from "./continuumAssemble.js";

function dot(a: Float64Array, b: Float64Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i]! * b[i]!;
  return sum;
}

/** Jacobi-preconditioned CG until residual tolerance. No interaction-budget abort. */
function conjugateGradient(csr: ContinuumCsr, rhs: Float64Array): Float64Array {
  const n = csr.n;
  const x = new Float64Array(n);
  const r = rhs.slice();
  const z = new Float64Array(n);
  const p = new Float64Array(n);
  const ap = new Float64Array(n);
  const normB = Math.sqrt(dot(rhs, rhs));
  const tol = 1e-10 * (normB === 0 ? 1 : normB);
  for (let i = 0; i < n; i++) {
    z[i] = r[i]! / csr.diag[i]!;
    p[i] = z[i]!;
  }
  let rz = dot(r, z);
  if (normB === 0) return x;
  const limit = Math.max(n * 4, 1);
  for (let iterations = 0; iterations < limit; iterations++) {
    csrMatVec(csr, p, ap);
    const pAp = dot(p, ap);
    if (!(pAp > 0)) throw new Error("singular-continuum");
    const alpha = rz / pAp;
    for (let i = 0; i < n; i++) {
      x[i] += alpha * p[i]!;
      r[i] -= alpha * ap[i]!;
    }
    if (Math.sqrt(dot(r, r)) <= tol) return x;
    for (let i = 0; i < n; i++) z[i] = r[i]! / csr.diag[i]!;
    const next = dot(r, z);
    const beta = next / rz;
    for (let i = 0; i < n; i++) p[i] = z[i]! + beta * p[i]!;
    rz = next;
  }
  throw new Error("continuum-did-not-converge");
}

const DENSE_DOF_LIMIT = 200;

/**
 * Solve a plane-stress continuum mesh on the CPU.
 * Throws `continuum-model-required`, `singular-continuum`, or `negative-area`.
 */
export function solveContinuumCpu(model: ContinuumModel): ContinuumResult {
  const assembled = assembleContinuumSystem(model);
  const { csr, rhs, nFree } = assembled;

  let freeDisp: Float64Array;
  try {
    if (nFree <= DENSE_DOF_LIMIT) {
      freeDisp = Float64Array.from(solveLinearSystem(denseFromCsr(csr), Array.from(rhs)));
    } else {
      freeDisp = conjugateGradient(csr, rhs);
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : "";
    if (message === "singular-frame") throw new Error("singular-continuum");
    throw error;
  }

  return continuumResultFromFreeDisplacements(assembled, freeDisp, {
    backend: "cpu",
    solverId: CONTINUUM_CPU_SOLVER_ID,
    message: CONTINUUM_CPU_NOT_A_STAMP,
  });
}

/** Two-triangle uniaxial tension patch used as the recorded fixture. */
export function uniaxialPatchFixture(referenceStrengthMpa = UNIAXIAL_PATCH_STRENGTH_MPA): ContinuumMeshModel {
  const thicknessMm = 100;
  const heightMm = 200;
  const forcePerNodeN = UNIAXIAL_PATCH_FORCE_N / 2;
  return {
    nodes: [
      { id: "n00", xMm: 0, yMm: 0 },
      { id: "n10", xMm: 1000, yMm: 0 },
      { id: "n11", xMm: 1000, yMm: heightMm },
      { id: "n01", xMm: 0, yMm: heightMm },
    ],
    elements: [
      { id: "e-lower", nodeIds: ["n00", "n10", "n11"] },
      { id: "e-upper", nodeIds: ["n00", "n11", "n01"] },
    ],
    thicknessMm,
    elasticModulusMpa: 11000,
    poisson: 0.3,
    referenceStrengthMpa,
    supports: [
      { nodeId: "n00", fixUx: true, fixUy: true },
      { nodeId: "n01", fixUx: true, fixUy: false },
    ],
    loads: [
      { nodeId: "n10", fxN: forcePerNodeN },
      { nodeId: "n11", fxN: forcePerNodeN },
    ],
  };
}

/** @deprecated Prefer {@link uniaxialPatchFixture}. */
export const uniaxialContinuumFixture = uniaxialPatchFixture;

/** Expected horizontal reaction sum (N) for the uniaxial patch fixture. */
export const UNIAXIAL_FIXTURE_REACTION_FX_N = UNIAXIAL_PATCH_EXPECTED_REACTION_FX_N;

/**
 * Prefer GPU when a runner is injected; otherwise the CPU oracle.
 * A machine with no GPU API still gets the CPU result.
 */
export function solveContinuumWithOptionalGpu(
  model: ContinuumMeshModel,
  gpuRunner?: (model: ContinuumMeshModel) => ContinuumResult | null,
): ContinuumResult {
  if (gpuRunner) {
    try {
      const ran = gpuRunner(model);
      if (ran) {
        return {
          ...ran,
          solverId: CONTINUUM_GPU_SOLVER_ID,
          backend: "gpu",
          notABuildingStamp: true,
          message: ran.message || CONTINUUM_NOT_A_STAMP,
        };
      }
    } catch {
      // Fall through to CPU.
    }
  }
  return solveContinuumCpu(model);
}
