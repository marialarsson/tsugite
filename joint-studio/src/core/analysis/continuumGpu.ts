/**
 * Portable continuum GPU path (WebGPU / wgpu).
 * Assembles on the CPU, solves free DOFs with Jacobi-preconditioned CG in f32
 * (the GPU numeric algorithm), then post-processes stresses on the CPU.
 * CUDA is not a backend. The CPU oracle in continuumCpu.ts stays the verdict.
 */

import {
  assembleContinuumSystem,
  continuumResultFromFreeDisplacements,
  packContinuumGpuBuffers,
  type ContinuumGpuBuffers,
} from "./continuumAssemble.js";
import {
  CONTINUUM_GPU_SOLVER_ID,
  CONTINUUM_NOT_A_STAMP,
  CONTINUUM_UTILIZATION_TOLERANCE,
  solveContinuumCpu,
  solveContinuumWithOptionalGpu,
  type ContinuumMeshModel,
  type ContinuumResult,
} from "./continuumCpu.js";

export { CONTINUUM_UTILIZATION_TOLERANCE, CONTINUUM_GPU_SOLVER_ID };

/** Relative residual tolerance for the shared f32 GPU-algorithm solve. */
export const CONTINUUM_GPU_RESIDUAL_TOL = 1e-5;

/**
 * WGSL for sparse CSR Jacobi-preconditioned CG on free displacements.
 * Buffers: rowPtr, col, val, diag, rhs, x (plus scratch r/z/p/ap).
 * Entry `solve_pcg` runs the same algorithm as {@link runJacobiPreconditionedCgF32}.
 * Entry `jacobi` applies one parallel Jacobi preconditioner step z = D^{-1} r.
 * Entry `csr_matvec` computes y = A x in parallel.
 */
export function continuumStressWgsl(): string {
  return /* wgsl */ `
struct Params {
  nFree: u32,
  nnz: u32,
  maxIters: u32,
  _pad0: u32,
  tol: f32,
  _pad1: f32,
  _pad2: f32,
  _pad3: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> rowPtr: array<u32>;
@group(0) @binding(2) var<storage, read> col: array<u32>;
@group(0) @binding(3) var<storage, read> val: array<f32>;
@group(0) @binding(4) var<storage, read> diag: array<f32>;
@group(0) @binding(5) var<storage, read> rhs: array<f32>;
@group(0) @binding(6) var<storage, read_write> x: array<f32>;
@group(0) @binding(7) var<storage, read_write> r: array<f32>;
@group(0) @binding(8) var<storage, read_write> z: array<f32>;
@group(0) @binding(9) var<storage, read_write> p: array<f32>;
@group(0) @binding(10) var<storage, read_write> ap: array<f32>;

@compute @workgroup_size(64)
fn jacobi(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.nFree) { return; }
  let d = diag[i];
  if (abs(d) > 1e-30) {
    z[i] = r[i] / d;
  } else {
    z[i] = r[i];
  }
}

@compute @workgroup_size(64)
fn csr_matvec(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.nFree) { return; }
  var sum = 0.0;
  let begin = rowPtr[i];
  let end = rowPtr[i + 1u];
  for (var k = begin; k < end; k = k + 1u) {
    sum = sum + val[k] * p[col[k]];
  }
  ap[i] = sum;
}

@compute @workgroup_size(1)
fn solve_pcg(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x != 0u) { return; }
  let n = params.nFree;
  if (n == 0u) { return; }

  var normB = 0.0;
  for (var i = 0u; i < n; i = i + 1u) {
    let b = rhs[i];
    x[i] = 0.0;
    r[i] = b;
    normB = normB + b * b;
  }
  normB = sqrt(normB);
  let tolAbs = params.tol * max(normB, 1.0);
  if (normB == 0.0) { return; }

  var rz = 0.0;
  for (var i = 0u; i < n; i = i + 1u) {
    let d = diag[i];
    let zi = select(r[i], r[i] / d, abs(d) > 1e-30);
    z[i] = zi;
    p[i] = zi;
    rz = rz + r[i] * zi;
  }

  for (var it = 0u; it < params.maxIters; it = it + 1u) {
    var pAp = 0.0;
    for (var i = 0u; i < n; i = i + 1u) {
      var sum = 0.0;
      let begin = rowPtr[i];
      let end = rowPtr[i + 1u];
      for (var k = begin; k < end; k = k + 1u) {
        sum = sum + val[k] * p[col[k]];
      }
      ap[i] = sum;
      pAp = pAp + p[i] * sum;
    }
    if (!(pAp > 0.0)) { return; }
    let alpha = rz / pAp;
    var rNorm2 = 0.0;
    for (var i = 0u; i < n; i = i + 1u) {
      x[i] = x[i] + alpha * p[i];
      r[i] = r[i] - alpha * ap[i];
      rNorm2 = rNorm2 + r[i] * r[i];
    }
    if (sqrt(rNorm2) <= tolAbs) { return; }

    var next = 0.0;
    for (var i = 0u; i < n; i = i + 1u) {
      let d = diag[i];
      let zi = select(r[i], r[i] / d, abs(d) > 1e-30);
      z[i] = zi;
      next = next + r[i] * zi;
    }
    let beta = next / rz;
    for (var i = 0u; i < n; i = i + 1u) {
      p[i] = z[i] + beta * p[i];
    }
    rz = next;
  }
}
`;
}

function csrMatVecF32(
  buffers: ContinuumGpuBuffers,
  src: Float32Array,
  out: Float32Array,
): void {
  const { nFree, rowPtr, col, val } = buffers;
  for (let row = 0; row < nFree; row++) {
    let sum = 0;
    for (let k = rowPtr[row]!; k < rowPtr[row + 1]!; k++) {
      sum += val[k]! * src[col[k]!]!;
    }
    out[row] = sum;
  }
}

function dotF32(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i]! * b[i]!;
  return sum;
}

/**
 * Jacobi-preconditioned conjugate gradient in f32 — the shared GPU numeric path.
 * Returns free-DOF displacements (mm).
 */
export function runJacobiPreconditionedCgF32(
  buffers: ContinuumGpuBuffers,
  residualTol = CONTINUUM_GPU_RESIDUAL_TOL,
): Float32Array {
  const n = buffers.nFree;
  const x = new Float32Array(n);
  const r = buffers.rhs.slice();
  const z = new Float32Array(n);
  const p = new Float32Array(n);
  const ap = new Float32Array(n);
  const normB = Math.sqrt(dotF32(buffers.rhs, buffers.rhs));
  if (normB === 0) return x;
  const tol = residualTol * Math.max(normB, 1);
  for (let i = 0; i < n; i++) {
    const d = buffers.diag[i]!;
    z[i] = Math.abs(d) > 1e-30 ? r[i]! / d : r[i]!;
    p[i] = z[i]!;
  }
  let rz = dotF32(r, z);
  const limit = Math.max(n * 4, 1);
  for (let iterations = 0; iterations < limit; iterations++) {
    csrMatVecF32(buffers, p, ap);
    const pAp = dotF32(p, ap);
    if (!(pAp > 0)) throw new Error("singular-continuum");
    const alpha = rz / pAp;
    for (let i = 0; i < n; i++) {
      x[i] += alpha * p[i]!;
      r[i] -= alpha * ap[i]!;
    }
    if (Math.sqrt(dotF32(r, r)) <= tol) return x;
    for (let i = 0; i < n; i++) {
      const d = buffers.diag[i]!;
      z[i] = Math.abs(d) > 1e-30 ? r[i]! / d : r[i]!;
    }
    const next = dotF32(r, z);
    const beta = next / rz;
    for (let i = 0; i < n; i++) p[i] = z[i]! + beta * p[i]!;
    rz = next;
  }
  throw new Error("continuum-did-not-converge");
}

/**
 * Sync f32 GPU-algorithm runner for Vitest (no WebGPU required).
 * Assembles on CPU, solves free DOFs with Jacobi-preconditioned CG in f32,
 * post-processes stresses/utilization/reactions on CPU.
 */
export function runContinuumGpuAlgorithm(model: ContinuumMeshModel): ContinuumResult {
  const assembled = assembleContinuumSystem(model);
  const buffers = packContinuumGpuBuffers(assembled);
  const freeDisp = runJacobiPreconditionedCgF32(buffers);
  return continuumResultFromFreeDisplacements(assembled, freeDisp, {
    backend: "gpu",
    solverId: CONTINUUM_GPU_SOLVER_ID,
    message: CONTINUUM_NOT_A_STAMP,
  });
}

/**
 * GPU plugin entry used by the StructuralSolver registry.
 * Without an injected GPU runner, returns the CPU result (acceptance: no API → CPU).
 * Inject {@link runContinuumGpuAlgorithm} in tests to prove f32 parity without WebGPU.
 */
export function solveContinuumGpu(
  model: ContinuumMeshModel,
  gpuRunner?: (model: ContinuumMeshModel) => ContinuumResult | null,
): ContinuumResult {
  const result = solveContinuumWithOptionalGpu(model, gpuRunner);
  if (result.backend === "gpu") return result;
  return {
    ...solveContinuumCpu(model),
    solverId: CONTINUUM_GPU_SOLVER_ID,
    backend: "cpu",
  };
}
