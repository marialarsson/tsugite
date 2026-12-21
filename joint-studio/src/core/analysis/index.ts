export type {
  AnalysisModel,
  AnalysisResult,
  JointStructuralRole,
  JointTag,
  MemberEnd,
  StabilityIssue,
  StabilityIssueCode,
  StabilityIssueSeverity,
  StabilityWaiver,
  SupportKind,
} from "./types.js";

export {
  STABILITY_NOT_A_BUILDING_STAMP,
  assemblyWithStabilityWaiver,
  stabilityIssues,
  stabilityTintMemberIds,
  stabilityTintSeverity,
} from "./stability.js";

export {
  BEAM_FRAME_NOT_A_STAMP,
  FRAME_BEAM_SOLVER_ID,
  localBeamStiffness,
  memberWithCharacteristics,
  solveBeamFrame,
  type BeamFrameModel,
  type BeamFrameResult,
  type BeamMember,
  type BeamMemberResult,
  type BeamNode,
  type BeamNodeDisplacement,
  type BeamNodalLoad,
  type BeamReaction,
  type BeamSupport,
} from "./beamFrame.js";

export {
  CONTINUUM_CPU_NOT_A_STAMP,
  CONTINUUM_CPU_SOLVER_ID,
  CONTINUUM_CPU_TOLERANCE,
  CONTINUUM_GPU_SOLVER_ID,
  CONTINUUM_NOT_A_STAMP,
  CONTINUUM_UTILIZATION_TOLERANCE,
  UNIAXIAL_FIXTURE_REACTION_FX_N,
  UNIAXIAL_PATCH_EXPECTED_REACTION_FX_N,
  UNIAXIAL_PATCH_EXPECTED_UTILIZATION,
  UNIAXIAL_PATCH_FORCE_N,
  UNIAXIAL_PATCH_STRENGTH_MPA,
  assembleContinuumSystem,
  continuumResultFromFreeDisplacements,
  packContinuumGpuBuffers,
  postprocessContinuumDisplacements,
  scatterFreeDisplacements,
  solveContinuumCpu,
  solveContinuumWithOptionalGpu,
  uniaxialContinuumFixture,
  uniaxialPatchFixture,
  type ContinuumAssembled,
  type ContinuumElement,
  type ContinuumElementResult,
  type ContinuumGpuBuffers,
  type ContinuumMaterial,
  type ContinuumMeshModel,
  type ContinuumModel,
  type ContinuumNodalLoad,
  type ContinuumNode,
  type ContinuumNodeDisplacement,
  type ContinuumReaction,
  type ContinuumResult,
  type ContinuumSupport,
} from "./continuumCpu.js";

export {
  CONTINUUM_GPU_RESIDUAL_TOL,
  continuumStressWgsl,
  runContinuumGpuAlgorithm,
  runJacobiPreconditionedCgF32,
  solveContinuumGpu,
} from "./continuumGpu.js";

export {
  STRUCTURAL_SOLVER_NOT_IMPLEMENTED,
  clearStructuralSolverRegistry,
  continuumCpuSolver,
  continuumGpuSolver,
  ensureStructuralSolverRegistry,
  frameBeamSolver,
  getStructuralSolver,
  listStructuralSolvers,
  registerStructuralSolver,
  requireStructuralSolver,
  solveWithDefaultStructuralSolver,
  stubStructuralSolver,
  type StructuralSolver,
} from "./structuralSolver.js";

export { applyStabilityTint, blendStabilityTint } from "./tintMesh.js";

export {
  INTERACTION_BUDGET_MS,
  PROFILE_POISSON,
  timePlaneStressWall,
  type PlaneStressSample,
} from "./planeStressProfile.js";

