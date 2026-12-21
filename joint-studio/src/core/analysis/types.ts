/**
 * Geometric stability issue model for an Assembly (epic 33).
 * Beam utilization is the `frame-beam` solver. Continuum is `continuum-cpu` / `continuum-gpu`.
 * The stub still throws `not-implemented`.
 */

import type { BeamFrameModel, BeamFrameResult } from "./beamFrame.js";
import type { ContinuumMeshModel, ContinuumResult } from "./continuumModel.js";

/** Which end of a member participates in a support or joint. */
export type MemberEnd = "a" | "b";

/** How a member end is held. */
export type SupportKind = "support" | "wall" | "member";

export type JointTag = "sliding" | "rigid" | "pinned";

/** Structural use of a joint in the frame graph. */
export type JointStructuralRole = "post-base" | "beam-end" | "brace" | "other";

export type StabilityIssueCode =
  | "unsupported"
  | "mechanism"
  | "cantilever"
  | "joint-role"
  | "continuum-over-utilized";

export type StabilityIssueSeverity = "error" | "warning";

export interface StabilityIssue {
  id: string;
  code: StabilityIssueCode;
  severity: StabilityIssueSeverity;
  message: string;
  memberIds: string[];
  /** True when the person waived this warning with a written reason. */
  waived?: boolean;
  /** Written reason. A waiver is not a building stamp. */
  waiveReason?: string;
}

export interface StabilityWaiver {
  issueId: string;
  reason: string;
}

/** Analysis model. `beam` is the frame; `continuum` is the wall mesh. Without either the stub throws. */
export interface AnalysisModel {
  memberIds: string[];
  beam?: BeamFrameModel;
  continuum?: ContinuumMeshModel;
  /** When true, prefer the continuum GPU plugin (falls back to CPU). */
  preferGpu?: boolean;
}

export interface AnalysisResult {
  ok: boolean;
  /** Elastic stress ratio. Present only after a load solver runs. Not a design check. */
  maxUtilization?: number;
  passed?: boolean;
  notABuildingStamp?: boolean;
  message?: string;
  beamResult?: BeamFrameResult;
  continuumResult?: ContinuumResult;
}
