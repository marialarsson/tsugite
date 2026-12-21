/**
 * Geometric frame stability checks on an Assembly.
 * Continuum over-utilization warnings from the last CPU solve sit in the same domain.
 * Not FEA approval, not Eurocode, not a building stamp — shop-readable issues only.
 */

import type { Assembly, AssemblySupport, JointInstance, Member } from "../types.js";
import type {
  MemberEnd,
  StabilityIssue,
  StabilityWaiver,
} from "./types.js";

export const STABILITY_NOT_A_BUILDING_STAMP = "not a building stamp";

const CANTILEVER_SPAN_THICKNESS = 4;
const END_COINCIDE_MM = 2;

function supportsOf(assembly: Assembly): AssemblySupport[] {
  return Array.isArray(assembly.supports) ? assembly.supports : [];
}

function waiverMap(waivers: StabilityWaiver[] | undefined): Map<string, StabilityWaiver> {
  const map = new Map<string, StabilityWaiver>();
  for (const w of waivers ?? []) {
    if (w.issueId) map.set(w.issueId, w);
  }
  return map;
}

function applyWaivers(issues: StabilityIssue[], waivers: StabilityWaiver[] | undefined): StabilityIssue[] {
  const map = waiverMap(waivers);
  return issues.map((issue) => {
    const w = map.get(issue.id);
    if (!w) return issue;
    return { ...issue, waived: true, waiveReason: w.reason };
  });
}

function memberLabel(m: Member): string {
  return m.label || m.id;
}

function endPoint(m: Member, end: MemberEnd): [number, number, number] | null {
  const p = end === "a" ? m.endAMm : m.endBMm;
  return p ? ([p[0], p[1], p[2]] as [number, number, number]) : null;
}

function distMm(a: [number, number, number], b: [number, number, number]): number {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function endsCoincide(a: [number, number, number], b: [number, number, number]): boolean {
  return distMm(a, b) <= END_COINCIDE_MM;
}

/** Ends of this member that participate in a joint. */
function jointEndsForMember(joint: JointInstance, memberId: string): MemberEnd[] {
  const idxs: number[] = [];
  joint.memberIds.forEach((id, i) => {
    if (id === memberId) idxs.push(i);
  });
  if (idxs.length === 0) return [];
  if (joint.memberEnds && joint.memberEnds.length === joint.memberIds.length) {
    return idxs.map((i) => joint.memberEnds![i]!);
  }
  // Without memberEnds, treat the joint as holding both ends (conservative for unsupported).
  return ["a", "b"];
}

/** True when this member end is held by a support, wall, joint, or another member. */
function endIsHeld(assembly: Assembly, member: Member, end: MemberEnd): boolean {
  const supports = supportsOf(assembly);
  if (supports.some((s) => s.memberId === member.id && s.end === end)) return true;

  for (const joint of assembly.joints) {
    if (!joint.memberIds.includes(member.id)) continue;
    if (joint.memberIds.length < 2) continue;
    const ends = jointEndsForMember(joint, member.id);
    if (ends.includes(end)) return true;
  }

  const point = endPoint(member, end);
  if (!point) return false;
  for (const other of assembly.members) {
    if (other.id === member.id) continue;
    for (const otherEnd of ["a", "b"] as MemberEnd[]) {
      const op = endPoint(other, otherEnd);
      if (op && endsCoincide(point, op)) return true;
    }
  }
  return false;
}

function thicknessOf(m: Member): number {
  return m.thicknessMm && m.thicknessMm > 0 ? m.thicknessMm : 0;
}

function lengthOf(m: Member): number {
  if (m.lengthMm && m.lengthMm > 0) return m.lengthMm;
  if (m.endAMm && m.endBMm) return distMm(m.endAMm, m.endBMm);
  return 0;
}

function isBrace(m: Member): boolean {
  return m.role === "brace";
}

function isPost(m: Member): boolean {
  return m.role === "post";
}

function bracesTouching(assembly: Assembly, member: Member): boolean {
  const braces = assembly.members.filter(isBrace);
  if (braces.length === 0) return false;
  for (const brace of braces) {
    if (brace.id === member.id) continue;
    for (const joint of assembly.joints) {
      if (joint.memberIds.includes(member.id) && joint.memberIds.includes(brace.id)) return true;
    }
    for (const end of ["a", "b"] as MemberEnd[]) {
      const p = endPoint(member, end);
      if (!p) continue;
      for (const be of ["a", "b"] as MemberEnd[]) {
        const bp = endPoint(brace, be);
        if (bp && endsCoincide(p, bp)) return true;
      }
    }
    for (const s of supportsOf(assembly)) {
      if (s.memberId === member.id && s.kind === "member" && s.otherMemberId === brace.id) return true;
      if (s.memberId === brace.id && s.kind === "member" && s.otherMemberId === member.id) return true;
    }
  }
  return false;
}

function jointIsSliding(joint: JointInstance): boolean {
  return (joint.tags ?? []).some((tag) => String(tag).toLowerCase() === "sliding");
}

function checkUnsupported(assembly: Assembly): StabilityIssue[] {
  const out: StabilityIssue[] = [];
  for (const member of assembly.members) {
    const aHeld = endIsHeld(assembly, member, "a");
    const bHeld = endIsHeld(assembly, member, "b");
    if (!aHeld && !bHeld) {
      out.push({
        id: `unsupported-${member.id}`,
        code: "unsupported",
        severity: "error",
        message: `Member ${memberLabel(member)} is unsupported at both ends (not a building stamp).`,
        memberIds: [member.id],
      });
    }
  }
  return out;
}

function checkCantilever(assembly: Assembly): StabilityIssue[] {
  const out: StabilityIssue[] = [];
  for (const member of assembly.members) {
    if (isBrace(member)) continue;
    const aHeld = endIsHeld(assembly, member, "a");
    const bHeld = endIsHeld(assembly, member, "b");
    // Exactly one free end → cantilever candidate.
    if (aHeld === bHeld) continue;
    const thickness = thicknessOf(member);
    const length = lengthOf(member);
    if (thickness <= 0 || length <= 0) continue;
    if (length <= CANTILEVER_SPAN_THICKNESS * thickness) continue;
    if (bracesTouching(assembly, member)) continue;
    out.push({
      id: `cantilever-${member.id}`,
      code: "cantilever",
      severity: "warning",
      message: `Member ${memberLabel(member)} cantilevers ${Math.round(length)} mm beyond ${CANTILEVER_SPAN_THICKNESS}× its ${Math.round(thickness)} mm thickness with no brace (not a building stamp).`,
      memberIds: [member.id],
    });
  }
  return out;
}

function checkJointRole(assembly: Assembly): StabilityIssue[] {
  const out: StabilityIssue[] = [];
  for (const joint of assembly.joints) {
    const role = String(joint.structuralRole ?? "").toLowerCase();
    if (role !== "post-base") continue;
    if (!jointIsSliding(joint)) continue;
    out.push({
      id: `joint-role-${joint.id}`,
      code: "joint-role",
      severity: "error",
      message: `Sliding joint ${joint.id} is assigned as a post base (not a building stamp).`,
      memberIds: [...joint.memberIds],
    });
  }
  return out;
}

/**
 * Sliding joint used as the only support of a post → mechanism warning.
 */
function checkMechanism(assembly: Assembly): StabilityIssue[] {
  const out: StabilityIssue[] = [];
  const posts = assembly.members.filter(isPost);
  for (const post of posts) {
    const supports = supportsOf(assembly).filter((s) => s.memberId === post.id);
    const slidingJoints = assembly.joints.filter(
      (j) => j.memberIds.includes(post.id) && jointIsSliding(j),
    );
    if (slidingJoints.length === 0) continue;

    const hasSolidSupport = supports.some((s) => s.kind === "support" || s.kind === "wall");
    const nonSlidingJoints = assembly.joints.filter(
      (j) => j.memberIds.includes(post.id) && !jointIsSliding(j) && j.memberIds.length >= 2,
    );
    if (hasSolidSupport || nonSlidingJoints.length > 0) continue;

    const joint = slidingJoints[0]!;
    out.push({
      id: `mechanism-${post.id}-${joint.id}`,
      code: "mechanism",
      severity: "warning",
      message: `Post ${memberLabel(post)} is held only by sliding joint ${joint.id} (not a building stamp).`,
      memberIds: [post.id, ...joint.memberIds.filter((id) => id !== post.id)],
    });
  }
  return out;
}

function checkContinuumOverUtilization(assembly: Assembly): StabilityIssue[] {
  const rows = assembly.continuumOverUtilization ?? [];
  if (rows.length === 0) return [];
  const maxUtilization = rows.reduce((best, row) => Math.max(best, row.utilization), 0);
  const rounded = Math.round(maxUtilization * 1000) / 1000;
  return [
    {
      id: "continuum-over-utilized",
      code: "continuum-over-utilized",
      severity: "warning",
      message: `Continuum mesh utilization ${rounded} exceeds 1 (not a building stamp).`,
      memberIds: rows.map((row) => row.elementId),
    },
  ];
}

/**
 * Geometric stability issues for a frame Assembly, plus continuum over-utilization warnings.
 * Severity: error for unsupported and joint-role; warning for cantilever, mechanism, and continuum-over-utilized.
 * Messages always note this is not a building stamp.
 *
 * @param assembly Frame to check
 * @param waivers Optional waiver list (defaults to assembly.stabilityWaivers)
 */
export function stabilityIssues(
  assembly: Assembly,
  waivers?: StabilityWaiver[],
): StabilityIssue[] {
  const issues: StabilityIssue[] = [
    ...checkUnsupported(assembly),
    ...checkJointRole(assembly),
    ...checkCantilever(assembly),
    ...checkMechanism(assembly),
    ...checkContinuumOverUtilization(assembly),
  ];
  return applyWaivers(issues, waivers ?? (assembly.stabilityWaivers as StabilityWaiver[] | undefined));
}

/**
 * Store a written waiver reason for one stability warning on the assembly.
 * Empty reason is refused. Errors cannot be waived here — host enforces that too.
 * A waiver is not a building stamp and does not approve the frame.
 */
export function assemblyWithStabilityWaiver(
  assembly: Assembly,
  issueId: string,
  reason: string,
): Assembly {
  const id = issueId.trim();
  if (!id) throw new Error("A waiver needs an issue id.");
  const trimmed = reason.trim();
  if (!trimmed) {
    throw new Error("A stability waiver needs a written reason. This is not a building stamp.");
  }
  if (trimmed.length > 2000) throw new Error("A waiver reason is too long.");

  const issues = stabilityIssues(assembly, undefined);
  const issue = issues.find((row) => row.id === id);
  if (!issue) throw new Error(`Unknown stability issue: ${id}`);
  if (issue.severity === "error") {
    throw new Error("Stability errors cannot be waived. This is not a building stamp.");
  }

  const current = (assembly.stabilityWaivers ?? []) as StabilityWaiver[];
  const next = [...current.filter((item) => item.issueId !== id), { issueId: id, reason: trimmed }];
  return { ...assembly, stabilityWaivers: next };
}

/** Member ids named by unwaived stability issues (for 3D tint). */
export function stabilityTintMemberIds(issues: StabilityIssue[]): string[] {
  const ids = new Set<string>();
  for (const issue of issues) {
    if (issue.waived) continue;
    for (const mid of issue.memberIds) ids.add(mid);
  }
  return [...ids];
}

/** Highest unwaived severity for a member (error wins). */
export function stabilityTintSeverity(
  issues: StabilityIssue[],
  memberId: string,
): StabilityIssue["severity"] | null {
  let severity: StabilityIssue["severity"] | null = null;
  for (const issue of issues) {
    if (issue.waived || !issue.memberIds.includes(memberId)) continue;
    if (issue.severity === "error") return "error";
    severity = "warning";
  }
  return severity;
}
