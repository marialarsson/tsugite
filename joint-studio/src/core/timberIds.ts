import type { Assembly, Member } from "./types.js";

/**
 * Human-readable timber identity for house-scale models.
 *
 * Format: `T-042`
 * - Prefix `T` = timber / member (spoken “tee”)
 * - Hyphen chunks for quick scanning on tags and in the viewport
 * - Decimal index, 1-based, zero-padded (width grows with assembly size)
 *
 * Designed so a crew can call out IDs over noise (“tee zero four two”)
 * without colliding with overlay colors. Machine `Member.id` stays separate.
 */
export function formatTimberCode(index0: number, memberCount: number): string {
  if (index0 < 0) throw new Error(`timber index out of range: ${index0}`);
  const n = Math.max(1, memberCount);
  const width = n >= 1000 ? 4 : n >= 100 ? 3 : 2;
  return `T-${String(index0 + 1).padStart(width, "0")}`;
}

export function parseTimberCode(code: string): number | null {
  const m = /^T-(\d+)$/i.exec(code.trim());
  if (!m) return null;
  const n = Number(m[1]);
  if (!Number.isInteger(n) || n < 1) return null;
  return n - 1;
}

export interface TimberIdentity {
  /** Index within the current joint (0-based) */
  timberIndex: number;
  /** Stable machine id */
  memberId: string;
  /** Human call-sign, e.g. T-01 */
  code: string;
  /** Optional longer name; defaults to code */
  label: string;
}

/** Identities for every member in the assembly (house-wide). */
export function timberIdentities(assembly: Assembly): TimberIdentity[] {
  const n = assembly.members.length;
  return assembly.members.map((m, i) => identityFromMember(m, i, n));
}

/** Identities for members of the primary joint, in timber order. */
export function jointTimberIdentities(assembly: Assembly): TimberIdentity[] {
  const joint = assembly.joints[0];
  if (!joint) return [];
  const n = assembly.members.length;
  return joint.memberIds.map((mid, timberIndex) => {
    const mi = assembly.members.findIndex((m) => m.id === mid);
    const member = mi >= 0 ? assembly.members[mi] : undefined;
    const globalIndex = mi >= 0 ? mi : timberIndex;
    if (member) return { ...identityFromMember(member, globalIndex, n), timberIndex };
    return {
      timberIndex,
      memberId: mid,
      code: formatTimberCode(globalIndex, Math.max(n, timberIndex + 1)),
      label: formatTimberCode(globalIndex, Math.max(n, timberIndex + 1)),
    };
  });
}

function identityFromMember(m: Member, index0: number, memberCount: number): TimberIdentity {
  const code = isTimberCode(m.label)
    ? m.label.toUpperCase()
    : formatTimberCode(index0, memberCount);
  return {
    timberIndex: index0,
    memberId: m.id,
    code,
    label: m.label && !isTimberCode(m.label) ? m.label : code,
  };
}

function isTimberCode(s: string): boolean {
  return /^T-\d+$/i.test(s.trim());
}

/** Assign / refresh human codes on members after count changes. */
export function syncMemberTimberCodes(members: Member[]): Member[] {
  const n = members.length;
  return members.map((m, i) => {
    const code = formatTimberCode(i, n);
    const keepCustom = m.label && !isTimberCode(m.label) && !/^member-/i.test(m.id);
    return {
      ...m,
      id: m.id.startsWith("member-") ? `member-${code}` : m.id,
      label: keepCustom ? m.label : code,
    };
  });
}
