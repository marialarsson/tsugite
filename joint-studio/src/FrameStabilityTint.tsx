import type { Assembly, StabilityIssue } from "@joint-studio/core";
import { stabilityTintMemberIds } from "@joint-studio/core";

/**
 * Draws frame members with end coordinates and tints those named by stability issues.
 * Lengths are millimetres; positions are converted to the joint-studio metre scale (/1000).
 */
export function FrameStabilityTint({
  assembly,
  issues,
}: {
  assembly: Assembly;
  issues: StabilityIssue[];
}) {
  const tinted = new Set(stabilityTintMemberIds(issues));
  const severityByMember = new Map<string, "error" | "warning">();
  for (const issue of issues) {
    if (issue.waived) continue;
    for (const id of issue.memberIds) {
      const prev = severityByMember.get(id);
      if (issue.severity === "error" || !prev) severityByMember.set(id, issue.severity);
    }
  }

  const members = assembly.members.filter((m) => m.endAMm && m.endBMm);
  if (members.length === 0) return null;

  return (
    <group raycast={() => null}>
      {members.map((member) => {
        const a = member.endAMm!;
        const b = member.endBMm!;
        const mid: [number, number, number] = [
          (a[0] + b[0]) / 2000,
          (a[1] + b[1]) / 2000,
          (a[2] + b[2]) / 2000,
        ];
        const dx = (b[0] - a[0]) / 1000;
        const dy = (b[1] - a[1]) / 1000;
        const dz = (b[2] - a[2]) / 1000;
        const length = Math.sqrt(dx * dx + dy * dy + dz * dz) || 0.001;
        const thickness = Math.max((member.thicknessMm ?? 100) / 1000, 0.04);
        const flagged = tinted.has(member.id);
        const severity = severityByMember.get(member.id);
        const color =
          flagged && severity === "error"
            ? "#c0392b"
            : flagged && severity === "warning"
              ? "#d4a017"
              : "#8b6914";
        // Orient a Y-up box along the member axis.
        const dir: [number, number, number] = [dx / length, dy / length, dz / length];
        const quat = quatAlignY(dir);
        return (
          <mesh
            key={member.id}
            position={mid}
            quaternion={quat}
            userData={{ memberId: member.id, stabilityTint: flagged }}
          >
            <boxGeometry args={[thickness, length, thickness]} />
            <meshStandardMaterial
              color={color}
              transparent
              opacity={flagged ? 0.92 : 0.55}
              emissive={flagged ? color : "#000000"}
              emissiveIntensity={flagged ? 0.35 : 0}
            />
          </mesh>
        );
      })}
    </group>
  );
}

/** Quaternion that rotates +Y onto `dir` (unit vector). */
function quatAlignY(dir: [number, number, number]): [number, number, number, number] {
  const [x, y, z] = dir;
  const ax = -z;
  const ay = 0;
  const az = x;
  const axisLen = Math.sqrt(ax * ax + ay * ay + az * az);
  const dot = y; // +Y · dir
  if (axisLen < 1e-8) {
    // Parallel or anti-parallel to Y
    if (dot > 0) return [0, 0, 0, 1];
    return [1, 0, 0, 0];
  }
  const angle = Math.acos(Math.max(-1, Math.min(1, dot)));
  const s = Math.sin(angle / 2) / axisLen;
  return [ax * s, ay * s, az * s, Math.cos(angle / 2)];
}
