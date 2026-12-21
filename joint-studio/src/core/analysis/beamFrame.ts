/**
 * Small-displacement Euler-Bernoulli beam frame.
 * Lengths are millimetres, forces are newtons, stress is N/mm².
 * The ratio against `referenceStrengthMpa` is not a Eurocode check and not a building stamp.
 */

import { solveLinearSystem } from "./linearSolve.js";
import { beamPropertiesFromMaterial } from "./materialCharacteristics.js";

export const BEAM_FRAME_NOT_A_STAMP =
  "Elastic stress divided by the reference strength on the member. Not a design check and not a building stamp.";

export const FRAME_BEAM_SOLVER_ID = "frame-beam";

export interface BeamNode {
  id: string;
  xMm: number;
  yMm: number;
  zMm: number;
}

export interface BeamMember {
  id: string;
  nodeA: string;
  nodeB: string;
  /** Size along the member's local z axis, millimetres. */
  widthMm: number;
  /** Size along the member's local y axis, millimetres. */
  depthMm: number;
  /**
   * Layer id (`solid-wood`, `timber-frame`) or a concrete mark (`concrete-M300`).
   * When set, modulus and reference strength come from that material unless overridden.
   */
  materialId?: string;
  /** Young's modulus, N/mm². Overrides the material when set. */
  elasticModulusMpa?: number;
  /** Shear modulus, N/mm². Used for torsion stiffness. Overrides the material when set. */
  shearModulusMpa?: number;
  /**
   * Denominator for the stress ratio, N/mm².
   * Overrides the material when set. Timber uses fm,k. Concrete uses fck.
   */
  referenceStrengthMpa?: number;
  /** Uniform load in the local +y direction, N/mm. Omit for none. */
  lineLoadLocalYNperMm?: number;
}

export interface BeamSupport {
  nodeId: string;
  fixUx: boolean;
  fixUy: boolean;
  fixUz: boolean;
  fixRx: boolean;
  fixRy: boolean;
  fixRz: boolean;
}

export interface BeamNodalLoad {
  nodeId: string;
  fxN?: number;
  fyN?: number;
  fzN?: number;
  mxNmm?: number;
  myNmm?: number;
  mzNmm?: number;
}

export interface BeamFrameModel {
  nodes: BeamNode[];
  members: BeamMember[];
  supports: BeamSupport[];
  loads: BeamNodalLoad[];
}

export interface BeamNodeDisplacement {
  nodeId: string;
  uxMm: number;
  uyMm: number;
  uzMm: number;
  rxRad: number;
  ryRad: number;
  rzRad: number;
}

export interface BeamReaction {
  nodeId: string;
  fxN: number;
  fyN: number;
  fzN: number;
  mxNmm: number;
  myNmm: number;
  mzNmm: number;
}

export interface BeamMemberResult {
  memberId: string;
  /** Tension positive, newtons. */
  axialForceN: number;
  /** Larger-magnitude end moment about local y, N·mm. */
  momentYNmm: number;
  /** Larger-magnitude end moment about local z, N·mm. */
  momentZNmm: number;
  axialStressMpa: number;
  bendingStressMpa: number;
  /** Larger of |axial| and bending stress, divided by the member reference strength. */
  utilization: number;
  /** Where the modulus and reference strength came from, when a material supplied them. */
  characteristicsSource?: string;
}

export interface BeamFrameResult {
  /** True when the linear system solved. This is not approval of the frame. */
  ok: true;
  /** True when every member utilization is at most 1. Still not a building stamp. */
  passed: boolean;
  maxUtilization: number;
  notABuildingStamp: true;
  message: string;
  nodes: BeamNodeDisplacement[];
  reactions: BeamReaction[];
  members: BeamMemberResult[];
}

interface Axes {
  lengthMm: number;
  ex: number[];
  ey: number[];
  ez: number[];
}

function cross(a: number[], b: number[]): number[] {
  return [
    (a[1] ?? 0) * (b[2] ?? 0) - (a[2] ?? 0) * (b[1] ?? 0),
    (a[2] ?? 0) * (b[0] ?? 0) - (a[0] ?? 0) * (b[2] ?? 0),
    (a[0] ?? 0) * (b[1] ?? 0) - (a[1] ?? 0) * (b[0] ?? 0),
  ];
}

function memberAxes(a: BeamNode, b: BeamNode): Axes {
  const dx = b.xMm - a.xMm;
  const dy = b.yMm - a.yMm;
  const dz = b.zMm - a.zMm;
  const lengthMm = Math.hypot(dx, dy, dz);
  if (!(lengthMm > 1e-9)) throw new Error("zero-length-member");
  const ex = [dx / lengthMm, dy / lengthMm, dz / lengthMm];
  const ref = Math.abs(ex[1] ?? 0) < 0.9 ? [0, 1, 0] : [0, 0, 1];
  const rawZ = cross(ex, ref);
  const zLen = Math.hypot(rawZ[0] ?? 0, rawZ[1] ?? 0, rawZ[2] ?? 0);
  if (!(zLen > 0)) throw new Error("zero-length-member");
  const ez = [(rawZ[0] ?? 0) / zLen, (rawZ[1] ?? 0) / zLen, (rawZ[2] ?? 0) / zLen];
  const ey = cross(ez, ex);
  return { lengthMm, ex, ey, ez };
}

/** Local 12×12 stiffness. Order per end: u, v, w, θx, θy, θz. */
export function localBeamStiffness(lengthMm: number, ea: number, eiy: number, eiz: number, gj: number): number[][] {
  const L = lengthMm;
  const L2 = L * L;
  const L3 = L2 * L;
  const k = Array.from({ length: 12 }, () => new Array<number>(12).fill(0));
  const put = (i: number, j: number, value: number) => {
    k[i]![j] = value;
    if (i !== j) k[j]![i] = value;
  };
  put(0, 0, ea / L);
  put(0, 6, -ea / L);
  put(6, 6, ea / L);
  put(3, 3, gj / L);
  put(3, 9, -gj / L);
  put(9, 9, gj / L);
  put(1, 1, 12 * eiz / L3);
  put(1, 5, 6 * eiz / L2);
  put(1, 7, -12 * eiz / L3);
  put(1, 11, 6 * eiz / L2);
  put(5, 5, 4 * eiz / L);
  put(5, 7, -6 * eiz / L2);
  put(5, 11, 2 * eiz / L);
  put(7, 7, 12 * eiz / L3);
  put(7, 11, -6 * eiz / L2);
  put(11, 11, 4 * eiz / L);
  put(2, 2, 12 * eiy / L3);
  put(2, 4, -6 * eiy / L2);
  put(2, 8, -12 * eiy / L3);
  put(2, 10, -6 * eiy / L2);
  put(4, 4, 4 * eiy / L);
  put(4, 8, 6 * eiy / L2);
  put(4, 10, 2 * eiy / L);
  put(8, 8, 12 * eiy / L3);
  put(8, 10, 6 * eiy / L2);
  put(10, 10, 4 * eiy / L);
  return k;
}

function transformation(axes: Axes): number[][] {
  const rows = [axes.ex, axes.ey, axes.ez];
  const t = Array.from({ length: 12 }, () => new Array<number>(12).fill(0));
  for (let block = 0; block < 4; block++) {
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) t[block * 3 + r]![block * 3 + c] = rows[r]![c] ?? 0;
    }
  }
  return t;
}

function multiply(a: number[][], b: number[][]): number[][] {
  const n = a.length;
  const m = b[0]?.length ?? 0;
  const p = b.length;
  const out = Array.from({ length: n }, () => new Array<number>(m).fill(0));
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < p; k++) {
      const aik = a[i]![k] ?? 0;
      if (aik === 0) continue;
      for (let j = 0; j < m; j++) out[i]![j] = (out[i]![j] ?? 0) + aik * (b[k]![j] ?? 0);
    }
  }
  return out;
}

function transpose(a: number[][]): number[][] {
  const rows = a.length;
  const cols = a[0]?.length ?? 0;
  const out = Array.from({ length: cols }, () => new Array<number>(rows).fill(0));
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) out[j]![i] = a[i]![j] ?? 0;
  }
  return out;
}

function matVec(matrix: number[][], vector: number[]): number[] {
  return matrix.map((row) => row.reduce((sum, value, index) => sum + value * (vector[index] ?? 0), 0));
}

function requireFinite(value: number, code: string): void {
  if (!Number.isFinite(value)) throw new Error(code);
}

function sectionProps(member: BeamMember & {
  elasticModulusMpa: number;
  shearModulusMpa: number;
  referenceStrengthMpa: number;
}): { area: number; iy: number; iz: number; j: number } {
  const { widthMm, depthMm, elasticModulusMpa, shearModulusMpa, referenceStrengthMpa } = member;
  requireFinite(widthMm, "non-positive-section");
  requireFinite(depthMm, "non-positive-section");
  requireFinite(elasticModulusMpa, "non-positive-section");
  requireFinite(shearModulusMpa, "non-positive-section");
  requireFinite(referenceStrengthMpa, "non-positive-section");
  if (!(widthMm > 0) || !(depthMm > 0) || !(elasticModulusMpa > 0) || !(shearModulusMpa > 0) || !(referenceStrengthMpa > 0)) {
    throw new Error("non-positive-section");
  }
  const area = widthMm * depthMm;
  const iz = (widthMm * depthMm ** 3) / 12;
  const iy = (depthMm * widthMm ** 3) / 12;
  const longSide = Math.max(widthMm, depthMm);
  const shortSide = Math.min(widthMm, depthMm);
  const ratio = shortSide / longSide;
  const j = longSide * shortSide ** 3 * (1 / 3 - 0.21 * ratio * (1 - ratio ** 4 / 12));
  return { area, iy, iz, j };
}

/**
 * Fill modulus and reference strength from the material when the member does not override them.
 */
export function memberWithCharacteristics(member: BeamMember): BeamMember & {
  elasticModulusMpa: number;
  shearModulusMpa: number;
  referenceStrengthMpa: number;
  characteristicsSource?: string;
} {
  const needsMaterial =
    member.elasticModulusMpa == null || member.shearModulusMpa == null || member.referenceStrengthMpa == null;
  const fromMaterial = needsMaterial && member.materialId ? beamPropertiesFromMaterial(member.materialId) : null;
  const elasticModulusMpa = member.elasticModulusMpa ?? fromMaterial?.elasticModulusMpa;
  const shearModulusMpa = member.shearModulusMpa ?? fromMaterial?.shearModulusMpa;
  const referenceStrengthMpa = member.referenceStrengthMpa ?? fromMaterial?.referenceStrengthMpa;
  if (elasticModulusMpa == null || shearModulusMpa == null || referenceStrengthMpa == null) {
    throw new Error(member.materialId ? "material-characteristics-unconfirmed" : "non-positive-section");
  }
  return {
    ...member,
    elasticModulusMpa,
    shearModulusMpa,
    referenceStrengthMpa,
    ...(fromMaterial ? { characteristicsSource: fromMaterial.source } : {}),
  };
}

/**
 * Solve a beam frame. Supports and loads are whatever the caller supplies.
 * Throws `singular-frame` when the supports do not hold the frame still.
 */
export function solveBeamFrame(model: BeamFrameModel): BeamFrameResult {
  if (!model.nodes?.length || !model.members?.length) throw new Error("beam-model-required");
  const nodeIndex = new Map<string, number>();
  for (const node of model.nodes) {
    if (nodeIndex.has(node.id)) throw new Error("duplicate-node");
    requireFinite(node.xMm, "bad-coordinate");
    requireFinite(node.yMm, "bad-coordinate");
    requireFinite(node.zMm, "bad-coordinate");
    nodeIndex.set(node.id, nodeIndex.size);
  }
  const nDof = model.nodes.length * 6;
  const fixed = new Array<boolean>(nDof).fill(false);
  const supported = new Set<string>();
  for (const support of model.supports) {
    const index = nodeIndex.get(support.nodeId);
    if (index === undefined) throw new Error("unknown-node");
    if (supported.has(support.nodeId)) throw new Error("duplicate-support");
    supported.add(support.nodeId);
    const base = index * 6;
    const flags = [support.fixUx, support.fixUy, support.fixUz, support.fixRx, support.fixRy, support.fixRz];
    flags.forEach((hold, offset) => {
      if (hold) fixed[base + offset] = true;
    });
  }
  const applied = new Array<number>(nDof).fill(0);
  for (const load of model.loads) {
    const index = nodeIndex.get(load.nodeId);
    if (index === undefined) throw new Error("unknown-node");
    const base = index * 6;
    const parts = [load.fxN ?? 0, load.fyN ?? 0, load.fzN ?? 0, load.mxNmm ?? 0, load.myNmm ?? 0, load.mzNmm ?? 0];
    parts.forEach((value, offset) => {
      requireFinite(value, "bad-load");
      applied[base + offset] = (applied[base + offset] ?? 0) + value;
    });
  }

  const prepared: Array<{
    member: BeamMember & {
      elasticModulusMpa: number;
      shearModulusMpa: number;
      referenceStrengthMpa: number;
      characteristicsSource?: string;
    };
    props: ReturnType<typeof sectionProps>;
    axes: Axes;
    dof: number[];
    localK: number[][];
    globalK: number[][];
    localEq: number[];
  }> = [];

  for (const raw of model.members) {
    const member = memberWithCharacteristics(raw);
    const aIndex = nodeIndex.get(member.nodeA);
    const bIndex = nodeIndex.get(member.nodeB);
    if (aIndex === undefined || bIndex === undefined) throw new Error("unknown-node");
    if (!member.id) throw new Error("beam-model-required");
    const props = sectionProps(member);
    const axes = memberAxes(model.nodes[aIndex]!, model.nodes[bIndex]!);
    const localK = localBeamStiffness(
      axes.lengthMm,
      member.elasticModulusMpa * props.area,
      member.elasticModulusMpa * props.iy,
      member.elasticModulusMpa * props.iz,
      member.shearModulusMpa * props.j,
    );
    const t = transformation(axes);
    const globalK = multiply(transpose(t), multiply(localK, t));
    const localEq = new Array<number>(12).fill(0);
    const q = member.lineLoadLocalYNperMm ?? 0;
    requireFinite(q, "bad-load");
    if (q !== 0) {
      const L = axes.lengthMm;
      localEq[1] = (q * L) / 2;
      localEq[5] = (q * L * L) / 12;
      localEq[7] = (q * L) / 2;
      localEq[11] = -(q * L * L) / 12;
      const globalEq = matVec(transpose(t), localEq);
      for (let i = 0; i < 6; i++) {
        applied[aIndex * 6 + i] = (applied[aIndex * 6 + i] ?? 0) + (globalEq[i] ?? 0);
        applied[bIndex * 6 + i] = (applied[bIndex * 6 + i] ?? 0) + (globalEq[6 + i] ?? 0);
      }
    }
    prepared.push({
      member,
      props,
      axes,
      dof: [
        ...Array.from({ length: 6 }, (_, i) => aIndex * 6 + i),
        ...Array.from({ length: 6 }, (_, i) => bIndex * 6 + i),
      ],
      localK,
      globalK,
      localEq,
    });
  }

  const freeIndex = new Array<number>(nDof).fill(-1);
  let nFree = 0;
  for (let dof = 0; dof < nDof; dof++) {
    if (!fixed[dof]) freeIndex[dof] = nFree++;
  }
  const kFree = Array.from({ length: nFree }, () => new Array<number>(nFree).fill(0));
  const rhs = new Array<number>(nFree).fill(0);
  for (let dof = 0; dof < nDof; dof++) {
    const row = freeIndex[dof] ?? -1;
    if (row >= 0) rhs[row] = applied[dof] ?? 0;
  }
  for (const item of prepared) {
    item.dof.forEach((gi, i) => {
      const row = freeIndex[gi] ?? -1;
      if (row < 0) return;
      item.dof.forEach((gj, j) => {
        const col = freeIndex[gj] ?? -1;
        if (col < 0) return;
        kFree[row]![col] = (kFree[row]![col] ?? 0) + (item.globalK[i]![j] ?? 0);
      });
    });
  }

  const freeDisp = solveLinearSystem(kFree, rhs);
  const displacement = new Array<number>(nDof).fill(0);
  for (let dof = 0; dof < nDof; dof++) {
    const row = freeIndex[dof] ?? -1;
    if (row >= 0) displacement[dof] = freeDisp[row] ?? 0;
  }

  const internal = new Array<number>(nDof).fill(0);
  const memberResults: BeamMemberResult[] = [];
  for (const item of prepared) {
    const uGlobal = item.dof.map((dof) => displacement[dof] ?? 0);
    const t = transformation(item.axes);
    const uLocal = matVec(t, uGlobal);
    const fLocal = matVec(item.localK, uLocal).map((value, index) => value - (item.localEq[index] ?? 0));
    const fGlobal = matVec(transpose(t), matVec(item.localK, uLocal));
    item.dof.forEach((dof, index) => {
      internal[dof] = (internal[dof] ?? 0) + (fGlobal[index] ?? 0);
    });
    const axial = ((fLocal[6] ?? 0) - (fLocal[0] ?? 0)) / 2;
    const endMy = [fLocal[4] ?? 0, fLocal[10] ?? 0];
    const endMz = [fLocal[5] ?? 0, fLocal[11] ?? 0];
    const momentY = endMy.reduce((best, value) => (Math.abs(value) > Math.abs(best) ? value : best), 0);
    const momentZ = endMz.reduce((best, value) => (Math.abs(value) > Math.abs(best) ? value : best), 0);
    const axialStress = axial / item.props.area;
    const bendY = (Math.abs(momentY) * (item.member.widthMm / 2)) / item.props.iy;
    const bendZ = (Math.abs(momentZ) * (item.member.depthMm / 2)) / item.props.iz;
    const bendingStress = Math.max(bendY, bendZ);
    const utilization = Math.max(Math.abs(axialStress), bendingStress) / item.member.referenceStrengthMpa;
    memberResults.push({
      memberId: item.member.id,
      axialForceN: axial,
      momentYNmm: momentY,
      momentZNmm: momentZ,
      axialStressMpa: axialStress,
      bendingStressMpa: bendingStress,
      utilization,
      ...(item.member.characteristicsSource ? { characteristicsSource: item.member.characteristicsSource } : {}),
    });
  }

  const reactions: BeamReaction[] = [];
  for (const support of model.supports) {
    const index = nodeIndex.get(support.nodeId)!;
    const base = index * 6;
    const reaction = (offset: number) => (internal[base + offset] ?? 0) - (applied[base + offset] ?? 0);
    reactions.push({
      nodeId: support.nodeId,
      fxN: reaction(0),
      fyN: reaction(1),
      fzN: reaction(2),
      mxNmm: reaction(3),
      myNmm: reaction(4),
      mzNmm: reaction(5),
    });
  }

  const nodes: BeamNodeDisplacement[] = model.nodes.map((node, index) => {
    const base = index * 6;
    return {
      nodeId: node.id,
      uxMm: displacement[base] ?? 0,
      uyMm: displacement[base + 1] ?? 0,
      uzMm: displacement[base + 2] ?? 0,
      rxRad: displacement[base + 3] ?? 0,
      ryRad: displacement[base + 4] ?? 0,
      rzRad: displacement[base + 5] ?? 0,
    };
  });
  const maxUtilization = memberResults.reduce((best, member) => Math.max(best, member.utilization), 0);
  return {
    ok: true,
    passed: maxUtilization <= 1,
    maxUtilization,
    notABuildingStamp: true,
    message: BEAM_FRAME_NOT_A_STAMP,
    nodes,
    reactions,
    members: memberResults,
  };
}
