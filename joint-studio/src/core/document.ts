import { formatTimberCode, syncMemberTimberCodes } from "./timberIds.js";
import { parseTsu } from "./tsu.js";
import { DEFAULT_TIMBER_DIM_MM } from "./galleryLimits.js";
import { defaultFab, type Assembly, type JointParams, type Member } from "./types.js";

export function assemblyFromJointParams(params: JointParams, name = "Untitled"): Assembly {
  const members: Member[] = syncMemberTimberCodes(
    Array.from({ length: params.timberCount }, (_, i) => {
      const code = formatTimberCode(i, params.timberCount);
      return {
        id: `member-${code}`,
        label: code,
        sectionId: "default-square",
        materialId: "default-wood",
      };
    }),
  );

  return {
    schemaVersion: 1,
    name,
    units: "mm",
    members,
    joints: [
      {
        id: "joint-0",
        typeId: "tsugite-voxel",
        memberIds: members.map((m) => m.id),
        params,
      },
    ],
    supports: [],
    loadCases: [],
  };
}

export function importTsuToAssembly(text: string, name = "Imported"): Assembly {
  return assemblyFromJointParams(parseTsu(text), name);
}

export function primaryJoint(assembly: Assembly): JointParams {
  const joint = assembly.joints[0];
  if (!joint) throw new Error("Assembly has no joints");
  return joint.params;
}

export function serializeAssembly(assembly: Assembly): string {
  return `${JSON.stringify(assembly, null, 2)}\n`;
}

export function parseAssemblyJson(text: string): Assembly {
  const data = JSON.parse(text) as Assembly;
  if (data.schemaVersion !== 1) {
    throw new Error(`Unsupported schemaVersion: ${String((data as { schemaVersion?: unknown }).schemaVersion)}`);
  }
  if (!Array.isArray(data.joints) || data.joints.length === 0) {
    throw new Error("Assembly JSON missing joints");
  }
  return data;
}

/** A new joint, the same one a fresh session starts with. */
export function defaultAssembly(): Assembly {
  const params: JointParams = {
    slidingAxis: 2,
    timberCount: 2,
    resolution: 3,
    angleDeg: 0,
    timberDimsMm: [DEFAULT_TIMBER_DIM_MM, DEFAULT_TIMBER_DIM_MM, DEFAULT_TIMBER_DIM_MM],
    fixedSides: [
      [{ ax: 2, dir: 0 }],
      [{ ax: 2, dir: 1 }],
    ],
    heightFields: [
      [
        [1, 1, 1],
        [1, 2, 1],
        [1, 1, 1],
      ],
    ],
    fab: defaultFab(),
  };
  return assemblyFromJointParams(params, "Untitled");
}
