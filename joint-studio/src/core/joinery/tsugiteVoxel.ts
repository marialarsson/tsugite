import type { AdaptJointInput, AdaptedJointLayout, JointType } from "./types.js";

/**
 * Existing Tsugite voxel joint — geometry lives on JointParams / HostSession.
 * Registered so the catalog can list it alongside Japanese types.
 */
export const tsugiteVoxelJoint: JointType = {
  meta: {
    id: "tsugite-voxel",
    family: "tsugite-voxel",
    style: "voxel",
    nameEn: "Tsugite Voxel Joint",
    nameJa: "継手（ボクセル）",
    category: "voxel",
    memberCount: 2,
    status: "implemented",
    description:
      "Interactive voxel / height-field interlocking joint (phase-1 studio). Edit via HostSession.",
    sources: [
      {
        kind: "internal",
        title: "Tsugite UIST 2020 / WoodStruct phase 1",
        url: "http://www.ma-la.com/tsugite.html",
      },
    ],
    stockRoles: ["male", "female"],
  },

  adaptToStock(_input: AdaptJointInput): AdaptedJointLayout {
    throw new Error(
      "tsugite-voxel uses HostSession height fields; call setTimberDims / evaluate instead of adaptToStock",
    );
  },
};
