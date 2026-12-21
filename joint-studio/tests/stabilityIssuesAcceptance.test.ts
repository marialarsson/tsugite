/**
 * Narrow-gate coverage for epic 33 (geometric stability).
 * Four acceptance cases + StructuralSolver stub + host waiver refusal.
 */
import { describe, expect, it } from "vitest";
import {
  HostSession,
  defaultFab,
  ensureStructuralSolverRegistry,
  requireStructuralSolver,
  stabilityIssues,
  type Assembly,
  type JointParams,
} from "../src/core/index.js";

function emptyParams(): JointParams {
  return {
    slidingAxis: 2,
    timberCount: 2,
    resolution: 3,
    angleDeg: 0,
    timberDimsMm: [100, 100, 100],
    fixedSides: [[{ ax: 2, dir: 0 }], [{ ax: 2, dir: 1 }]],
    heightFields: [
      [
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
      ],
    ],
    fab: defaultFab(),
  };
}

/** Two posts + beam with ends on posts; posts marked supported → no unsupported. */
function supportedPortal(): Assembly {
  const params = emptyParams();
  return {
    schemaVersion: 1,
    name: "Supported portal",
    units: "mm",
    members: [
      {
        id: "post-a",
        label: "Post A",
        sectionId: "100x100",
        materialId: "wood",
        role: "post",
        thicknessMm: 100,
        lengthMm: 2400,
        endAMm: [0, 0, 0],
        endBMm: [0, 2400, 0],
      },
      {
        id: "post-b",
        label: "Post B",
        sectionId: "100x100",
        materialId: "wood",
        role: "post",
        thicknessMm: 100,
        lengthMm: 2400,
        endAMm: [3000, 0, 0],
        endBMm: [3000, 2400, 0],
      },
      {
        id: "beam-1",
        label: "Beam 1",
        sectionId: "100x200",
        materialId: "wood",
        role: "beam",
        thicknessMm: 100,
        lengthMm: 3000,
        endAMm: [0, 2400, 0],
        endBMm: [3000, 2400, 0],
      },
    ],
    joints: [
      {
        id: "j-a",
        typeId: "tsugite-voxel",
        memberIds: ["post-a", "beam-1"],
        memberEnds: ["b", "a"],
        params,
      },
      {
        id: "j-b",
        typeId: "tsugite-voxel",
        memberIds: ["post-b", "beam-1"],
        memberEnds: ["b", "b"],
        params,
      },
    ],
    supports: [
      { id: "s-a", memberId: "post-a", end: "a", kind: "support" },
      { id: "s-b", memberId: "post-b", end: "a", kind: "support" },
    ],
    loadCases: [],
  };
}

/** Beam with one end free and cantilever longer than four thicknesses. */
function cantileverBeam(): Assembly {
  const params = emptyParams();
  return {
    schemaVersion: 1,
    name: "Cantilever",
    units: "mm",
    members: [
      {
        id: "post-1",
        label: "Post 1",
        sectionId: "100x100",
        materialId: "wood",
        role: "post",
        thicknessMm: 100,
        lengthMm: 2400,
      },
      {
        id: "beam-cant",
        label: "Beam Cant",
        sectionId: "50x100",
        materialId: "wood",
        role: "beam",
        thicknessMm: 50,
        lengthMm: 250,
      },
    ],
    joints: [
      {
        id: "j-cant",
        typeId: "tsugite-voxel",
        memberIds: ["post-1", "beam-cant"],
        memberEnds: ["b", "a"],
        params,
      },
    ],
    supports: [{ id: "s-1", memberId: "post-1", end: "a", kind: "support" }],
    loadCases: [],
  };
}

/** Sliding joint assigned as a post base. */
function slidingPostBase(): Assembly {
  const params = emptyParams();
  return {
    schemaVersion: 1,
    name: "Sliding post base",
    units: "mm",
    members: [
      {
        id: "post-slide",
        label: "Post Slide",
        sectionId: "100x100",
        materialId: "wood",
        role: "post",
        thicknessMm: 100,
        lengthMm: 2400,
      },
      {
        id: "sill-1",
        label: "Sill",
        sectionId: "100x100",
        materialId: "wood",
        role: "beam",
        thicknessMm: 100,
        lengthMm: 600,
      },
    ],
    joints: [
      {
        id: "j-slide-base",
        typeId: "tsugite-voxel",
        memberIds: ["post-slide", "sill-1"],
        memberEnds: ["a", "a"],
        tags: ["sliding"],
        structuralRole: "post-base",
        params,
      },
    ],
    supports: [],
    loadCases: [],
  };
}

describe("stability issues acceptance (epic 33)", () => {
  it("reports no unsupported for a supported portal", () => {
    const issues = stabilityIssues(supportedPortal());
    expect(issues.some((issue) => issue.code === "unsupported")).toBe(false);
    expect(new HostSession(supportedPortal()).stabilityIssues().some((i) => i.code === "unsupported")).toBe(
      false,
    );
  });

  it("names a cantilever longer than four thicknesses", () => {
    const issues = stabilityIssues(cantileverBeam());
    const cant = issues.find((issue) => issue.code === "cantilever");
    expect(cant).toBeDefined();
    expect(cant!.memberIds).toContain("beam-cant");
    expect(cant!.severity).toBe("warning");
    expect(cant!.message).toMatch(/not a building stamp/i);
  });

  it("raises joint-role as an error for a sliding post base", () => {
    const issues = stabilityIssues(slidingPostBase());
    const role = issues.find((issue) => issue.code === "joint-role");
    expect(role).toBeDefined();
    expect(role!.severity).toBe("error");
    expect(role!.message).toMatch(/not a building stamp/i);
    expect(role!.memberIds).toEqual(expect.arrayContaining(["post-slide", "sill-1"]));
  });

  it("throws not-implemented from StructuralSolver.solve()", () => {
    ensureStructuralSolverRegistry();
    const solver = requireStructuralSolver("not-implemented");
    expect(() => solver.solve({ memberIds: ["post-a"] })).toThrow("not-implemented");
    const host = new HostSession();
    expect(() => host.runStructuralSolver()).toThrow("not-implemented");
  });

  it("waives a warning with a reason and refuses an empty reason", () => {
    const host = new HostSession(cantileverBeam());
    const cant = host.stabilityIssues().find((issue) => issue.code === "cantilever")!;
    expect(() => host.waiveStabilityIssue(cant.id, "  ")).toThrow(/written reason|building stamp/i);
    const next = host.waiveStabilityIssue(cant.id, "Temporary scaffold only.");
    const row = next.find((issue) => issue.id === cant.id)!;
    expect(row.waived).toBe(true);
    expect(row.waiveReason).toBe("Temporary scaffold only.");
    expect(row.message).toMatch(/not a building stamp/i);
  });
});
