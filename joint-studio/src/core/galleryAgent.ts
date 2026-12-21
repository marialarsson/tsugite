import { evaluateJoint, evaluateVoxelMatrix } from "./evaluate.js";
import { evaluationFailureReasons } from "./evaluationReasons.js";
import type { GalleryEntry } from "./gallery.js";
import { areaScores, compareRankedScores, meetsSaveStrength, minSaveStrength, type RankBy } from "./suggestions.js";
import type { Axis, EvaluationResult, FixedSide, JointParams } from "./types.js";
import { matFromFields } from "./voxels.js";
import { agentVoxelGridReason, agentVoxelResolution } from "./galleryRecommend.js";
import { RESOLUTION_MAX, RESOLUTION_MIN } from "./galleryLimits.js";

export const GALLERY_AGENT_REQUEST_VERSION = 1 as const;

/** Structured brief sent to any gallery agent (Cursor, HTTP sidecar, …). */
export interface GalleryAgentRequest {
  task: "propose_valid_joints";
  version: typeof GALLERY_AGENT_REQUEST_VERSION;
  topology: {
    timberCount: number;
    resolution: number;
    slidingAxis: Axis;
    fixedSides: FixedSide[][];
  };
  /** Why this voxel grid was chosen for the timber count. */
  voxelGrid: {
    size: number;
    reason: string;
  };
  currentHeightFields: number[][][];
  /** Starting joint the agent should improve (current editor / user template). */
  seed: {
    name: string;
    valid: boolean;
    failures: string[];
  };
  /** Joints already saved for this topology — the agent should try to beat them. */
  knownJoints: {
    count: number;
    bestStrength: number;
    heightFields: number[][][][];
  };
  rankBy: RankBy;
  limit: number;
  constraints: {
    heightFieldCount: number;
    heightFieldShape: [number, number];
    heightRange: [number, number];
    recommendedResolution: number;
    minStrength: number;
    mustEvaluateValid: true;
    connected: true;
    bridged: true;
    interlock: true;
    noChecker: true;
    noBreakable: true;
    fabDirectionOk: true;
  };
  /** Human-readable rules for prompt-style agents. */
  instructions: string;
}

export interface GalleryAgentProposal {
  heightFields: number[][][];
  note?: string;
}

export interface GalleryAgentResponse {
  proposals: GalleryAgentProposal[];
}

export interface IngestedGallery {
  entries: GalleryEntry[];
  /** Valid proposals in this round that meet the save-strength floor (including duplicates). */
  accepted: number;
  rejected: number;
  /** New unique joints added to the saved gallery. */
  added: number;
  /** Valid this round but already stored. */
  duplicates: number;
  /** Geometrically valid but below minSaveStrength — not saved. */
  tooWeak: number;
}

const INSTRUCTIONS = [
  "Propose distinct interlocking timber joints for this topology, starting from seed.currentHeightFields.",
  "heightFields has timberCount-1 matrices, each resolution×resolution.",
  "Values are integers from 0 through resolution (inclusive).",
  "Columns along the sliding axis are partitioned by these stacked heights.",
  "Every proposal MUST be a geometrically valid joint. The host rejects anything that fails:",
  "each timber connected to its fixed sides; T-timbers bridged; the assembly interlocks (no extra slide);",
  "no checkerboard voxel patterns; no breakable short-grain voxels; each middle timber has a fabricable milling direction.",
  "Read seed.failures and do not repeat those defects. Return only valid height fields.",
  "Return JSON only: { \"proposals\": [ { \"heightFields\": number[][][] } ] }.",
  "Do not score proposals. The host evaluates validity and only saves valid joints.",
].join(" ");

export function buildGalleryAgentRequest(
  params: JointParams,
  options: {
    rankBy?: RankBy;
    limit?: number;
    knownEntries?: GalleryEntry[];
    acceptAnyValid?: boolean;
    seedName?: string;
    seedEvaluation?: EvaluationResult;
  } = {},
): GalleryAgentRequest {
  const dim = params.resolution;
  const noc = params.timberCount;
  const recommended = agentVoxelResolution(noc);
  const limit = options.limit ?? 12;
  const known = options.knownEntries ?? [];
  const bestStrength = known.reduce((max, entry) => Math.max(max, entry.strengthScore), 0);
  const minStrength = minSaveStrength(dim);
  const acceptAnyValid = options.acceptAnyValid ?? (noc >= 5 && known.length === 0);
  const evaluation = options.seedEvaluation ?? evaluateJoint(params);
  const failures = evaluationFailureReasons(evaluation, noc);
  const seedName = options.seedName?.trim() || "current joint";
  return {
    task: "propose_valid_joints",
    version: GALLERY_AGENT_REQUEST_VERSION,
    topology: {
      timberCount: noc,
      resolution: dim,
      slidingAxis: params.slidingAxis,
      fixedSides: params.fixedSides,
    },
    voxelGrid: {
      size: dim,
      reason: agentVoxelGridReason(noc, dim),
    },
    currentHeightFields: params.heightFields,
    seed: {
      name: seedName,
      valid: evaluation.valid,
      failures,
    },
    knownJoints: {
      count: known.length,
      bestStrength,
      heightFields: known.slice(0, limit).map((entry) => entry.heightFields),
    },
    rankBy: options.rankBy ?? "strength",
    limit,
    constraints: {
      heightFieldCount: Math.max(0, noc - 1),
      heightFieldShape: [dim, dim],
      heightRange: [0, dim],
      recommendedResolution: recommended,
      minStrength,
      mustEvaluateValid: true,
      connected: true,
      bridged: true,
      interlock: true,
      noChecker: true,
      noBreakable: true,
      fabDirectionOk: true,
    },
    instructions: [
      INSTRUCTIONS,
      `Use a ${dim}×${dim} voxel grid: each height field is ${dim}×${dim} with integer values 0 through ${dim}.`,
      noc >= 4
        ? `For ${noc} timbers the realistic minimum grid is ${recommended}×${recommended}; coarser grids rarely produce valid interlocking joints.`
        : "",
      `Seed "${seedName}" is ${evaluation.valid ? "currently valid" : "currently invalid"}.`,
      failures.length > 0
        ? `Fix these failures and do not reintroduce them: ${failures.join("; ")}.`
        : "Keep the seed valid while improving strength.",
      known.length > 0
        ? `There are already ${known.length} valid joints saved for this topology (best strength ${bestStrength}). Propose different joints that score higher. Do not repeat knownJoints.heightFields.`
        : "",
      acceptAnyValid
        ? `This topology has no saved joints. Any geometrically valid interlocking joint is saved, even below the usual strength floor of ${minStrength}.`
        : `Only joints with strength (glue + friction area) at least ${minStrength} are saved; weaker valid joints are discarded.`,
    ]
      .filter(Boolean)
      .join(" "),
  };
}

/** Prompt wrapper for Cursor / any complete(prompt) agent. */
export function formatGalleryAgentPrompt(request: GalleryAgentRequest): string {
  return [
    request.instructions,
    "",
    "Request JSON:",
    JSON.stringify(request, null, 2),
  ].join("\n");
}

export function parseGalleryAgentResponse(raw: unknown): GalleryAgentResponse {
  const value = typeof raw === "string" ? parseJsonPayload(raw) : raw;
  if (!value || typeof value !== "object") {
    throw new Error("Gallery agent response is not an object");
  }
  const record = value as Record<string, unknown>;
  if (Array.isArray(record.proposals)) {
    return { proposals: record.proposals.map(asProposal) };
  }
  if (Array.isArray(value)) {
    return { proposals: value.map(asProposal) };
  }
  if (record.heightFields !== undefined) {
    return { proposals: [asProposal(record)] };
  }
  throw new Error("Gallery agent response is missing proposals");
}

/**
 * Evaluate agent height fields with the deterministic solver, drop invalids,
 * merge with any joints already saved for this topology, and rank by strength.
 */
export function ingestGalleryProposals(
  params: JointParams,
  proposals: GalleryAgentProposal[],
  rankBy: RankBy = "strength",
  existing: GalleryEntry[] = [],
  options: { minStrength?: number; acceptAnyValid?: boolean } = {},
): IngestedGallery {
  const floor = options.minStrength ?? minSaveStrength(params.resolution);
  const keep = (scores: { contactScore: number; frictionScore: number; strengthScore?: number }) => {
    if (options.acceptAnyValid) return true;
    return meetsSaveStrength(scores, params.resolution) && (scores.strengthScore ?? 0) >= floor;
  };
  const worthyExisting = existing.filter((entry) => keep(entry));
  const savedKeys = new Set(worthyExisting.map((entry) => JSON.stringify(entry.heightFields)));
  const considered = new Set(savedKeys);
  const out: GalleryEntry[] = worthyExisting.map((entry) => ({
    ...entry,
    heightFields: entry.heightFields,
  }));
  let accepted = 0;
  let rejected = 0;
  let added = 0;
  let duplicates = 0;
  let tooWeak = 0;

  for (const proposal of proposals) {
    if (!isWellFormedHeightFields(proposal.heightFields, params)) {
      rejected++;
      continue;
    }
    const key = JSON.stringify(proposal.heightFields);
    if (considered.has(key)) {
      if (savedKeys.has(key)) {
        accepted++;
        duplicates++;
      } else {
        tooWeak++;
      }
      continue;
    }
    const next = { ...params, heightFields: proposal.heightFields };
    const evaluation = evaluateVoxelMatrix(
      matFromFields(proposal.heightFields, params.slidingAxis),
      next,
    );
    if (!evaluation.valid) {
      rejected++;
      continue;
    }
    considered.add(key);
    const scores = areaScores(evaluation);
    if (!keep(scores)) {
      tooWeak++;
      continue;
    }
    savedKeys.add(key);
    accepted++;
    added++;
    out.push({
      id: `gal-${out.length}`,
      heightFields: proposal.heightFields,
      label: proposal.note?.trim() || `Valid ${out.length + 1}`,
      contactScore: scores.contactScore,
      frictionScore: scores.frictionScore,
      strengthScore: scores.strengthScore,
    });
  }

  return {
    entries: rankGalleryEntries(out, rankBy),
    accepted,
    rejected,
    added,
    duplicates,
    tooWeak,
  };
}

export function summarizeIngestedGallery(
  ingested: IngestedGallery,
  folder?: string | null,
): string {
  const total = ingested.entries.length;
  const where = folder ? ` in ${folder}` : "";
  const rejected = ingested.rejected ? ` · ${ingested.rejected} rejected` : "";
  const weak = ingested.tooWeak
    ? ` · ${ingested.tooWeak} too weak to save`
    : "";
  if (ingested.added > 0 && total > ingested.added) {
    return `Added ${ingested.added} new joint${ingested.added === 1 ? "" : "s"} · ${total} saved${where}${rejected}${weak} · ranked by strength.`;
  }
  if (ingested.added > 0) {
    return `Saved ${total} valid joint${total === 1 ? "" : "s"}${where}${rejected}${weak} · ranked by strength.`;
  }
  if (total > 0) {
    return `No stronger joints this round · ${total} still saved${where}${rejected}${weak}.`;
  }
  if (ingested.tooWeak && !ingested.rejected) {
    return `${ingested.tooWeak} valid but below the strength floor · nothing saved.`;
  }
  return ingested.rejected
    ? `0 valid · ${ingested.rejected} rejected${weak}`
    : "No valid joints returned.";
}

export function rankGalleryEntries(
  entries: GalleryEntry[],
  rankBy: RankBy = "strength",
): GalleryEntry[] {
  return [...entries]
    .sort((a, b) => compareRankedScores(a, b, rankBy))
    .map((e, i) => ({
      ...e,
      id: `gal-${i}`,
      label: `#${i + 1} · strength ${e.strengthScore} · glue ${e.contactScore} · fric ${e.frictionScore}`,
    }));
}

export function inferHeightFieldResolution(heightFields: unknown): number | null {
  if (!Array.isArray(heightFields) || !Array.isArray(heightFields[0])) return null;
  const dim = heightFields[0].length;
  if (!Number.isInteger(dim) || dim < RESOLUTION_MIN || dim > RESOLUTION_MAX) return null;
  return dim;
}

export function isWellFormedHeightFields(
  heightFields: unknown,
  params: Pick<JointParams, "timberCount" | "resolution">,
): heightFields is number[][][] {
  if (!Array.isArray(heightFields)) return false;
  if (heightFields.length !== params.timberCount - 1) return false;
  const dim = params.resolution;
  for (const field of heightFields) {
    if (!Array.isArray(field) || field.length !== dim) return false;
    for (const row of field) {
      if (!Array.isArray(row) || row.length !== dim) return false;
      for (const value of row) {
        if (!Number.isInteger(value) || value < 0 || value > dim) return false;
      }
    }
  }
  return true;
}

function asProposal(raw: unknown): GalleryAgentProposal {
  if (!raw || typeof raw !== "object") {
    throw new Error("Proposal is not an object");
  }
  const record = raw as Record<string, unknown>;
  if (!Array.isArray(record.heightFields)) {
    throw new Error("Proposal is missing heightFields");
  }
  return {
    heightFields: record.heightFields as number[][][],
    note: typeof record.note === "string" ? record.note : undefined,
  };
}

function parseJsonPayload(text: string): unknown {
  const trimmed = text.trim();
  const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fenced?.[1]?.trim() ?? trimmed;
  return JSON.parse(candidate);
}
