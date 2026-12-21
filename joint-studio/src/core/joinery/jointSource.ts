/**
 * Ingest a book-backed joint source note under woodstruct/references/joints/.
 * No plate images. Missing citation → no registration.
 */

import { upsertJointType } from "./registry.js";
import { dim, faceLayout, rect } from "./marking.js";
import { assignRoles, minCrossSectionMm, roundMm } from "./stock.js";
import type {
  AdaptJointInput,
  AdaptedJointLayout,
  JointType,
  SourceCitation,
} from "./types.js";

export interface JointSourceNote {
  id: string;
  tradition: "european" | "japanese" | "korean";
  author: string;
  title: string;
  pages: string;
  minThicknessMm: number;
  maxThicknessMm: number;
  minLengthMm: number;
  ratios: Record<string, string>;
  stockRoles: Array<"male" | "female">;
}

export function parseJointSourceMarkdown(id: string, markdown: string): JointSourceNote | null {
  const field = (name: string): string | undefined => {
    const match = markdown.match(new RegExp(`^-\\s*${name}:\\s*(.+)$`, "mi"));
    return match?.[1]?.trim();
  };
  const tradition = field("tradition") as JointSourceNote["tradition"] | undefined;
  const author = field("author");
  const title = field("title");
  const pages = field("pages");
  const minThicknessMm = Number(field("minThicknessMm"));
  const maxThicknessMm = Number(field("maxThicknessMm"));
  const minLengthMm = Number(field("minLengthMm"));
  if (!tradition || !author || !title || !pages) return null;
  if (![author, title, pages].every((value) => value.length > 0)) return null;
  if (!Number.isFinite(minThicknessMm) || !Number.isFinite(maxThicknessMm) || !Number.isFinite(minLengthMm)) {
    return null;
  }
  const ratios: Record<string, string> = {};
  for (const line of markdown.split("\n")) {
    const match = line.match(/^-\s*([a-zA-Z][a-zA-Z0-9]*)\s*=\s*(.+)$/);
    if (match) ratios[match[1]!] = match[2]!.trim();
  }
  if (Object.keys(ratios).length === 0) return null;
  return {
    id,
    tradition,
    author,
    title,
    pages,
    minThicknessMm,
    maxThicknessMm,
    minLengthMm,
    ratios,
    stockRoles: ["male", "female"],
  };
}

export function buildJointTypeFromSource(note: JointSourceNote): JointType {
  const citation: SourceCitation = {
    kind: "book",
    title: note.title,
    author: note.author,
    note: `pages ${note.pages}; ratios from woodstruct/references/joints/${note.id}.md`,
  };
  const family =
    note.tradition === "japanese"
      ? "japanese-parametric"
      : note.tradition === "european"
        ? "european-shop"
        : "tsugite-voxel";
  const style = note.tradition;
  const category =
    note.id.includes("ari-kake") || note.id.includes("dovetail")
      ? ("dovetail" as const)
      : note.id.includes("shikuchi")
        ? ("shikuchi" as const)
        : note.tradition === "european"
          ? ("mortise" as const)
          : ("tsugite" as const);
  return {
    meta: {
      id: note.id,
      family,
      style,
      nameEn: note.id.replace(/^jp-/, "").replace(/-/g, " "),
      nameJa: note.id,
      category,
      memberCount: 2,
      status: "implemented",
      description: `Book-backed joint from ${note.title}. Legal thickness ${note.minThicknessMm}–${note.maxThicknessMm} mm.`,
      sources: [citation],
      stockRoles: note.stockRoles,
      minStockMm: note.minThicknessMm,
      maxStockMm: note.maxThicknessMm,
    },
    adaptToStock(input: AdaptJointInput): AdaptedJointLayout {
      return adaptFromNote(note, citation, input);
    },
  };
}

/**
 * Register from a source note only when adapt passes at two legal sections
 * and fails outside the range with an issue.
 */
export function ingestJointSourceFromMarkdown(id: string, markdown: string): {
  ok: boolean;
  reason?: string;
  metaId?: string;
} {
  const note = parseJointSourceMarkdown(id, markdown);
  if (!note) return { ok: false, reason: "missing-citation" };
  if (note.id !== id) return { ok: false, reason: "id-mismatch" };
  const type = buildJointTypeFromSource(note);
  const thin = type.adaptToStock({
    stock: [
      { id: "a", widthMm: note.minThicknessMm - 10, thicknessMm: note.minThicknessMm - 10, lengthMm: note.minLengthMm },
      { id: "b", widthMm: note.minThicknessMm - 10, thicknessMm: note.minThicknessMm - 10, lengthMm: note.minLengthMm },
    ],
  });
  if (!thin.issues?.some((issue) => issue.id === "stock-too-thin" || issue.id === "stock-too-short")) {
    return { ok: false, reason: "thin-stock-not-refused" };
  }
  const a = type.adaptToStock({
    stock: [
      { id: "a", widthMm: note.minThicknessMm, thicknessMm: note.minThicknessMm, lengthMm: note.minLengthMm },
      { id: "b", widthMm: note.minThicknessMm, thicknessMm: note.minThicknessMm, lengthMm: note.minLengthMm },
    ],
  });
  const b = type.adaptToStock({
    stock: [
      { id: "a", widthMm: note.maxThicknessMm, thicknessMm: note.maxThicknessMm, lengthMm: note.minLengthMm + 200 },
      { id: "b", widthMm: note.maxThicknessMm, thicknessMm: note.maxThicknessMm, lengthMm: note.minLengthMm + 200 },
    ],
  });
  if (a.issues?.length || b.issues?.length) return { ok: false, reason: "legal-range-failed" };
  const scaleKey =
    a.resolvedParamsMm.spliceLengthMm != null
      ? "spliceLengthMm"
      : a.resolvedParamsMm.overlapMm != null
        ? "overlapMm"
        : "neckWidthMm";
  if (a.resolvedParamsMm[scaleKey] === b.resolvedParamsMm[scaleKey]) {
    return { ok: false, reason: "sections-not-scaled" };
  }
  upsertJointType(type);
  return { ok: true, metaId: type.meta.id };
}

function adaptFromNote(
  note: JointSourceNote,
  citation: SourceCitation,
  input: AdaptJointInput,
): AdaptedJointLayout {
  const pieces = assignRoles(input.stock, note.stockRoles);
  const thickness = roundMm(Math.min(...pieces.map(minCrossSectionMm)));
  const length = roundMm(Math.min(...pieces.map((p) => p.lengthMm)));
  const issues: Array<{ id: string; message: string }> = [];
  if (thickness < note.minThicknessMm || thickness > note.maxThicknessMm) {
    issues.push({
      id: thickness < note.minThicknessMm ? "stock-too-thin" : "stock-too-thick",
      message: `Stock ${thickness} mm is outside ${note.minThicknessMm}–${note.maxThicknessMm} mm. Geometry is not squashed.`,
    });
  }
  if (length < note.minLengthMm) {
    issues.push({
      id: "stock-too-short",
      message: `Stock length ${length} mm is shorter than ${note.minLengthMm} mm. Geometry is not squashed.`,
    });
  }
  if (issues.length > 0) {
    return {
      jointTypeId: note.id,
      family: "japanese-parametric",
      resolvedParamsMm: { thicknessMm: thickness, lengthMm: length },
      pieces: [],
      notes: [],
      sources: [citation],
      issues,
    };
  }
  const resolved: Record<string, number> = {
    thicknessMm: thickness,
    lengthMm: length,
  };
  for (const [key, expr] of Object.entries(note.ratios)) {
    resolved[`${key}Mm`] = roundMm(evalRatio(expr, thickness, length));
  }
  if (resolved.leewayMm != null) resolved.leewayMm = Math.max(0.1, resolved.leewayMm);
  const neckWidth = resolved.neckWidthMm ?? roundMm(thickness / 3);
  const seatDepth = resolved.seatDepthMm ?? resolved.halfDepthMm ?? roundMm(thickness / 2);
  const spliceLength = resolved.spliceLengthMm ?? resolved.overlapMm ?? roundMm(thickness * 4);
  const gooseneckRise = resolved.gooseneckRiseMm ?? resolved.middleDropMm ?? roundMm(thickness / 4);
  return {
    jointTypeId: note.id,
    family: "japanese-parametric",
    resolvedParamsMm: {
      ...resolved,
      neckWidthMm: neckWidth,
      seatDepthMm: seatDepth,
      spliceLengthMm: spliceLength,
      gooseneckRiseMm: gooseneckRise,
      leewayMm: resolved.leewayMm ?? Math.max(0.1, thickness * 0.02),
    },
    pieces: pieces.map((p) => ({
      stockId: p.id,
      role: p.role!,
      faces: [
        faceLayout(
          "face-width",
          [length, thickness],
          [
            rect(0, thickness - seatDepth, spliceLength, seatDepth, {
              label: p.role === "male" ? "male seat / tongue" : "female pocket",
              depthMm: p.role === "female" ? seatDepth : undefined,
            }),
            rect(spliceLength * 0.35, gooseneckRise, neckWidth, thickness / 3, {
              label: "lock / neck",
            }),
          ],
          [dim("neck", neckWidth), dim("seat", seatDepth), dim("splice", spliceLength)],
        ),
      ],
    })),
    notes: [`Ratios from ${note.title}, pages ${note.pages}.`],
    sources: [citation],
  };
}

function evalRatio(expr: string, thickness: number, length: number): number {
  const maxMatch = expr.match(/^max\s*\(\s*([\d.]+)\s*,\s*(.+)\s*\)$/i);
  if (maxMatch) return Math.max(Number(maxMatch[1]), evalRatio(maxMatch[2]!.trim(), thickness, length));
  const tokens = expr
    .replace(/thickness/g, String(thickness))
    .replace(/length/g, String(length))
    .trim();
  // thickness * 75 / 105  →  "105 * 75 / 105"
  const mulDiv = tokens.match(/^([\d.]+)\s*\*\s*([\d.]+)\s*\/\s*([\d.]+)$/);
  if (mulDiv) return (Number(mulDiv[1]) * Number(mulDiv[2])) / Number(mulDiv[3]);
  const mul = tokens.match(/^([\d.]+)\s*\*\s*([\d.]+)$/);
  if (mul) return Number(mul[1]) * Number(mul[2]);
  const div = tokens.match(/^([\d.]+)\s*\/\s*([\d.]+)$/);
  if (div) return Number(div[1]) / Number(div[2]);
  const n = Number(tokens);
  return Number.isFinite(n) ? n : thickness / 3;
}
