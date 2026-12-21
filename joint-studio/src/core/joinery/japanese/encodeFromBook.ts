/**
 * Build implemented JointType instances from bookEncodings + bookInventory.
 */
import { dim, faceLayout, rect } from "../marking.js";
import { buildJointTypeFromSource, parseJointSourceMarkdown } from "../jointSource.js";
import { assignRoles, defaultLeewayMm, minCrossSectionMm, roundMm } from "../stock.js";
import type { AdaptJointInput, AdaptedJointLayout, JointType } from "../types.js";
import { BOOK_ENCODINGS, type BookEncoding } from "./bookEncodings.js";
import { bookInventoryById } from "./bookInventory.js";

function markdownFor(enc: BookEncoding): string {
  const ratios =
    enc.ratioExprs ??
    Object.fromEntries(
      Object.entries(enc.atRef).map(([key, value]) => {
        const name = key.replace(/Mm$/, "");
        const ref = enc.refThicknessMm ?? 105;
        if (name === "halfDepth" || value === ref / 2) {
          return [name, "thickness / 2"];
        }
        return [name, `thickness * ${value} / ${ref}`];
      }),
    );
  const ratioLines = Object.entries(ratios)
    .map(([k, v]) => `- ${k} = ${v}`)
    .join("\n");
  return `# ${enc.id}

- tradition: japanese
- author: ${enc.author}
- title: ${enc.title}
- pages: ${enc.pages}
- minThicknessMm: ${enc.minThicknessMm}
- maxThicknessMm: ${enc.maxThicknessMm}
- minLengthMm: ${enc.minLengthMm}

## Ratios

Provenance: ${enc.provenance}. Solid family: ${enc.solidFamily}.

${ratioLines}

## Stock roles

- male
- female
`;
}

function stampMeta(type: JointType, enc: BookEncoding): JointType {
  const inv = bookInventoryById(enc.id);
  const threeWay = enc.solidFamily === "three-way";
  return {
    ...type,
    meta: {
      ...type.meta,
      style: "japanese",
      nameEn: inv?.nameEn ?? type.meta.nameEn,
      nameJa: inv?.nameJa ?? type.meta.nameJa,
      category: inv?.category ?? type.meta.category,
      memberCount: threeWay ? 3 : (inv?.memberCount ?? 2),
      stockRoles: threeWay
        ? ["x-bar", "y-bar", "z-bar"]
        : (inv?.stockRoles ?? ["male", "female"]),
      description: inv?.description ?? type.meta.description,
      assemblyOpen: inv?.assemblyOpen,
      assemblyNote: inv?.assemblyNote,
      status: "implemented",
      minStockMm: enc.minThicknessMm,
      maxStockMm: enc.maxThicknessMm,
    },
  };
}

function threeWayAdapt(enc: BookEncoding, id: string) {
  return (input: AdaptJointInput): AdaptedJointLayout => {
    const pieces = assignRoles(input.stock, ["x-bar", "y-bar", "z-bar"]);
    const governing = Math.min(...pieces.map(minCrossSectionMm));
    const size = roundMm(input.overrides?.sizeMm ?? governing);
    if (size < enc.minThicknessMm || size > enc.maxThicknessMm) {
      return {
        jointTypeId: id,
        family: "japanese-parametric",
        resolvedParamsMm: { sizeMm: size, thicknessMm: size },
        pieces: [],
        notes: [],
        sources: [],
        issues: [
          {
            id: size < enc.minThicknessMm ? "stock-too-thin" : "stock-too-thick",
            message: `Stock ${size} mm outside ${enc.minThicknessMm}–${enc.maxThicknessMm} mm.`,
          },
        ],
      };
    }
    const leeway = roundMm(input.overrides?.leewayMm ?? defaultLeewayMm(size, 0.03));
    const finger = roundMm(size / 3);
    const half = roundMm(size / 2);
    return {
      jointTypeId: id,
      family: "japanese-parametric",
      resolvedParamsMm: {
        sizeMm: size,
        thicknessMm: size,
        leewayMm: leeway,
        fingerMm: finger,
        halfMm: half,
        neckWidthMm: finger,
      },
      pieces: pieces.map((p) => ({
        stockId: p.id,
        role: p.role!,
        faces: [
          faceLayout(
            "end-a",
            [size, size],
            [rect(0, 0, finger, finger, { depthMm: size, label: "finger" })],
            [dim("size", size), dim("finger", finger)],
          ),
        ],
      })),
      notes: [`Ratios from ${enc.title}, pages ${enc.pages}.`],
      sources: [
        {
          kind: "book",
          title: enc.title,
          author: enc.author,
          note: `pages ${enc.pages}`,
        },
      ],
    };
  };
}

function encodeOne(enc: BookEncoding): JointType {
  if (enc.solidFamily === "three-way") {
    const inv = bookInventoryById(enc.id);
    return {
      meta: {
        id: enc.id,
        family: "japanese-parametric",
        style: "japanese",
        nameEn: inv?.nameEn ?? enc.id,
        nameJa: inv?.nameJa ?? "",
        category: inv?.category ?? "shikuchi",
        memberCount: 3,
        status: "implemented",
        description: inv?.description ?? enc.pages,
        sources: [
          {
            kind: "book",
            title: enc.title,
            author: enc.author,
            note: `pages ${enc.pages}`,
          },
        ],
        stockRoles: ["x-bar", "y-bar", "z-bar"],
        minStockMm: enc.minThicknessMm,
        maxStockMm: enc.maxThicknessMm,
        assemblyOpen: inv?.assemblyOpen,
        assemblyNote: inv?.assemblyNote,
      },
      adaptToStock: threeWayAdapt(enc, enc.id),
    };
  }

  const note = parseJointSourceMarkdown(enc.id, markdownFor(enc));
  if (!note) throw new Error(`Failed to parse encoding for ${enc.id}`);
  return stampMeta(buildJointTypeFromSource(note), enc);
}

/** All inventory joints encoded from book ratio tables (not the eight hand modules). */
export const encodedJapaneseJoints: JointType[] = BOOK_ENCODINGS.map(encodeOne);

export function encodingSolidFamily(id: string): string | undefined {
  return BOOK_ENCODINGS.find((e) => e.id === id)?.solidFamily;
}
