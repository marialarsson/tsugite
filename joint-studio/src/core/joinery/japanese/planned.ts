/**
 * Planned Japanese joints — one catalog card per book-inventory row that is
 * not yet implemented. Solids/ratios come later; assembly open axis is set now.
 */
import type { AdaptJointInput, AdaptedJointLayout, JointType, SourceCitation } from "../types.js";
import {
  JAPANESE_BOOK_INVENTORY,
  citationForBook,
  type BookJointEntry,
} from "./bookInventory.js";

function plannedStub(entry: BookJointEntry): JointType {
  const sources: SourceCitation[] = entry.refs.map((ref) => {
    const base = citationForBook(ref.book);
    return {
      ...base,
      note: `${base.note ?? ""} § ${ref.section} (pp. ${ref.pages}). Planned — encode ratios before solids.`.trim(),
    };
  });
  return {
    meta: {
      id: entry.id,
      family: "japanese-parametric",
      style: "japanese",
      nameEn: entry.nameEn,
      nameJa: entry.nameJa,
      category: entry.category,
      memberCount: entry.memberCount,
      status: "planned",
      description: entry.description,
      sources,
      stockRoles: entry.stockRoles ?? ["male", "female"],
      assemblyOpen: entry.assemblyOpen,
      assemblyNote: entry.assemblyNote,
    },
    adaptToStock(_input: AdaptJointInput): AdaptedJointLayout {
      return {
        jointTypeId: entry.id,
        family: "japanese-parametric",
        resolvedParamsMm: {},
        pieces: [],
        notes: [entry.assemblyNote],
        sources,
        issues: [
          {
            id: "joint-not-encoded",
            message: `${entry.nameEn} is planned — encode ratios from ${entry.refs.map((r) => r.section).join(", ")} before it can be shown.`,
          },
        ],
      };
    },
  };
}

/** All book joints that are not yet implemented as solids. */
export const plannedJapaneseJoints: JointType[] = JAPANESE_BOOK_INVENTORY.filter(
  (e) => !e.implemented,
).map(plannedStub);
