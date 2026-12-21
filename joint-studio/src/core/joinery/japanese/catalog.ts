import { getJointType, registerJointType, upsertJointType } from "../registry.js";
import type { JointType } from "../types.js";
import { ariHozoSashi } from "./ariHozoSashi.js";
import { ariKake } from "./ariKake.js";
import { bookInventoryById } from "./bookInventory.js";
import { igetaShikuchi } from "./igetaShikuchi.js";
import { kanawaTsugi } from "./kanawaTsugi.js";
import { koshikakeKamatsugi } from "./koshikakeKamatsugi.js";
import { okkakeDaisenTsugi } from "./okkakeDaisenTsugi.js";
import { encodedJapaneseJoints } from "./encodeFromBook.js";
import { plannedJapaneseJoints } from "./planned.js";
import { sanpouShikuchi } from "./sanpouShikuchi.js";
import { saoshachiTsugi } from "./saoshachiTsugi.js";

export const implementedJapaneseJoints: JointType[] = [
  igetaShikuchi,
  sanpouShikuchi,
  saoshachiTsugi,
  ariHozoSashi,
  koshikakeKamatsugi,
  kanawaTsugi,
  ariKake,
  okkakeDaisenTsugi,
  ...encodedJapaneseJoints,
].map(withInventoryAssembly);

/** Stamp assembly open axis / note from the book inventory onto an implemented type. */
function withInventoryAssembly(type: JointType): JointType {
  const entry = bookInventoryById(type.meta.id);
  if (!entry) return type;
  return {
    ...type,
    meta: {
      ...type.meta,
      assemblyOpen: entry.assemblyOpen,
      assemblyNote: entry.assemblyNote,
      // Prefer inventory description only when the type still has a thin stub text.
      description: type.meta.description || entry.description,
    },
  };
}

let seeded = false;

/** Idempotent — safe to call from HostSession / tests. Skips ids already ingested. */
export function ensureJapaneseJoineryRegistered(): void {
  if (seeded) return;
  for (const t of [...implementedJapaneseJoints, ...plannedJapaneseJoints]) {
    if (getJointType(t.meta.id)) {
      // Keep an ingested implementation; do not downgrade to the seed stub.
      if (t.meta.status === "planned") continue;
      upsertJointType(t);
    } else {
      registerJointType(t);
    }
  }
  seeded = true;
}

/** Test helper */
export function resetJapaneseJoinerySeedFlag(): void {
  seeded = false;
}
