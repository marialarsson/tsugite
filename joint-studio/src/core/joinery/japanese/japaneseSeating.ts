/**
 * How a Japanese catalog joint seats, and whether a pin, key, wedge, or plug
 * must leave before the timbers can move. A straight slide is only the path
 * when that is how the cut comes apart.
 */

import type { CatalogOpenAxis } from "../catalogPreviewMesh.js";
import { encodingSolidFamily } from "./encodeFromBook.js";
import { bookInventoryById } from "./bookInventory.js";

export type JapaneseLockKind = "pin" | "key" | "wedge" | "plug";

export interface JapaneseSeating {
  seat: CatalogOpenAxis;
  lock: JapaneseLockKind | null;
  lockCount: number;
}

const HAND: Record<string, JapaneseSeating> = {
  "jp-ari-kake": { seat: "drop", lock: null, lockCount: 0 },
  "jp-koshikake-kamatsugi": { seat: "drop", lock: null, lockCount: 0 },
  "jp-okkake-daisen-tsugi": { seat: "drop", lock: "pin", lockCount: 2 },
  "jp-kanawa-tsugi": { seat: "drop", lock: "pin", lockCount: 1 },
  "jp-ari-hozo-sashi": { seat: "drop", lock: null, lockCount: 0 },
  "jp-igeta-shikuchi": { seat: "explode3", lock: null, lockCount: 0 },
  "jp-sanpou-shikuchi": { seat: "explode3", lock: null, lockCount: 0 },
  "jp-saoshachi-tsugi": { seat: "y", lock: "key", lockCount: 2 },
};

function lockFor(id: string, family: string | undefined): { lock: JapaneseLockKind | null; lockCount: number } {
  if (family === "oblique-scarf-pin") {
    const onePin = id.includes("05") || id.includes("kanawa");
    return { lock: "pin", lockCount: onePin ? 1 : 2 };
  }
  if (family === "oblique-scarf-key") return { lock: "key", lockCount: 1 };
  if (family === "wedging") return { lock: "wedge", lockCount: 2 };
  if (family === "plug") return { lock: "plug", lockCount: id.includes("triple") ? 3 : 2 };
  if (family === "saoshachi-key") return { lock: "key", lockCount: 2 };
  if (id === "jp-sato-shachi-tsugi" || id === "jp-sumiyoshi-misc-01-ogami-stub-key") {
    return { lock: "key", lockCount: 1 };
  }
  if (id === "jp-sumiyoshi-splice-07-triple-faced-keyed" || id === "jp-sumiyoshi-splice-07-miyajima") {
    return { lock: "key", lockCount: 1 };
  }
  return { lock: null, lockCount: 0 };
}

function seatFor(id: string, family: string | undefined, inventorySeat: CatalogOpenAxis | undefined): CatalogOpenAxis {
  if (family === "three-way") return "explode3";
  if (family === "fan-tenon") return "drop";
  if (
    family === "drop-dovetail" ||
    family === "ari-kake" ||
    family === "koshikake" ||
    family === "gooseneck-column" ||
    family === "clam-column" ||
    family === "housed-tenon" ||
    family === "oblique-scarf-pin" ||
    family === "oblique-scarf-key" ||
    family === "isuka-scarf" ||
    family === "miyajima" ||
    family === "log-scarf"
  ) {
    return "drop";
  }
  if (family === "half-lap") {
    return id === "jp-sumiyoshi-misc-03-level" ? "x" : "drop";
  }
  return inventorySeat ?? "x";
}

/** Seating path for a Japanese catalog id, or null when the id is not Japanese. */
export function japaneseSeatingFor(jointTypeId: string): JapaneseSeating | null {
  if (!jointTypeId.startsWith("jp-")) return null;
  const hand = HAND[jointTypeId];
  if (hand) return hand;
  const family = encodingSolidFamily(jointTypeId);
  const inventory = bookInventoryById(jointTypeId);
  const { lock, lockCount } = lockFor(jointTypeId, family);
  return {
    seat: seatFor(jointTypeId, family, inventory?.assemblyOpen),
    lock,
    lockCount,
  };
}

/** True when this Japanese joint is an end-to-end splice rather than a crossing. */
export function japaneseJointIsSplice(jointTypeId: string): boolean {
  const entry = bookInventoryById(jointTypeId);
  if (!entry) return jointTypeId.includes("tsugi") || jointTypeId.includes("splice");
  return entry.category === "tsugite";
}
