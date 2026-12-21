/**
 * One shop line for version-1 kitchens (epic 16).
 * Frameless hardware is Blum-style geometry — not a brand CAD download and not a price list.
 */

export type ShopHardwareKind = "hinge" | "slide";
export type ShopPartMake = "bought";

export interface ShopHardwareFamily {
  id: "hinge-cup-35" | "slide-groove";
  kind: ShopHardwareKind;
  make: ShopPartMake;
  /** Visible pull material stays brass; cups and slides are bought metal. */
  label: string;
  /** Locked millimetre rules for this family. */
  geometry: Record<string, number>;
}

export interface ShopSolidSection {
  id: "sec-20x40" | "sec-40x40" | "sec-40x60" | "sec-60x60";
  /** Cross-section width in millimetres (the wider face). */
  widthMm: number;
  /** Cross-section thickness in millimetres. */
  thicknessMm: number;
}

export interface ShopLine {
  hardware: ShopHardwareFamily[];
  sections: ShopSolidSection[];
}

/** 35 mm cup, 45 mm from the top and bottom of the door, on the hinge side. */
export const HINGE_CUP_35: ShopHardwareFamily = {
  id: "hinge-cup-35",
  kind: "hinge",
  make: "bought",
  label: "35 mm cup hinge",
  geometry: {
    cupDiameterMm: 35,
    insetFromTopMm: 45,
    insetFromBottomMm: 45,
  },
};

/**
 * Groove in each cabinet side, 12.7 mm up from the drawer bottom,
 * plus one damper hole 10 mm diameter on the back of the drawer box.
 */
export const SLIDE_GROOVE: ShopHardwareFamily = {
  id: "slide-groove",
  kind: "slide",
  make: "bought",
  label: "Groove drawer slide",
  geometry: {
    grooveAboveBottomMm: 12.7,
    damperHoleDiameterMm: 10,
  },
};

export const SHOP_SOLID_SECTIONS: ShopSolidSection[] = [
  { id: "sec-20x40", widthMm: 40, thicknessMm: 20 },
  { id: "sec-40x40", widthMm: 40, thicknessMm: 40 },
  { id: "sec-40x60", widthMm: 60, thicknessMm: 40 },
  { id: "sec-60x60", widthMm: 60, thicknessMm: 60 },
];

export const SHOP_HARDWARE: ShopHardwareFamily[] = [HINGE_CUP_35, SLIDE_GROOVE];

export function listShopLine(): ShopLine {
  return {
    hardware: SHOP_HARDWARE.map((item) => ({ ...item, geometry: { ...item.geometry } })),
    sections: SHOP_SOLID_SECTIONS.map((item) => ({ ...item })),
  };
}

/** Match a solid-wood section by width × thickness. Order of axes is ignored. */
export function findSolidSection(widthMm: number, thicknessMm: number): ShopSolidSection | undefined {
  const a = Math.round(widthMm);
  const b = Math.round(thicknessMm);
  return SHOP_SOLID_SECTIONS.find(
    (section) =>
      (section.widthMm === a && section.thicknessMm === b) ||
      (section.widthMm === b && section.thicknessMm === a),
  );
}

/**
 * Check a solid member against the shop section table.
 * Unknown sizes raise `section-unknown` and are never resized.
 */
export function checkSolidSection(
  widthMm: number,
  thicknessMm: number,
):
  | { ok: true; section: ShopSolidSection }
  | { ok: false; issueId: "section-unknown"; message: string } {
  const section = findSolidSection(widthMm, thicknessMm);
  if (section) return { ok: true, section };
  return {
    ok: false,
    issueId: "section-unknown",
    message: `Solid section ${Math.round(widthMm)}×${Math.round(thicknessMm)} mm is not on the shop line. Use one of the four catalog sections.`,
  };
}
