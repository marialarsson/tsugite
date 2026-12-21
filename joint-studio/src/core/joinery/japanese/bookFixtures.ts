/**
 * Golden millimetre fixtures from Sumiyoshi & Matsui,
 * *Wood Joints in Classical Japanese Architecture* (scanned desk copy).
 * Ratios only — no plate images (epic 18).
 *
 * Reference section for all fixtures: 105 mm square (book test samples).
 * Scale to other legal thicknesses with `scaleFromRef`.
 */

export const SUMIYOSHI_REF_THICKNESS_MM = 105;

export interface SumiyoshiFixture {
  /** Book pages (English edition body). */
  pages: string;
  /** Legal square section range (mm). */
  minThicknessMm: number;
  maxThicknessMm: number;
  /** Absolute mm at 105 mm stock. */
  at105: Record<string, number>;
}

/** SPLICE 01 — Stepped dovetailed splice (Koshikake aritsugi). Pages 2–3. */
export const FIXTURE_STEPPED_DOVETAIL: SumiyoshiFixture = {
  pages: "2-3 (SPLICE 01)",
  minThicknessMm: 105,
  maxThicknessMm: 120,
  at105: {
    thicknessMm: 105,
    /** Total overlap of the splice. */
    overlapMm: 75,
    /** Length to the step shoulder before the dovetail flare. */
    stepLengthMm: 60,
    /** Dovetail length along the beam (75 − 60). */
    dovetailLengthMm: 15,
    /** Narrow neck of the dovetail (plan). */
    neckWidthMm: 30,
    /** Wide tail of the dovetail (plan). */
    tailWidthMm: 50,
    /** Half-depth seat (text: notched at half depth). */
    halfDepthMm: 52.5,
    /** Bottom lip shown on isometric. */
    lipMm: 15,
  },
};

/** SPLICE 02 — Stepped gooseneck (Koshikake kamatsugi). Pages 5–7. */
export const FIXTURE_GOOSENECK: SumiyoshiFixture = {
  pages: "5-7 (SPLICE 02)",
  /** Book prefers 150–200 mm; test drawings use 105 mm. */
  minThicknessMm: 105,
  maxThicknessMm: 200,
  at105: {
    thicknessMm: 105,
    /** Male tongue length along the beam. */
    tongueLengthMm: 150,
    neckWidthMm: 30,
    headWidthMm: 46,
    halfDepthMm: 52.5,
    seatDepthMm: 52.5,
    /** Tip seat + mid corridor + flare zone = 15 + 75 + 60 = 150. */
    tipMm: 15,
    midSegmentMm: 75,
    flareLengthMm: 60,
  },
};

/** SPLICE 03 — Okkake daisen tsugi. Pages 8–10. */
export const FIXTURE_OKKAKE: SumiyoshiFixture = {
  pages: "8-10 (SPLICE 03)",
  minThicknessMm: 105,
  maxThicknessMm: 120,
  at105: {
    thicknessMm: 105,
    /** Test sample splice length (≈ 3.39 × 105; book: 3–4 × width). */
    spliceLengthMm: 356,
    quarterMm: 89,
    rabbetMm: 15,
    drawPinMm: 15,
    halfDepthMm: 52.5,
    /** Rise of 1:20 over full splice (356 / 20). */
    slopeRiseMm: 17.8,
    /** Secondary step in vertical profile. */
    midStepMm: 37.5,
  },
};

/** SPLICE 04 — Kanawa tsugi. Pages 11–13. */
export const FIXTURE_KANAWA: SumiyoshiFixture = {
  pages: "11-13 (SPLICE 04)",
  minThicknessMm: 105,
  maxThicknessMm: 120,
  at105: {
    thicknessMm: 105,
    spliceLengthMm: 356,
    halfSpliceMm: 178,
    rabbetMm: 15,
    drawPinMm: 15,
    halfDepthMm: 52.5,
    slopeRiseMm: 17.8,
    /** Gap opened by axial shift for the single centre pin (≈ pin + clearance). */
    axialGapMm: 20,
  },
};

/** Scale a fixture value from the 105 mm reference to `thicknessMm`. */
export function scaleFromRef(valueAt105: number, thicknessMm: number): number {
  return (valueAt105 * thicknessMm) / SUMIYOSHI_REF_THICKNESS_MM;
}

/** All resolved mm for a fixture at the given stock thickness. */
export function fixtureParamsMm(
  fixture: SumiyoshiFixture,
  thicknessMm: number,
): Record<string, number> {
  const out: Record<string, number> = { thicknessMm };
  for (const [key, value] of Object.entries(fixture.at105)) {
    if (key === "thicknessMm") continue;
    out[key] = Math.round(scaleFromRef(value, thicknessMm) * 10) / 10;
  }
  return out;
}
