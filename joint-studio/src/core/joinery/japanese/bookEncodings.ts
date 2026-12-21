/**
 * Ratio encodings for every Japanese book-inventory joint that is not one of
 * the eight hand-built modules. Numbers come from Sumiyoshi & Matsui plates
 * (105 mm test samples unless noted) or Sato proportion rules. No plate images.
 */

export type SolidFamily =
  | "oblique-scarf-pin"
  | "oblique-scarf-key"
  | "cross-tenon"
  | "right-angle-tenon"
  | "housed-tenon"
  | "blind-box-tenon"
  | "isuka-scarf"
  | "miyajima"
  | "gooseneck-column"
  | "clam-column"
  | "axial-tenon"
  | "haunch-tenon"
  | "fan-tenon"
  | "drop-dovetail"
  | "wedging"
  | "plug"
  | "half-lap"
  | "three-way"
  | "saoshachi-key"
  | "ari-kake"
  | "koshikake"
  | "log-scarf";

export type EncodingProvenance =
  | "sumiyoshi-plate"
  | "sumiyoshi-family"
  | "sato-proportion"
  | "lestrrat";

export interface BookEncoding {
  id: string;
  solidFamily: SolidFamily;
  provenance: EncodingProvenance;
  author: string;
  title: string;
  pages: string;
  minThicknessMm: number;
  maxThicknessMm: number;
  minLengthMm: number;
  /**
   * Absolute mm at `refThicknessMm` (default 105).
   * Scaled linearly with stock thickness unless a ratio is an expression below.
   */
  refThicknessMm?: number;
  atRef: Record<string, number>;
  /** Extra ratio expressions evaluated by jointSource (optional overrides). */
  ratioExprs?: Record<string, string>;
}

const SUMI = {
  author: "Torashichi Sumiyoshi; Gengo Matsui",
  title: "Wood Joints in Classical Japanese Architecture",
} as const;

const SATO = {
  author: "Hideo Sato; Yasua Nakahara",
  title: "The Complete Japanese Joinery",
} as const;

function sumi(
  id: string,
  pages: string,
  solidFamily: SolidFamily,
  atRef: Record<string, number>,
  opts?: Partial<BookEncoding>,
): BookEncoding {
  return {
    id,
    solidFamily,
    provenance: opts?.provenance ?? "sumiyoshi-plate",
    ...SUMI,
    pages,
    minThicknessMm: opts?.minThicknessMm ?? 105,
    maxThicknessMm: opts?.maxThicknessMm ?? 120,
    minLengthMm: opts?.minLengthMm ?? 400,
    refThicknessMm: opts?.refThicknessMm ?? 105,
    atRef,
    ratioExprs: opts?.ratioExprs,
  };
}

function sato(
  id: string,
  pages: string,
  solidFamily: SolidFamily,
  atRef: Record<string, number>,
  opts?: Partial<BookEncoding>,
): BookEncoding {
  return {
    id,
    solidFamily,
    provenance: "sato-proportion",
    ...SATO,
    pages,
    minThicknessMm: opts?.minThicknessMm ?? 60,
    maxThicknessMm: opts?.maxThicknessMm ?? 200,
    minLengthMm: opts?.minLengthMm ?? 300,
    refThicknessMm: opts?.refThicknessMm ?? 105,
    atRef,
    ratioExprs: opts?.ratioExprs,
  };
}

/**
 * Encodings for inventory rows that are not the eight dedicated modules.
 * Keys: bookInventory id.
 */
export const BOOK_ENCODINGS: readonly BookEncoding[] = [
  // —— Sumiyoshi SPLICE 05–09 ——
  sumi(
    "jp-sumiyoshi-splice-05-blind-stubbed-housed-oblique",
    "14-16 (SPLICE 05 Shiribasami)",
    "oblique-scarf-pin",
    {
      spliceLengthMm: 356,
      halfSpliceMm: 178,
      rabbetMm: 15,
      drawPinMm: 15,
      halfDepthMm: 52.5,
      stubWidthMm: 30,
      endTipMm: 15,
      slopeRiseMm: 17.8,
      axialGapMm: 20,
    },
    {
      provenance: "sumiyoshi-family",
      ratioExprs: {
        // Plate: L = 3–4× width; mechanically like SPLICE 04 (Kanawa family).
        spliceLength: "thickness * 356 / 105",
        halfSplice: "thickness * 178 / 105",
        rabbet: "thickness * 15 / 105",
        drawPinDiameter: "thickness * 15 / 105",
        halfDepth: "thickness / 2",
        stubWidth: "thickness * 30 / 105",
        endTip: "thickness * 15 / 105",
        slopeRise: "thickness * 17.8 / 105",
        axialGap: "thickness * 20 / 105",
        neckWidth: "thickness * 30 / 105",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-06-cross-tenon",
    "17 (SPLICE 06 juji mechiire)",
    "cross-tenon",
    {
      thicknessMm: 105,
      crossArmWidthMm: 30,
      shoulderMm: 37.5,
      tenonLengthMm: 30,
    },
    {
      ratioExprs: {
        crossArmWidth: "thickness * 30 / 105",
        shoulder: "thickness * 37.5 / 105",
        tenonLength: "thickness * 30 / 105",
        neckWidth: "thickness * 30 / 105",
        halfDepth: "thickness / 2",
        overlap: "thickness * 30 / 105",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-06-right-angle-tenon",
    "18 (SPLICE 06 kaneori mechiire)",
    "right-angle-tenon",
    { cornerOffsetMm: 30, tenonLengthMm: 30 },
    {
      ratioExprs: {
        cornerOffset: "thickness * 30 / 105",
        tenonLength: "thickness * 30 / 105",
        neckWidth: "thickness * 30 / 105",
        halfDepth: "thickness / 2",
        overlap: "thickness * 30 / 105",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-06-housed-tenon",
    "19 (SPLICE 06 kakushi mechiire)",
    "housed-tenon",
    { stripMm: 21, tenonLengthMm: 30 },
    {
      ratioExprs: {
        strip: "thickness * 21 / 105",
        tenonLength: "thickness * 30 / 105",
        neckWidth: "thickness * 21 / 105",
        halfDepth: "thickness / 2",
        overlap: "thickness * 30 / 105",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-06-blind-tenon",
    "20 (SPLICE 06 hako mechiire)",
    "blind-box-tenon",
    {
      outerRingMm: 15,
      innerRingMm: 15,
      coreMm: 45,
      innerSquareMm: 75,
      tenonLengthMm: 30,
    },
    {
      ratioExprs: {
        outerRing: "thickness * 15 / 105",
        innerRing: "thickness * 15 / 105",
        core: "thickness * 45 / 105",
        innerSquare: "thickness * 75 / 105",
        tenonLength: "thickness * 30 / 105",
        neckWidth: "thickness * 45 / 105",
        halfDepth: "thickness / 2",
        overlap: "thickness * 30 / 105",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-07-triple-faced-keyed",
    "23 (SPLICE 07 triple-faced isuka with key)",
    "isuka-scarf",
    {
      // Plate dimensioned on 35 mm; scale to 105 via refThicknessMm 35.
      scarfRunMm: 35,
      endShoulderMm: 15,
      jointLengthMm: 100,
      keyMm: 15,
    },
    {
      refThicknessMm: 35,
      minThicknessMm: 35,
      maxThicknessMm: 120,
      ratioExprs: {
        scarfRun: "thickness * 35 / 35",
        endShoulder: "thickness * 15 / 35",
        spliceLength: "thickness * 100 / 35",
        key: "thickness * 15 / 35",
        neckWidth: "thickness * 17.5 / 35",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-07-miyajima",
    "24 (SPLICE 07 Miyajima)",
    "miyajima",
    {
      spliceLengthMm: 210,
      halfDepthMm: 52.5,
      endSegmentMm: 52.5,
      midSegmentMm: 105,
      quarterWidthMm: 26.25,
      keyMm: 12,
    },
    {
      ratioExprs: {
        spliceLength: "thickness * 210 / 105",
        halfDepth: "thickness / 2",
        endSegment: "thickness * 52.5 / 105",
        midSegment: "thickness * 105 / 105",
        quarterWidth: "thickness * 26.25 / 105",
        key: "thickness * 12 / 105",
        neckWidth: "thickness * 26.25 / 105",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-07-quadruple-faced",
    "25 (SPLICE 07 quadruple-faced isuka)",
    "isuka-scarf",
    { spliceLengthMm: 66, halfMm: 33 },
    {
      refThicknessMm: 33,
      minThicknessMm: 33,
      maxThicknessMm: 120,
      ratioExprs: {
        // Plate: scarf ≈ 2× depth on 33 mm stock.
        spliceLength: "thickness * 66 / 33",
        half: "thickness / 2",
        neckWidth: "thickness / 3",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-08-housed-oblique",
    "26-27 (SPLICE 08 kakushi kanawa)",
    "oblique-scarf-pin",
    {
      spliceLengthMm: 360,
      halfSpliceMm: 180,
      endShoulderMm: 15,
      pinGapMm: 15,
      bandAMm: 35,
      bandBMm: 30,
      bandCMm: 35,
    },
    {
      refThicknessMm: 100,
      minThicknessMm: 100,
      maxThicknessMm: 120,
      ratioExprs: {
        spliceLength: "thickness * 360 / 100",
        halfSplice: "thickness * 180 / 100",
        rabbet: "thickness * 15 / 100",
        drawPinDiameter: "thickness * 15 / 100",
        halfDepth: "thickness / 2",
        endShoulder: "thickness * 15 / 100",
        slopeRise: "thickness * 18 / 100",
        neckWidth: "thickness * 30 / 100",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-08-blind-tenon",
    "28-29 (SPLICE 08 hako daimochi)",
    "blind-box-tenon",
    {
      spliceLengthMm: 300,
      halfLapMm: 40,
      endStepMm: 15,
      keySlotMm: 15,
    },
    {
      refThicknessMm: 80,
      minThicknessMm: 80,
      maxThicknessMm: 150,
      ratioExprs: {
        spliceLength: "thickness * 300 / 80",
        halfLap: "thickness * 40 / 80",
        endStep: "thickness * 15 / 80",
        tenonLength: "thickness * 40 / 80",
        neckWidth: "thickness * 40 / 80",
        halfDepth: "thickness / 2",
        overlap: "thickness * 40 / 80",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-08-blind-pin",
    "30-31 (SPLICE 08 hako sen)",
    "oblique-scarf-pin",
    {
      spliceLengthMm: 315,
      halfSpliceMm: 157.5,
      faceThirdMm: 35,
      endLipMm: 15,
    },
    {
      ratioExprs: {
        spliceLength: "thickness * 315 / 105",
        halfSplice: "thickness * 157.5 / 105",
        rabbet: "thickness * 15 / 105",
        drawPinDiameter: "thickness * 15 / 105",
        halfDepth: "thickness / 2",
        slopeRise: "thickness * 15.75 / 105",
        neckWidth: "thickness * 35 / 105",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-08-blind-key",
    "32-33 (SPLICE 08 hako shachi)",
    "oblique-scarf-key",
    {
      spliceLengthMm: 315,
      keyholeWidthMm: 30,
      shoulderToKeyMm: 142.5,
    },
    {
      ratioExprs: {
        spliceLength: "thickness * 315 / 105",
        keyholeWidth: "thickness * 30 / 105",
        shoulderToKey: "thickness * 142.5 / 105",
        key: "thickness * 30 / 105",
        neckWidth: "thickness * 30 / 105",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-08-pole-tenon",
    "34-35 (SPLICE 08 saotsugi)",
    "axial-tenon",
    {
      jointLengthMm: 60,
      jointDepthMm: 26,
      tenonNarrowMm: 10,
      tenonWideMm: 13,
    },
    {
      refThicknessMm: 39,
      minThicknessMm: 39,
      maxThicknessMm: 80,
      minLengthMm: 200,
      ratioExprs: {
        tenonLength: "thickness * 26 / 39",
        tenonWidth: "thickness * 13 / 39",
        neckWidth: "thickness * 10 / 39",
        overlap: "thickness * 60 / 39",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-09-four-faces-gooseneck",
    "36-37 (SPLICE 09 Hashira tsugi)",
    "gooseneck-column",
    {
      jointLengthMm: 150,
      halfLengthMm: 75,
      endShoulderMm: 15,
      neckMm: 15,
      headMm: 30,
    },
    {
      ratioExprs: {
        spliceLength: "thickness * 150 / 105",
        halfLength: "thickness * 75 / 105",
        endShoulder: "thickness * 15 / 105",
        neckWidth: "thickness * 15 / 105",
        headWidth: "thickness * 30 / 105",
        halfDepth: "thickness / 2",
        tongueLength: "thickness * 150 / 105",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-09-clam",
    "38-39 (SPLICE 09 kai no guchi)",
    "clam-column",
    { longAMm: 15, longBMm: 20, longCMm: 15, crossArmMm: 10 },
    {
      minThicknessMm: 90,
      maxThicknessMm: 200,
      ratioExprs: {
        longA: "thickness * 15 / 105",
        longB: "thickness * 20 / 105",
        longC: "thickness * 15 / 105",
        crossArm: "thickness * 10 / 105",
        spliceLength: "thickness * 50 / 105",
        neckWidth: "thickness * 20 / 105",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-09-blind",
    "40-41 (SPLICE 09 hako tsugi)",
    "oblique-scarf-key",
    { keyMm: 15, stepMm: 10 },
    {
      ratioExprs: {
        // Joint length = 2W; key 15; steps 10.
        spliceLength: "thickness * 2",
        key: "thickness * 15 / 105",
        step: "thickness * 10 / 105",
        neckWidth: "thickness / 3",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-splice-09-osaka-otemon",
    "42-43 (SPLICE 09 Osaka Otemon)",
    "gooseneck-column",
    {
      thicknessMm: 400,
      halfHeightMm: 200,
      protrusionWidthMm: 240,
      shoulderMm: 80,
      projectionMm: 168,
    },
    {
      refThicknessMm: 400,
      minThicknessMm: 200,
      maxThicknessMm: 400,
      minLengthMm: 800,
      ratioExprs: {
        spliceLength: "thickness * 168 / 400",
        protrusionWidth: "thickness * 240 / 400",
        shoulder: "thickness * 80 / 400",
        neckWidth: "thickness * 134 / 400",
        headWidth: "thickness * 240 / 400",
        halfDepth: "thickness / 2",
        tongueLength: "thickness * 168 / 400",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),

  // —— Sumiyoshi CONNECTING ——
  sumi(
    "jp-sumiyoshi-conn-01-half-dovetail",
    "46-47 (CONNECTING 01 Katasage ari)",
    "drop-dovetail",
    {
      braceHeightMm: 105,
      tenonWidthMm: 24,
      mortiseEntryHeightMm: 114,
      shoulderNotchMm: 15,
    },
    {
      ratioExprs: {
        overlap: "thickness * 75 / 105",
        neckWidth: "thickness * 24 / 105",
        tailWidth: "thickness * 36 / 105",
        halfDepth: "thickness / 2",
        dovetailLength: "thickness * 30 / 105",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-02-wedging",
    "48-49 (CONNECTING 02 Wari kusabi)",
    "wedging",
    {
      tenonLengthMm: 130,
      tenonWidthMm: 80,
      tenonThicknessMm: 30,
      mortiseEntryMm: 80,
      mortiseExitMm: 86,
    },
    {
      refThicknessMm: 120,
      minThicknessMm: 105,
      maxThicknessMm: 150,
      ratioExprs: {
        tenonLength: "thickness * 130 / 120",
        tenonWidth: "thickness * 80 / 120",
        tenonThickness: "thickness * 30 / 120",
        neckWidth: "thickness * 30 / 120",
        overlap: "thickness * 130 / 120",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-03-blind-wedging",
    "50-51 (CONNECTING 03 Jigoku hozo)",
    "wedging",
    { tenonWidthMm: 80, tenonThicknessMm: 30, mortiseEntryMm: 80, mortiseBottomMm: 86 },
    {
      ratioExprs: {
        tenonLength: "thickness * 0.6",
        tenonWidth: "thickness * 80 / 105",
        tenonThickness: "thickness * 30 / 105",
        neckWidth: "thickness * 30 / 105",
        overlap: "thickness * 0.6",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-04-housed-dovetail",
    "52-53 (CONNECTING 04 Okuri ari)",
    "drop-dovetail",
    { overlapMm: 75, neckWidthMm: 30, tailWidthMm: 50 },
    {
      provenance: "sumiyoshi-family",
      ratioExprs: {
        overlap: "thickness * 75 / 105",
        neckWidth: "thickness * 30 / 105",
        tailWidth: "thickness * 50 / 105",
        halfDepth: "thickness / 2",
        dovetailLength: "thickness * 30 / 105",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-05-double-tenon",
    "54-55 (CONNECTING 05 double tenon)",
    "axial-tenon",
    { tenonReachMm: 35, mortiseFaceWMm: 45, mortiseFaceHMm: 30 },
    {
      refThicknessMm: 60,
      minThicknessMm: 60,
      maxThicknessMm: 120,
      ratioExprs: {
        tenonLength: "thickness * 35 / 60",
        tenonWidth: "thickness * 30 / 60",
        neckWidth: "thickness * 30 / 60",
        overlap: "thickness * 35 / 60",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-06-double-plug",
    "58-59 (CONNECTING 06 double plug)",
    "plug",
    { plugNarrowMm: 15, plugWideMm: 30, notchMm: 15 },
    {
      ratioExprs: {
        plugNarrow: "thickness * 15 / 105",
        plugWide: "thickness * 30 / 105",
        tenonLength: "thickness * 1.3",
        neckWidth: "thickness * 30 / 105",
        overlap: "thickness * 1.3",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-07-triple-plug",
    "64-65 (CONNECTING 07)",
    "plug",
    { plugNarrowMm: 15, plugWideMm: 30 },
    {
      provenance: "sumiyoshi-family",
      ratioExprs: {
        plugNarrow: "thickness * 15 / 105",
        plugWide: "thickness * 30 / 105",
        tenonLength: "thickness * 1.3",
        neckWidth: "thickness * 30 / 105",
        overlap: "thickness * 1.3",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-08-housed-dovetail",
    "68-69 (CONNECTING 08 groundsill housed dovetail)",
    "drop-dovetail",
    { overlapMm: 75, neckWidthMm: 30, tailWidthMm: 50 },
    {
      provenance: "sumiyoshi-family",
      ratioExprs: {
        overlap: "thickness * 75 / 105",
        neckWidth: "thickness * 30 / 105",
        tailWidth: "thickness * 50 / 105",
        halfDepth: "thickness / 2",
        dovetailLength: "thickness * 30 / 105",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-08-rabbeted-tenon",
    "68-69 (CONNECTING 08 rabbeted tenon)",
    "axial-tenon",
    { tenonLengthMm: 60, tenonThicknessMm: 30 },
    {
      refThicknessMm: 120,
      minThicknessMm: 105,
      maxThicknessMm: 150,
      ratioExprs: {
        tenonLength: "thickness * 60 / 120",
        tenonThickness: "thickness * 30 / 120",
        neckWidth: "thickness * 30 / 120",
        overlap: "thickness * 60 / 120",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-08-corner-miter-tenon",
    "68-69 (CONNECTING 08 sumitome)",
    "axial-tenon",
    {
      thicknessBandsMm: 30,
      columnTenonMm: 45,
      stubNarrowMm: 40,
      stubWideMm: 60,
      miterOffsetMm: 12,
    },
    {
      refThicknessMm: 120,
      minThicknessMm: 105,
      maxThicknessMm: 150,
      ratioExprs: {
        tenonLength: "thickness * 45 / 120",
        tenonWidth: "thickness * 45 / 120",
        neckWidth: "thickness * 30 / 120",
        overlap: "thickness * 45 / 120",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-09-kyoro",
    "72-73 (CONNECTING 09 Kyoro)",
    "three-way",
    { columnMm: 105, strutWMm: 60, strutTMm: 30, rafterMm: 45 },
    {
      ratioExprs: {
        finger: "thickness / 3",
        size: "thickness",
        neckWidth: "thickness / 3",
        halfDepth: "thickness / 2",
        overlap: "thickness",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-10-orioku",
    "78-79 (CONNECTING 10 Orioku)",
    "three-way",
    { columnMm: 105 },
    {
      provenance: "sumiyoshi-family",
      ratioExprs: {
        finger: "thickness / 3",
        size: "thickness",
        neckWidth: "thickness / 3",
        halfDepth: "thickness / 2",
        overlap: "thickness",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-11-tie-beam",
    "80-81 (CONNECTING 11)",
    "axial-tenon",
    { tenonLengthMm: 60 },
    {
      provenance: "sumiyoshi-family",
      ratioExprs: {
        tenonLength: "thickness * 60 / 105",
        neckWidth: "thickness / 3",
        overlap: "thickness * 60 / 105",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-12-tee-girder",
    "84-89 (CONNECTING 12 tee girder)",
    "half-lap",
    { lapMm: 52.5, overlapMm: 105 },
    {
      provenance: "sumiyoshi-family",
      ratioExprs: {
        lap: "thickness / 2",
        overlap: "thickness",
        neckWidth: "thickness / 3",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-12-cross-girder",
    "84-89 (CONNECTING 12 cross girder)",
    "three-way",
    { fingerMm: 35 },
    {
      provenance: "sumiyoshi-family",
      ratioExprs: {
        finger: "thickness / 3",
        size: "thickness",
        neckWidth: "thickness / 3",
        halfDepth: "thickness / 2",
        overlap: "thickness",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-12-bevelled-halving",
    "84-89 (CONNECTING 12 bevelled halving)",
    "half-lap",
    { lapMm: 52.5, overlapMm: 105 },
    {
      provenance: "sumiyoshi-family",
      ratioExprs: {
        lap: "thickness / 2",
        overlap: "thickness",
        neckWidth: "thickness / 3",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-conn-13-corridor-girder",
    "90-91 (CONNECTING 13)",
    "axial-tenon",
    { tenonLengthMm: 60 },
    {
      provenance: "sumiyoshi-family",
      ratioExprs: {
        tenonLength: "thickness * 60 / 105",
        neckWidth: "thickness / 3",
        overlap: "thickness * 60 / 105",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-misc-01-ogami-encased",
    "114-120 (MISC 01 Ogami encased)",
    "axial-tenon",
    { tenonLengthMm: 45 },
    {
      provenance: "sumiyoshi-family",
      minThicknessMm: 60,
      maxThicknessMm: 150,
      ratioExprs: {
        tenonLength: "thickness * 45 / 105",
        neckWidth: "thickness / 3",
        overlap: "thickness * 45 / 105",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-misc-01-ogami-surface",
    "114-120 (MISC 01 Ogami surface)",
    "axial-tenon",
    { tenonLengthMm: 45 },
    {
      provenance: "sumiyoshi-family",
      minThicknessMm: 60,
      maxThicknessMm: 150,
      ratioExprs: {
        tenonLength: "thickness * 45 / 105",
        neckWidth: "thickness / 3",
        overlap: "thickness * 45 / 105",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-misc-01-ogami-stub-key",
    "114-120 (MISC 01 Ogami stub+key)",
    "axial-tenon",
    { tenonLengthMm: 60, keyMm: 15 },
    {
      provenance: "sumiyoshi-family",
      minThicknessMm: 60,
      maxThicknessMm: 150,
      ratioExprs: {
        tenonLength: "thickness * 60 / 105",
        tenonThickness: "thickness * 20 / 105",
        width: "thickness",
        length: "thickness * 60 / 105",
        neckWidth: "thickness / 3",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-misc-03-level",
    "121 (MISC 03 levelling)",
    "half-lap",
    { lapMm: 52.5, overlapMm: 80 },
    {
      provenance: "sumiyoshi-family",
      minThicknessMm: 60,
      maxThicknessMm: 150,
      ratioExprs: {
        lap: "thickness / 2",
        overlap: "thickness * 80 / 105",
        neckWidth: "thickness / 3",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),
  sumi(
    "jp-sumiyoshi-misc-04-batter-post",
    "122 (MISC 04 batter post)",
    "axial-tenon",
    { tenonLengthMm: 60 },
    {
      provenance: "sumiyoshi-family",
      minThicknessMm: 90,
      maxThicknessMm: 200,
      ratioExprs: {
        tenonLength: "thickness * 60 / 105",
        neckWidth: "thickness / 3",
        overlap: "thickness * 60 / 105",
        halfDepth: "thickness / 2",
        leeway: "max(0.1, thickness * 0.02)",
      },
    },
  ),

  // —— Sato Tsugite / Shiguchi (proportions; scale from 105 when plate mm absent) ——
  sato("jp-sato-koshi-ire-mechigai-ari", "175 (Tsugite)", "ari-kake", {
    overlapMm: 75,
    stepLengthMm: 60,
    dovetailLengthMm: 15,
    neckWidthMm: 30,
    tailWidthMm: 50,
    halfDepthMm: 52.5,
  }, {
    ratioExprs: {
      overlap: "thickness * 75 / 105",
      stepLength: "thickness * 60 / 105",
      dovetailLength: "thickness * 15 / 105",
      neckWidth: "thickness * 30 / 105",
      tailWidth: "thickness * 50 / 105",
      halfDepth: "thickness / 2",
      flareRun: "thickness * 10 / 105",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-mechigai-hozotsuki-kama", "177 (Tsugite)", "koshikake", {
    tongueLengthMm: 150,
    neckWidthMm: 30,
    headWidthMm: 46,
    halfDepthMm: 52.5,
  }, {
    ratioExprs: {
      tongueLength: "thickness * 150 / 105",
      neckWidth: "thickness * 30 / 105",
      headWidth: "thickness * 46 / 105",
      halfDepth: "thickness / 2",
      seatDepth: "thickness / 2",
      tip: "thickness * 15 / 105",
      midSegment: "thickness * 75 / 105",
      flareLength: "thickness * 60 / 105",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-shachi-tsugi", "181 (Tsugite)", "axial-tenon", {
    tenonLengthMm: 80,
    keyMm: 15,
  }, {
    ratioExprs: {
      tenonLength: "thickness * 80 / 105",
      tenonThickness: "thickness * 20 / 105",
      width: "thickness",
      length: "thickness * 80 / 105",
      neckWidth: "thickness / 3",
      halfDepth: "thickness / 2",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-koyadaimochi-tsugi", "182 (Tsugite)", "log-scarf", {
    spliceLengthMm: 210,
    stubMm: 30,
  }, {
    ratioExprs: {
      spliceLength: "thickness * 210 / 105",
      stub: "thickness * 30 / 105",
      neckWidth: "thickness / 3",
      halfDepth: "thickness / 2",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-aigaki-tsugi", "183 (Tsugite)", "half-lap", {
    lapMm: 52.5,
    overlapMm: 105,
  }, {
    ratioExprs: {
      lap: "thickness / 2",
      overlap: "thickness",
      neckWidth: "thickness / 3",
      halfDepth: "thickness / 2",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-daimochi-tsugi", "184 (Tsugite)", "oblique-scarf-pin", {
    spliceLengthMm: 356,
    rabbetMm: 15,
    drawPinMm: 15,
  }, {
    ratioExprs: {
      spliceLength: "thickness * 356 / 105",
      rabbet: "thickness * 15 / 105",
      drawPinDiameter: "thickness * 15 / 105",
      halfDepth: "thickness / 2",
      slopeRise: "thickness * 17.8 / 105",
      neckWidth: "thickness * 30 / 105",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-hira-hozo", "190 (Shiguchi)", "axial-tenon", {
    tenonLengthMm: 60,
    tenonThicknessMm: 20,
  }, {
    minThicknessMm: 45,
    ratioExprs: {
      tenonLength: "thickness * 60 / 105",
      tenonThickness: "thickness * 20 / 105",
      width: "thickness",
      length: "thickness * 60 / 105",
      neckWidth: "thickness / 3",
      halfDepth: "thickness / 2",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-kone-hozo", "191 (Shiguchi)", "haunch-tenon", {
    tenonLengthMm: 60,
    haunchMm: 20,
  }, {
    minThicknessMm: 45,
    ratioExprs: {
      tenonLength: "thickness * 60 / 105",
      haunch: "thickness * 20 / 105",
      tenonThickness: "thickness * 20 / 105",
      width: "thickness",
      length: "thickness * 60 / 105",
      neckWidth: "thickness / 3",
      halfDepth: "thickness / 2",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-nimai-hozo", "192 (Shiguchi)", "axial-tenon", {
    tenonLengthMm: 60,
    tenonThicknessMm: 15,
  }, {
    minThicknessMm: 45,
    ratioExprs: {
      tenonLength: "thickness * 60 / 105",
      tenonThickness: "thickness * 15 / 105",
      width: "thickness",
      length: "thickness * 60 / 105",
      neckWidth: "thickness / 3",
      halfDepth: "thickness / 2",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-yonmai-hozo", "193 (Shiguchi)", "axial-tenon", {
    tenonLengthMm: 60,
    tenonThicknessMm: 12,
  }, {
    minThicknessMm: 60,
    ratioExprs: {
      tenonLength: "thickness * 60 / 105",
      tenonThickness: "thickness * 12 / 105",
      width: "thickness",
      length: "thickness * 60 / 105",
      neckWidth: "thickness / 4",
      halfDepth: "thickness / 2",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-wanagi-hozo", "194 (Shiguchi)", "axial-tenon", {
    tenonLengthMm: 50,
    tenonThicknessMm: 20,
  }, {
    minThicknessMm: 45,
    ratioExprs: {
      tenonLength: "thickness * 50 / 105",
      tenonThickness: "thickness * 20 / 105",
      width: "thickness",
      length: "thickness * 50 / 105",
      neckWidth: "thickness / 3",
      halfDepth: "thickness / 2",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-oogi-hozo", "195 (Shiguchi)", "fan-tenon", {
    tenonLengthMm: 50,
    tipWidthMm: 40,
    rootWidthMm: 25,
  }, {
    minThicknessMm: 45,
    ratioExprs: {
      tenonLength: "thickness * 50 / 105",
      tipWidth: "thickness * 40 / 105",
      rootWidth: "thickness * 25 / 105",
      neckWidth: "thickness * 25 / 105",
      width: "thickness",
      length: "thickness * 50 / 105",
      halfDepth: "thickness / 2",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-sumidome-hozo-sashi", "196 (Shiguchi)", "axial-tenon", {
    tenonLengthMm: 55,
  }, {
    minThicknessMm: 45,
    ratioExprs: {
      tenonLength: "thickness * 55 / 105",
      tenonThickness: "thickness * 20 / 105",
      width: "thickness",
      length: "thickness * 55 / 105",
      neckWidth: "thickness / 3",
      halfDepth: "thickness / 2",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-daiwa-dome", "197 (Shiguchi)", "axial-tenon", {
    tenonLengthMm: 50,
  }, {
    minThicknessMm: 45,
    ratioExprs: {
      tenonLength: "thickness * 50 / 105",
      tenonThickness: "thickness * 20 / 105",
      width: "thickness",
      length: "thickness * 50 / 105",
      neckWidth: "thickness / 3",
      halfDepth: "thickness / 2",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-eriwa-kone-hozosashi", "198 (Shiguchi)", "haunch-tenon", {
    tenonLengthMm: 60,
    haunchMm: 20,
  }, {
    minThicknessMm: 45,
    ratioExprs: {
      tenonLength: "thickness * 60 / 105",
      haunch: "thickness * 20 / 105",
      tenonThickness: "thickness * 20 / 105",
      width: "thickness",
      length: "thickness * 60 / 105",
      neckWidth: "thickness / 3",
      halfDepth: "thickness / 2",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-wanagi-komi", "199 (Shiguchi)", "half-lap", {
    lapMm: 52.5,
    overlapMm: 80,
  }, {
    minThicknessMm: 45,
    ratioExprs: {
      lap: "thickness / 2",
      overlap: "thickness * 80 / 105",
      neckWidth: "thickness / 3",
      halfDepth: "thickness / 2",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
  sato("jp-sato-jaguchi-hozosashi", "199 (Shiguchi)", "axial-tenon", {
    tenonLengthMm: 55,
  }, {
    minThicknessMm: 45,
    ratioExprs: {
      tenonLength: "thickness * 55 / 105",
      tenonThickness: "thickness * 20 / 105",
      width: "thickness",
      length: "thickness * 55 / 105",
      neckWidth: "thickness / 3",
      halfDepth: "thickness / 2",
      leeway: "max(0.1, thickness * 0.02)",
    },
  }),
];

export function encodingById(id: string): BookEncoding | undefined {
  return BOOK_ENCODINGS.find((e) => e.id === id);
}

export function solidFamilyForJointId(id: string): SolidFamily | undefined {
  return encodingById(id)?.solidFamily;
}
