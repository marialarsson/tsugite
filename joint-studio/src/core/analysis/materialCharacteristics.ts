export function beamPropertiesFromMaterial(materialId: string): {
  elasticModulusMpa: number;
  shearModulusMpa: number;
  referenceStrengthMpa: number;
  source: string;
} {
  if (materialId === "solid-wood" || materialId === "timber-frame" || materialId.includes("wood") || materialId.includes("timber")) {
    return {
      elasticModulusMpa: 11000,
      shearModulusMpa: 690,
      referenceStrengthMpa: 24,
      source: "EN 338 C24 softwood",
    };
  }
  throw new Error(`No beam properties published for material "${materialId}".`);
}
