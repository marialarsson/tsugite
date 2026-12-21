/** Cool studio bay — matches CSS `--viewport`. */
export const SCENE_PAPER = "#eceef1";

/** Quiet studio floor. */
export const SCENE_FLOOR = "#d5d8de";

/** ACES exposure for SceneBay. */
export const SCENE_TONE_EXPOSURE = 1.08;

export type MaterialPreset = {
  color: string;
  roughness: number;
  metalness: number;
  /** Apply procedural wood grain map when true. */
  grain: boolean;
};

export const ROLE_PRESETS = {
  joint: { color: "#c4a574", roughness: 0.7, metalness: 0.02, grain: true } satisfies MaterialPreset,
  floor: { color: SCENE_FLOOR, roughness: 0.9, metalness: 0, grain: false } satisfies MaterialPreset,
} as const;
