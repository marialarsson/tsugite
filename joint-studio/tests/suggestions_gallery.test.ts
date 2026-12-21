import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
const suggestionTimingBudget = () => ({ searchMs: 15_000, cachedMs: 15_000 });
import {
  HostSession,
  buildGallery,
  compareRankedScores,
  produceSuggestions,
  suggestionSearchLimits,
  rankScore,
  minSaveStrength,
  meetsSaveStrength,
} from "../src/core/index.js";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "../public/samples");
const load = (name: string) => readFileSync(join(repoRoot, name), "utf8");

describe("suggestions (1–2 edit distance)", () => {
  it("finds nearby valid joints from cleared L topology", () => {
    const host = new HostSession();
    host.importTsu(load("L_1.tsu"), "L_1");
    host.clearGeometry();
    expect(host.evaluate().valid).toBe(false);
    const sugs = produceSuggestions(host.getJointParams(), 4, 2, "friction");
    expect(sugs.length).toBeGreaterThan(0);
    expect(sugs.every((s) => s.editDistance <= 2)).toBe(true);
    // Prefer closer edits first
    for (let i = 1; i < sugs.length; i++) {
      expect(sugs[i].editDistance).toBeGreaterThanOrEqual(sugs[i - 1].editDistance);
    }
  });

  it("host getSuggestions returns scored entries when invalid", () => {
    const host = new HostSession();
    host.importTsu(load("L_1.tsu"), "L_1");
    host.clearGeometry();
    const sugs = host.getSuggestions();
    expect(sugs.length).toBeGreaterThan(0);
    expect(sugs[0].strengthScore).toBe(sugs[0].frictionScore + sugs[0].contactScore);
    expect(host.applySuggestion(0)).toBe(true);
  });

  it("keeps nearby-edit search bounded at 6 timbers / 5×5 so the studio does not freeze", () => {
    const host = new HostSession();
    host.setTimberCount(6);
    host.setResolution(5);
    host.setSlidingAxis(2);
    host.setTimberDims([42, 42, 42], true);
    host.clearGeometry();
    const params = host.getJointParams();
    expect(params.timberCount).toBe(6);
    expect(params.resolution).toBe(5);
    expect(host.evaluate().valid).toBe(false);

    const limits = suggestionSearchLimits(params);
    expect(limits.maxEvals).toBeLessThanOrEqual(120);
    expect(limits.maxDistance).toBe(1);

    const budget = suggestionTimingBudget();
    const started = Date.now();
    const sugs = host.getSuggestions();
    expect(Date.now() - started).toBeLessThan(budget.searchMs);
    expect(sugs.length).toBeLessThanOrEqual(4);

    const again = Date.now();
    expect(host.getSuggestions()).toEqual(sugs);
    expect(Date.now() - again).toBeLessThan(budget.cachedMs);
  });
});

describe("gallery mode entries", () => {
  it("returns ranked valid joints with glue/friction scores", () => {
    const host = new HostSession();
    host.importTsu(load("L_1.tsu"), "L_1");
    const gal = buildGallery(host.getJointParams(), 8, 500, "contact");
    expect(gal.length).toBeGreaterThan(0);
    expect(gal[0].label).toMatch(/strength|glue|fric/i);
    expect(typeof gal[0].contactScore).toBe("number");
    for (let i = 1; i < gal.length; i++) {
      expect(gal[i - 1].contactScore).toBeGreaterThanOrEqual(gal[i].contactScore);
    }
  });

  it("returns every unique valid joint found (no silent truncate)", () => {
    const host = new HostSession();
    host.importTsu(load("L_1.tsu"), "L_1");
    const params = host.getJointParams();
    const capped = buildGallery(params, { limit: 8, attempts: 600, rankBy: "friction" });
    const all = buildGallery(params, { attempts: 600, rankBy: "friction" });
    expect(all.length).toBeGreaterThanOrEqual(capped.length);
    expect(all.length).toBeGreaterThan(8);
    expect(capped.length).toBe(8);
    // Host cache stores the full calculated set; limit only slices the view
    host.refreshGallery();
    const full = host.getGallery();
    expect(full.length).toBeGreaterThan(8);
    expect(host.getGallery(8).length).toBe(8);
    expect(host.getGallery(8).map((e) => e.id)).toEqual(full.slice(0, 8).map((e) => e.id));
  });

  it("sorts gallery by joint strength (glue + friction) strongest first", () => {
    const host = new HostSession();
    host.importTsu(load("L_1.tsu"), "L_1");
    const gal = buildGallery(host.getJointParams(), {
      limit: 12,
      attempts: 500,
      rankBy: "strength",
    });
    expect(gal.length).toBeGreaterThan(1);
    expect(gal[0].strengthScore).toBe(gal[0].contactScore + gal[0].frictionScore);
    for (let i = 1; i < gal.length; i++) {
      expect(gal[i - 1].strengthScore).toBeGreaterThanOrEqual(gal[i].strengthScore);
    }
    expect(gal[0].label).toMatch(/strength/i);
  });

  it("host gallery defaults to strength ranking", () => {
    const host = new HostSession();
    host.importTsu(load("L_1.tsu"), "L_1");
    expect(host.getViewState().rankBy).toBe("strength");
    host.refreshGallery();
    const gal = host.getGallery();
    expect(gal.length).toBeGreaterThan(1);
    for (let i = 1; i < gal.length; i++) {
      expect(gal[i - 1].strengthScore).toBeGreaterThanOrEqual(gal[i].strengthScore);
    }
  });
});

describe("rankScore", () => {
  const strong = { contactScore: 10, frictionScore: 8 };
  const weak = { contactScore: 4, frictionScore: 3 };

  it("uses glue + friction for joint strength", () => {
    expect(rankScore(strong, "strength")).toBe(18);
    expect(rankScore(weak, "contact")).toBe(4);
    expect(rankScore(weak, "friction")).toBe(3);
    expect(compareRankedScores(weak, strong, "strength")).toBeGreaterThan(0);
  });
});

describe("save-strength floor", () => {
  it("is 6 × resolution² and requires both glue and friction", () => {
    expect(minSaveStrength(3)).toBe(54);
    expect(minSaveStrength(4)).toBe(96);
    expect(minSaveStrength(5)).toBe(150);
    expect(meetsSaveStrength({ contactScore: 30, frictionScore: 20, strengthScore: 50 }, 3)).toBe(
      false,
    );
    expect(meetsSaveStrength({ contactScore: 40, frictionScore: 20, strengthScore: 60 }, 3)).toBe(
      true,
    );
    expect(meetsSaveStrength({ contactScore: 60, frictionScore: 0, strengthScore: 60 }, 3)).toBe(
      false,
    );
  });
});
