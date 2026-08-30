/**
 * The mood palette: the one place a mood becomes a colour.
 *
 * ADR-0007 makes this OKLCH rather than RGB or HSL, because the background *is*
 * the product's emotional signal and the midpoint of a 600-900ms transition is
 * as visible as its endpoints. RGB interpolation passes through muddy greys on
 * the way; OKLCH does not.
 *
 * Kept a pure function of the mood tag so it can be asserted without rendering.
 */

import { describe, expect, it } from "vitest";

import { MOOD_TAGS, moodPalette, type MoodTag } from "@/lib/mood";

describe("moodPalette", () => {
  it("returns three colours for every mood the API can send", () => {
    // The backend's MoodTag enum is closed; a mood with no palette would render
    // as a missing background rather than an obvious error, so cover all of them.
    for (const tag of MOOD_TAGS) {
      const palette = moodPalette(tag);
      expect(palette.colors).toHaveLength(3);
    }
  });

  it("falls back to the neutral palette on a cold account", () => {
    // API_SPEC: mood_state.dominant is null before any check-in, and the client
    // "falls back to the neutral gray-blue palette".
    expect(moodPalette(null).label).toBe("neutral");
  });

  it("expresses every colour in OKLCH", () => {
    for (const tag of [...MOOD_TAGS, null]) {
      for (const color of moodPalette(tag).colors) {
        expect(color).toMatch(/^oklch\(/);
      }
    }
  });

  it("gives each mood a distinct palette", () => {
    // If two moods shared a palette the background would stop being a signal.
    const seen = new Set<string>();
    for (const tag of MOOD_TAGS) {
      seen.add(moodPalette(tag).colors.join("|"));
    }
    expect(seen.size).toBe(MOOD_TAGS.length);
  });

  it("keeps the neutral palette visibly less saturated than any mood", () => {
    // The absence of a mood should read as absence, not as a sixth mood.
    const chroma = (color: string) => Number(color.match(/oklch\([\d.]+ ([\d.]+)/)![1]);
    const neutralMax = Math.max(...moodPalette(null).colors.map(chroma));
    for (const tag of MOOD_TAGS) {
      const moodMax = Math.max(...moodPalette(tag).colors.map(chroma));
      expect(moodMax).toBeGreaterThan(neutralMax);
    }
  });

  it("labels the mood for the badge", () => {
    expect(moodPalette("melancholic" as MoodTag).label).toBe("melancholic");
  });
});
