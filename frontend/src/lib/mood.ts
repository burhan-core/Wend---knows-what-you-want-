/**
 * A mood, as a colour.
 *
 * ADR-0007: defined and interpolated in OKLCH, exposed as `--mood-color-1/2/3`,
 * transitioned over 600-900ms. RGB and HSL interpolation passes through
 * desaturated intermediates, and since the background *is* the emotional signal,
 * the midpoint of a transition is as visible as its endpoints.
 *
 * A pure function of the tag, so the mapping can be tested without a DOM.
 */

/** Mirrors the backend `MoodTag` enum (app/models/enums.py). */
export const MOOD_TAGS = ["cozy", "energetic", "melancholic", "adventurous", "calm"] as const;

export type MoodTag = (typeof MOOD_TAGS)[number];

export interface MoodPalette {
  label: string;
  /** Three blob colours, feeding --mood-color-1/2/3 (ADR-0005). */
  colors: [string, string, string];
}

/**
 * Chroma is what separates a mood from its absence.
 *
 * Every mood sits well above the neutral palette's chroma, so a cold account
 * reads as "nothing recorded yet" rather than as a sixth, muddier mood. Hues are
 * chosen for the obvious associations - warm for cozy, cold for melancholic -
 * and lightness stays in a narrow band so no mood is dramatically brighter than
 * another behind an 80px blur.
 */
const PALETTES: Record<MoodTag, [string, string, string]> = {
  // Lamplight and wood: warm, low-slung, close.
  cozy: ["oklch(0.70 0.13 60)", "oklch(0.64 0.12 40)", "oklch(0.75 0.10 80)"],
  // Hot and loud, the highest chroma of the five.
  energetic: ["oklch(0.68 0.19 25)", "oklch(0.72 0.17 45)", "oklch(0.66 0.16 10)"],
  // Cold blue-violet, the classic melancholy register.
  melancholic: ["oklch(0.58 0.12 280)", "oklch(0.52 0.11 265)", "oklch(0.63 0.10 300)"],
  // Green-teal: outdoors, unfamiliar, alive.
  adventurous: ["oklch(0.68 0.14 155)", "oklch(0.62 0.13 175)", "oklch(0.73 0.12 135)"],
  // Cool and quiet, deliberately the softest of the moods.
  calm: ["oklch(0.72 0.08 210)", "oklch(0.67 0.07 195)", "oklch(0.77 0.06 225)"],
};

/**
 * The neutral gray-blue the client falls back to on a cold account
 * (docs/API_SPEC.md). These are the values already in `globals.css`, kept
 * identical so the first paint and the first mood-less render agree.
 */
const NEUTRAL: [string, string, string] = [
  "oklch(0.72 0.06 250)",
  "oklch(0.66 0.05 265)",
  "oklch(0.78 0.04 235)",
];

export function moodPalette(tag: MoodTag | null | undefined): MoodPalette {
  if (!tag || !(tag in PALETTES)) {
    // An unknown tag is treated as no tag rather than throwing: a backend that
    // grows a sixth mood should soften the background, not blank the dashboard.
    return { label: "neutral", colors: NEUTRAL };
  }
  return { label: tag, colors: PALETTES[tag] };
}
