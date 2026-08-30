/**
 * The wire contract, mirrored from docs/API_SPEC.md.
 *
 * Hand-written rather than generated: the spec is the source of truth and it is
 * short, and a generator would add a build step for five shapes. If these drift
 * from the spec the dashboard tests fail, because they are written against the
 * documented payloads.
 */

import type { MoodTag } from "@/lib/mood";

export interface MoodState {
  /** null on a cold account - the client falls back to the neutral palette. */
  dominant: MoodTag | null;
  confidence: number;
  sampled_events: number;
}

export interface RailItem {
  item_id: string;
  title: string;
  /** The one-line LLM explanation. Degrades to null (ADR-0006), so never assume it. */
  why: string | null;
  image_url: string | null;
  /** Identifies this *serving* of the item, and is what feedback is keyed on. */
  rec_id: string;
}

export type Domain = "movie" | "music" | "book" | "restaurant" | "recipe";

export interface Rail {
  domain: Domain;
  items: RailItem[];
}

export interface Drift {
  changepoint_detected: boolean;
  last_changepoint_at: string | null;
  active_cluster: number | null;
}

export interface Dashboard {
  mood_state: MoodState;
  rails: Rail[];
  drift: Drift;
}

export type Feedback = "like" | "dislike" | "skip";
