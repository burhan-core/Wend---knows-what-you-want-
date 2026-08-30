/** Typed client for the Wend backend. Credentials are included so the
 *  per-device identity cookie round-trips (see docs/DECISIONS.md ADR-0003). */
import type { Dashboard, Feedback } from "@/lib/types";

const BASE_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8001";

export async function apiGet<T>(path: string): Promise<T> {
  const response = await fetch(`${BASE_URL}${path}`, { credentials: "include" });
  if (!response.ok) throw new Error(`GET ${path} failed: ${response.status}`);
  return response.json() as Promise<T>;
}

export async function apiPost<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(`${BASE_URL}${path}`, {
    method: "POST",
    credentials: "include",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(`POST ${path} failed: ${response.status}`);
  return response.json() as Promise<T>;
}

/** Everything the home screen needs, in one round trip (docs/API_SPEC.md). */
export function getDashboard(): Promise<Dashboard> {
  return apiGet<Dashboard>("/api/v1/dashboard");
}

/**
 * Record what the user thought of one *serving* of a recommendation.
 *
 * Keyed on `rec_id` rather than `item_id` because the same item shown twice is
 * two servings, and Phase 3's bandit reward is defined per serving.
 */
export function sendFeedback(recId: string, feedback: Feedback): Promise<unknown> {
  return apiPost(`/api/v1/recommendations/${recId}/feedback`, { feedback });
}
