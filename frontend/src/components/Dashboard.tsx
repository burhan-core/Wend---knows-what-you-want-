/**
 * The home screen: one round trip, three states.
 *
 * `GET /api/v1/dashboard` returns the rails, the mood driving the background,
 * and the drift summary together, so this component owns exactly one fetch.
 *
 * The three states are kept genuinely distinct - loading, failed, and loaded -
 * because the failure ADR-0008 singles out is a recommender that fails quietly.
 * A page that renders nothing looks identical whether the request died or the
 * catalog is empty, so those two say different things here.
 */

"use client";

import { useCallback, useEffect, useState } from "react";

import MeshGradient from "@/components/MeshGradient";
import Rail from "@/components/Rail";
import { getDashboard, sendFeedback } from "@/lib/api";
import { moodPalette } from "@/lib/mood";
import type { Dashboard as DashboardPayload, Feedback } from "@/lib/types";

type State =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; data: DashboardPayload };

export default function Dashboard() {
  const [state, setState] = useState<State>({ status: "loading" });

  useEffect(() => {
    let cancelled = false;
    getDashboard()
      .then((data) => {
        if (!cancelled) setState({ status: "ready", data });
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setState({
            status: "error",
            message: error instanceof Error ? error.message : "Unknown error",
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const onFeedback = useCallback((recId: string, feedback: Feedback) => {
    // Deliberately not awaited and not surfaced: the card has already responded
    // optimistically, and interrupting a browsing session over one lost write
    // would be a worse trade than losing it.
    void sendFeedback(recId, feedback).catch(() => undefined);
  }, []);

  const mood = state.status === "ready" ? state.data.mood_state.dominant : null;
  const palette = moodPalette(mood);

  // The palette reaches the DOM as custom properties so the whole field - every
  // blob in the mesh - transitions from one declaration (ADR-0007).
  const paletteVars = {
    "--mood-color-1": palette.colors[0],
    "--mood-color-2": palette.colors[1],
    "--mood-color-3": palette.colors[2],
  } as React.CSSProperties;

  return (
    <div className="shell" data-mood={palette.label} style={paletteVars}>
      <MeshGradient />

      <main className="shell__content">
        <header className="masthead">
          <h1 className="masthead__title">Wend</h1>
          <p className="masthead__tagline">
            A personal taste dashboard that notices when you change.
          </p>
          {state.status === "ready" ? <MoodBadge data={state.data} /> : null}
        </header>

        {state.status === "loading" ? (
          <p role="status" className="notice">
            Reading your taste…
          </p>
        ) : null}

        {state.status === "error" ? (
          <p role="alert" className="notice notice--error">
            Could not reach the recommender. {state.message}
          </p>
        ) : null}

        {state.status === "ready" ? <Loaded data={state.data} onFeedback={onFeedback} /> : null}
      </main>
    </div>
  );
}

function MoodBadge({ data }: { data: DashboardPayload }) {
  const { dominant, confidence, sampled_events } = data.mood_state;
  if (!dominant) {
    return <p className="mood mood--none">No mood recorded yet</p>;
  }
  return (
    <p className="mood">
      Feeling <strong>{dominant}</strong>
      <span className="mood__meta">
        {" "}
        · {Math.round(confidence * 100)}% of your last {sampled_events} check-ins
      </span>
    </p>
  );
}

function Loaded({
  data,
  onFeedback,
}: {
  data: DashboardPayload;
  onFeedback: (recId: string, feedback: Feedback) => void;
}) {
  const rails = data.rails.filter((rail) => rail.items.length > 0);

  if (rails.length === 0) {
    // Explicitly not an error: an account with no history has nothing to
    // recommend yet, and saying so is different from failing.
    return (
      <p className="notice loaded-enter">
        Nothing to show yet. Log something you have watched, read or eaten and the rails will fill
        in.
      </p>
    );
  }

  return (
    // One entrance for the whole block, not one per rail: five staggered rails
    // would be decoration on content the user opened the app to read.
    <div className="loaded-enter">
      <DriftPanel data={data} />
      {rails.map((rail) => (
        <Rail key={rail.domain} rail={rail} onFeedback={onFeedback} />
      ))}
    </div>
  );
}

function DriftPanel({ data }: { data: DashboardPayload }) {
  const { changepoint_detected, last_changepoint_at } = data.drift;
  if (!changepoint_detected) return null;

  const when = last_changepoint_at
    ? new Date(last_changepoint_at).toLocaleDateString(undefined, {
        day: "numeric",
        month: "long",
      })
    : null;

  // Surfaced rather than buried: noticing a genuine change in taste, as opposed
  // to ordinary noise, is the thing the product claims to do.
  return (
    <aside className="drift" aria-label="Taste drift">
      <p className="drift__headline">Your taste shifted{when ? ` around ${when}` : ""}.</p>
      <p className="drift__detail">
        The rails below have moved with it, in every domain rather than only the one you changed.
      </p>
    </aside>
  );
}
