/**
 * One recommendation.
 *
 * The card carries the `why` when there is one and simply omits the line when
 * there is not: ADR-0006 makes explanations degrade gracefully, so a missing key
 * or a failed call must cost the sentence and nothing else.
 *
 * Feedback is keyed on `rec_id`, not `item_id` - the same item shown twice is
 * two servings, and Phase 3's bandit reward is defined per serving.
 */

"use client";

import { useState } from "react";

import type { Feedback, RailItem } from "@/lib/types";

interface Props {
  item: RailItem;
  onFeedback: (recId: string, feedback: Feedback) => void;
}

export default function ItemCard({ item, onFeedback }: Props) {
  const [sent, setSent] = useState<Feedback | null>(null);

  const send = (feedback: Feedback) => {
    // Optimistic: the rail should not stall on a POST. A failure is logged by
    // the caller rather than surfaced here - losing one feedback write is not
    // worth interrupting someone browsing.
    setSent(feedback);
    onFeedback(item.rec_id, feedback);
  };

  return (
    <article className="card" aria-label={item.title}>
      <h3 className="card__title">{item.title}</h3>
      {item.why ? <p className="card__why">{item.why}</p> : null}
      <div className="card__actions">
        <button
          type="button"
          className="card__btn"
          aria-label={`Like ${item.title}`}
          aria-pressed={sent === "like"}
          onClick={() => send("like")}
        >
          Like
        </button>
        <button
          type="button"
          className="card__btn"
          aria-label={`Dislike ${item.title}`}
          aria-pressed={sent === "dislike"}
          onClick={() => send("dislike")}
        >
          Dislike
        </button>
      </div>
    </article>
  );
}
