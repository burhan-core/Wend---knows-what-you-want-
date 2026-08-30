/**
 * One domain's rail.
 *
 * A labelled region rather than a bare div, so the five rails are navigable by
 * landmark - on a screen that is mostly horizontally-scrolling lists, "movie"
 * and "book" are the only things distinguishing one strip from the next.
 */

import ItemCard from "@/components/ItemCard";
import type { Feedback, Rail as RailData } from "@/lib/types";

const DOMAIN_LABELS: Record<string, string> = {
  movie: "Films",
  music: "Music",
  book: "Books",
  restaurant: "Places to eat",
  recipe: "Things to cook",
};

interface Props {
  rail: RailData;
  onFeedback: (recId: string, feedback: Feedback) => void;
}

export default function Rail({ rail, onFeedback }: Props) {
  const label = DOMAIN_LABELS[rail.domain] ?? rail.domain;

  return (
    // aria-label carries the raw domain too, so the accessible name stays stable
    // if the display label is reworded. Plain hyphen, not an em-dash: the screen
    // reader announces the separator, and an em-dash reads as a long pause.
    <section className="rail" aria-label={`${rail.domain} - ${label}`}>
      <h2 className="rail__heading">{label}</h2>
      <div className="rail__track">
        {rail.items.map((item) => (
          <ItemCard key={item.rec_id} item={item} onFeedback={onFeedback} />
        ))}
      </div>
    </section>
  );
}
