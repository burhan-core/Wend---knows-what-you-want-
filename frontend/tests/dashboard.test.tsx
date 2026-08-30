/**
 * The dashboard: rails, mood, drift.
 *
 * Written against the payload documented in docs/API_SPEC.md rather than against
 * whatever the running backend happens to return, so a drift between spec and
 * client fails here rather than in a browser.
 *
 * The three states that matter are loading, loaded and failed. The failed state
 * gets a real test because a recommender that silently renders nothing looks
 * identical to one with no recommendations (ADR-0008's "a recommender fails
 * quietly"), and that is the failure this project cares most about.
 */

import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import Dashboard from "@/components/Dashboard";
import type { Dashboard as DashboardPayload } from "@/lib/types";

const PAYLOAD: DashboardPayload = {
  mood_state: { dominant: "melancholic", confidence: 0.62, sampled_events: 12 },
  rails: [
    {
      domain: "movie",
      items: [
        {
          item_id: "i1",
          title: "Blade Runner",
          why: "Because you loved Heat.",
          image_url: null,
          rec_id: "r1",
        },
        {
          item_id: "i2",
          title: "Solaris",
          why: null,
          image_url: null,
          rec_id: "r2",
        },
      ],
    },
    {
      domain: "book",
      items: [
        {
          item_id: "i3",
          title: "Snow Crash",
          why: "Because you loved Blade Runner, a movie with a similar feel.",
          image_url: null,
          rec_id: "r3",
        },
      ],
    },
  ],
  drift: {
    changepoint_detected: true,
    last_changepoint_at: "2026-08-02T00:00:00Z",
    active_cluster: 1,
  },
};

function mockFetchOnce(payload: unknown, ok = true) {
  const fetchMock = vi.fn().mockResolvedValue({
    ok,
    status: ok ? 200 : 500,
    json: async () => payload,
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("Dashboard", () => {
  it("shows a loading state before the first response", () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(() => new Promise(() => {})),
    );
    render(<Dashboard />);
    expect(screen.getByRole("status")).toBeInTheDocument();
  });

  it("renders a rail per domain, labelled", async () => {
    mockFetchOnce(PAYLOAD);
    render(<Dashboard />);
    expect(await screen.findByRole("region", { name: /movie/i })).toBeInTheDocument();
    expect(screen.getByRole("region", { name: /book/i })).toBeInTheDocument();
  });

  it("renders every item's title", async () => {
    mockFetchOnce(PAYLOAD);
    render(<Dashboard />);
    expect(await screen.findByText("Blade Runner")).toBeInTheDocument();
    expect(screen.getByText("Solaris")).toBeInTheDocument();
    expect(screen.getByText("Snow Crash")).toBeInTheDocument();
  });

  it("shows the why line when there is one", async () => {
    mockFetchOnce(PAYLOAD);
    render(<Dashboard />);
    expect(await screen.findByText("Because you loved Heat.")).toBeInTheDocument();
  });

  it("renders an item whose why is null without inventing one", async () => {
    // ADR-0006: explanations degrade gracefully - a missing key drops the line
    // and leaves the ranking untouched. The card must survive that.
    mockFetchOnce(PAYLOAD);
    render(<Dashboard />);
    const card = (await screen.findByText("Solaris")).closest("article")!;
    expect(card).toBeInTheDocument();
    expect(card.textContent).toContain("Solaris");
    expect(card.textContent).not.toMatch(/because/i);
  });

  it("applies the mood palette to the background", async () => {
    mockFetchOnce(PAYLOAD);
    const { container } = render(<Dashboard />);
    await screen.findByText("Blade Runner");
    const root = container.querySelector("[data-mood]") as HTMLElement;
    expect(root.dataset.mood).toBe("melancholic");
    // ADR-0007: the palette reaches the DOM as --mood-color-*, in OKLCH.
    expect(root.style.getPropertyValue("--mood-color-1")).toMatch(/^oklch\(/);
  });

  it("falls back to the neutral palette when no mood is recorded", async () => {
    mockFetchOnce({ ...PAYLOAD, mood_state: { dominant: null, confidence: 0, sampled_events: 0 } });
    const { container } = render(<Dashboard />);
    await screen.findByText("Blade Runner");
    const root = container.querySelector("[data-mood]") as HTMLElement;
    expect(root.dataset.mood).toBe("neutral");
  });

  it("surfaces a changepoint rather than hiding it", async () => {
    mockFetchOnce(PAYLOAD);
    render(<Dashboard />);
    expect(await screen.findByText(/taste (has )?shifted|changepoint/i)).toBeInTheDocument();
  });

  it("says so when the request fails, instead of rendering an empty page", async () => {
    // The failure this project fears: a quiet recommender is indistinguishable
    // from one with nothing to say.
    mockFetchOnce({}, false);
    render(<Dashboard />);
    expect(await screen.findByRole("alert")).toBeInTheDocument();
  });

  it("distinguishes an empty catalog from a failure", async () => {
    mockFetchOnce({ ...PAYLOAD, rails: [] });
    render(<Dashboard />);
    expect(await screen.findByText(/nothing to show yet|log something/i)).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("posts feedback keyed on the rec_id of that serving", async () => {
    const fetchMock = mockFetchOnce(PAYLOAD);
    render(<Dashboard />);
    await screen.findByText("Blade Runner");

    const card = screen.getByText("Blade Runner").closest("article")!;
    // Anchored: an unanchored /like/i also matches "Dislike".
    const like = within(card).getByRole("button", { name: /^Like / });
    await userEvent.click(like);

    await waitFor(() => {
      const posted = fetchMock.mock.calls.find(([url]) => String(url).includes("/feedback"));
      expect(posted).toBeTruthy();
      expect(String(posted![0])).toContain("/api/v1/recommendations/r1/feedback");
      expect(JSON.parse(posted![1].body)).toEqual({ feedback: "like" });
    });
  });
});
