/**
 * Phase 0 gate: the PWA shell renders and the manifest is well-formed.
 * The mesh gradient, grain overlay and OKLCH mood mapping are covered in Phase 1.
 */
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import manifest from "../public/manifest.json";
import Home from "@/app/page";

describe("PWA shell", () => {
  it("renders the dashboard landmark", () => {
    render(<Home />);
    expect(screen.getByRole("main")).toBeInTheDocument();
  });

  it("has an installable manifest", () => {
    expect(manifest.name).toBeTruthy();
    expect(manifest.start_url).toBe("/");
    expect(manifest.display).toBe("standalone");
    expect(manifest.icons.length).toBeGreaterThan(0);
  });
});
