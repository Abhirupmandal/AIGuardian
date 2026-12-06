import { render, screen } from "@testing-library/react";
import { vi } from "vitest";
import App from "../App";

describe("AI Guardian Dashboard", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => [],
      })
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders title and all five corrected monitoring dimension cards", async () => {
    render(<App />);
    expect(await screen.findByText("AI Guardian")).toBeInTheDocument();
    expect(screen.getByText("Data Drift")).toBeInTheDocument();
    expect(screen.getByText("Model Performance")).toBeInTheDocument();
    expect(screen.getByText("Fairness")).toBeInTheDocument();
    expect(screen.getByText("Security")).toBeInTheDocument();
    expect(screen.getByText("Operational Health")).toBeInTheDocument();
  });
});
