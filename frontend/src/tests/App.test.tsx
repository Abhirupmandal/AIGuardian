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

  it("renders title and all five monitoring dimension cards", async () => {
    render(<App />);
    expect(await screen.findByText("AI Guardian")).toBeInTheDocument();
    expect(screen.getByText("Data & Concept Drift")).toBeInTheDocument();
    expect(screen.getByText("Model Performance")).toBeInTheDocument();
    expect(screen.getByText("Fairness & Bias")).toBeInTheDocument();
    expect(screen.getByText("Safety & Robustness")).toBeInTheDocument();
    expect(screen.getByText("Explainability & Governance")).toBeInTheDocument();
  });
});
