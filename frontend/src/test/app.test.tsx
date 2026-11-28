import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { NAV } from "../components/Layout";
import { probability, urlProblem } from "../utils/format";

const prediction = { model_id: "cnn", model_name: "Character CNN", model_version: "test-v", available: true, prediction: "malicious", malicious_probability: 0.93, risk_level: "likely_malicious", decision_threshold: 0.4, risk_bands: { suspicious_from: 0.3, malicious_from: 0.7 }, inference_time_ms: 3.2, calibration_method: "sigmoid" };
const features = { analysed_form: "bad.test", https: true, https_note: "note", parts: { subdomain: "", domain: "bad", suffix: "test", port: "", path: "", query: "", fragment: "" }, features: Object.fromEntries(["url_length", "hostname_length", "num_dots", "num_subdomains", "path_depth", "num_digits", "num_special", "url_entropy", "host_entropy", "num_query_params"].map((k) => [k, 1])), indicators: [] };
const models = { profile: "development", default_model: "cnn", ensemble: null, models: [{ model_id: "cnn", display_name: "Character CNN", available: true }, { model_id: "svm", display_name: "Linear SVM", available: false }] };

let calls: { path: string; body: unknown }[] = [];
let failure: { status: number; message: string } | null = null;

beforeEach(() => {
  calls = []; failure = null;
  // Recharts measures its container; jsdom has no ResizeObserver.
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  vi.stubGlobal("fetch", vi.fn(async (path: string, init?: RequestInit) => {
    calls.push({ path, body: init?.body ? JSON.parse(init.body as string) : null });
    const reply = (status: number, body: unknown) => ({ ok: status < 400, status, json: async () => body }) as Response;
    if (failure && path === "/api/predict") return reply(failure.status, { error: { code: "x", message: failure.message } });
    if (path === "/api/models") return reply(200, models);
    if (path === "/api/predict") return reply(200, prediction);
    if (path === "/api/features") return reply(200, features);
    if (path === "/api/predict/all") return reply(200, { default_model: "cnn", default_result: prediction, results: [prediction, { model_id: "svm", model_name: "Linear SVM", available: false, error: "not trained" }], ensemble: null, agreement: { models_run: 1, malicious_votes: 1, benign_votes: 0, unanimous: true, note: "Votes are not a probability." } });
    if (path.startsWith("/api/history")) return reply(200, { total: 0, items: [] });
    return reply(404, { error: { code: "not_found", message: "Not available in this test." } });
  }));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

const open = (path: string) => render(<MemoryRouter initialEntries={[path]}><App /></MemoryRouter>);

describe("helpers", () => {
  it("validates URLs", () => {
    expect(urlProblem("")).toBeTruthy();
    expect(urlProblem("example.com")).toContain("http");
    expect(urlProblem("javascript:alert(1)")).toBeTruthy();
    expect(urlProblem("https://example.com")).toBeNull();
  });
  it("never rounds a probability to certainty", () => {
    expect(probability(0.99999)).toBe(">99.9%");
    expect(probability(0)).toBe("<0.1%");
    expect(probability(null)).toBe("—");
  });
});

describe("scanner", () => {
  it("blocks invalid input without calling the backend", async () => {
    open("/scanner");
    await userEvent.type(screen.getByLabelText("URL to analyse"), "not-a-url");
    await userEvent.click(screen.getByRole("button", { name: "Analyze URL" }));
    expect(screen.getByRole("alert").textContent).toContain("http://");
    expect(calls.some((c) => c.path === "/api/predict")).toBe(false);
  });

  it("sends the URL and shows the backend result as inert text", async () => {
    open("/scanner");
    await screen.findByRole("option", { name: "Linear SVM — not trained" });
    await userEvent.type(screen.getByLabelText("URL to analyse"), "https://bad.test");
    await userEvent.click(screen.getByRole("button", { name: "Analyze URL" }));
    expect(await screen.findByText("93.0%")).toBeTruthy();
    expect(screen.getAllByText("Likely malicious").length).toBeGreaterThan(0);
    expect(calls.find((c) => c.path === "/api/predict")?.body).toEqual({ url: "https://bad.test", model_id: null, save_history: false });
    expect(document.querySelector('a[href*="bad.test"]')).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Clear" }));
    expect(screen.queryByText("93.0%")).toBeNull();
  });

  it("shows backend errors", async () => {
    failure = { status: 503, message: "Model has no trained artifact." };
    open("/scanner");
    await userEvent.type(screen.getByLabelText("URL to analyse"), "https://bad.test");
    await userEvent.click(screen.getByRole("button", { name: "Analyze URL" }));
    expect(await screen.findByText("Model has no trained artifact.")).toBeTruthy();
  });
});

describe("comparison and navigation", () => {
  it("lists available and unavailable models", async () => {
    open("/compare");
    await userEvent.type(await screen.findByLabelText("URL to analyse"), "https://bad.test");
    await userEvent.click(screen.getByRole("button", { name: "Compare All Models" }));
    const svm = await screen.findByRole("article", { name: "Linear SVM" });
    expect(within(svm).getByText(/not trained/)).toBeTruthy();
    expect(screen.getByText(/Votes are not a probability/)).toBeTruthy();
  });

  it("reaches every page from the navigation", async () => {
    open("/");
    for (const [, label] of NAV) {
      await userEvent.click(within(screen.getByRole("navigation")).getByRole("link", { name: label }));
      const title = label === "Overview" ? "Overview" : label;
      expect(await screen.findByRole("heading", { level: 1, name: title }).catch(() => screen.findByRole("alert"))).toBeTruthy();
    }
  });
});
