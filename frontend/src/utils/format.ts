export const pct = (v: number | null | undefined, digits = 2) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(digits)}%`);
export const num = (v: number | null | undefined, digits = 4) => (v === null || v === undefined ? "—" : v.toFixed(digits));
export const int = (v: number | null | undefined) => (v === null || v === undefined ? "—" : v.toLocaleString("en-US"));
export const ms = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${v.toFixed(v < 10 ? 2 : 1)} ms`);

/** Show a probability without rounding it up to a certainty it does not have. */
export function probability(p: number | null | undefined): string {
  if (p === null || p === undefined) return "—";
  if (p > 0.999) return ">99.9%";
  if (p < 0.001) return "<0.1%";
  return `${(p * 100).toFixed(1)}%`;
}

export const RISK = {
  likely_safe: { label: "Likely safe", badge: "bg-green-100 text-green-900 border-green-300", bar: "#15803d" },
  suspicious: { label: "Suspicious", badge: "bg-amber-100 text-amber-900 border-amber-300", bar: "#b45309" },
  likely_malicious: { label: "Likely malicious", badge: "bg-red-100 text-red-900 border-red-300", bar: "#b91c1c" },
} as const;

export const MODEL_COLORS: Record<string, string> = {
  logistic_regression: "#64748b", random_forest: "#15803d", svm: "#a16207", xgboost: "#ea580c",
  gradient_boosting: "#0891b2", mlp: "#db2777", cnn: "#2563eb", bilstm: "#4f46e5", cnn_bilstm: "#7c3aed",
  dual_input_hybrid: "#be123c", ensemble: "#0f172a",
};
export const SHORT: Record<string, string> = {
  logistic_regression: "LogReg", random_forest: "Forest", svm: "SVM", xgboost: "XGBoost", gradient_boosting: "HistGB",
  mlp: "MLP", cnn: "CNN", bilstm: "BiLSTM", cnn_bilstm: "CNN+BiLSTM", dual_input_hybrid: "Dual", ensemble: "Ensemble",
};

/** Client-side hint only; the backend performs the authoritative validation. */
export function urlProblem(value: string): string | null {
  const url = value.trim();
  if (!url) return "Enter a URL to analyse.";
  if (!/^https?:\/\//i.test(url)) return "Start the URL with http:// or https://.";
  if (/\s/.test(url)) return "The URL contains spaces. Encode them as %20.";
  if (url.length > 2048) return "The URL is longer than 2048 characters.";
  return null;
}
