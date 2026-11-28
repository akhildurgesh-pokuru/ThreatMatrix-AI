import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import ExplanationView from "../components/Explanation";
import ResultPanel from "../components/ResultPanel";
import UrlCharacteristics from "../components/UrlCharacteristics";
import UrlForm from "../components/UrlForm";
import { Card, Empty, ErrorMessage, Loading, PageHeader } from "../components/ui";
import { useApi } from "../hooks/useApi";
import { api } from "../services/api";
import type { Explanation, Features } from "../types/api";

function GlobalImportance({ model }: { model: string }) {
  const { data, loading, error } = useApi(() => api.globalExplanation(model), model);
  if (loading) return <Loading />;
  if (error || !data) return <Empty>{error?.message ?? "Not available."}</Empty>;
  const source = data.shap ? { rows: data.shap.mean_absolute_shap, label: `Mean |SHAP| (${data.shap.unit})` } : data.permutation_importance ? { rows: data.permutation_importance.features, label: "Permutation importance (drop in average precision)" } : null;
  if (!source) return <Empty>Global importance is not defined for character-only models. Use a local explanation above.</Empty>;
  const rows = source.rows.slice(0, 15);
  return (
    <>
      <p className="mb-2 text-sm text-slate-600">{source.label}, measured on the {data.data} for {data.model_name}. This describes the model overall, not any one URL.</p>
      <div style={{ height: rows.length * 28 + 40 }} role="img" aria-label={rows.map((r) => r.feature).join(", ")}>
        <ResponsiveContainer><BarChart data={rows} layout="vertical" margin={{ left: 8 }}><CartesianGrid strokeDasharray="3 3" horizontal={false} /><XAxis type="number" tick={{ fontSize: 11 }} /><YAxis type="category" dataKey="feature" width={180} tick={{ fontSize: 11 }} interval={0} /><Tooltip formatter={(v: number) => v.toFixed(5)} /><Bar dataKey="importance" fill="#2563eb" isAnimationActive={false} /></BarChart></ResponsiveContainer>
      </div>
    </>
  );
}

export default function Explain() {
  const models = useApi(api.models);
  const [url, setUrl] = useState("");
  const [model, setModel] = useState("cnn_bilstm");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [result, setResult] = useState<{ explanation: Explanation; features: Features } | null>(null);
  const run = async (target: string) => {
    setBusy(true); setError(null); setResult(null);
    try {
      const [explanation, features] = await Promise.all([api.explain(target, model), api.features(target)]);
      setResult({ explanation, features });
    } catch (e) { setError(e as Error); } finally { setBusy(false); }
  };
  const globalModel = model || models.data?.default_model || "xgboost";
  return (
    <>
      <PageHeader title="Explainable AI" subtitle="See which characters or features moved a model's output for a URL, and which features matter to the model overall." />
      <UrlForm url={url} onUrl={setUrl} busy={busy} submitLabel="Explain" models={models.data} model={model} onModel={(v) => { setModel(v); setResult(null); }} onSubmit={run} onClear={() => { setUrl(""); setResult(null); setError(null); }} />
      <div className="mt-5 space-y-4">
        {busy && <Loading label="Computing the explanation…" />}
        {error && <ErrorMessage error={error} />}
        {result && (
          <>
            <ResultPanel result={result.explanation.prediction} />
            <ExplanationView data={result.explanation} />
            <UrlCharacteristics data={result.features} />
          </>
        )}
        <Card title="Global feature importance (model-level)"><GlobalImportance model={globalModel === "ensemble" ? "xgboost" : globalModel} /></Card>
      </div>
    </>
  );
}
