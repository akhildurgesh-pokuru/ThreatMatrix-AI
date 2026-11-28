import { useEffect, useRef, useState } from "react";
import { useLocation } from "react-router-dom";
import { MetricBar } from "../components/Charts";
import ResultPanel from "../components/ResultPanel";
import UrlForm from "../components/UrlForm";
import { ErrorMessage, Loading, Note, PageHeader, RiskBadge } from "../components/ui";
import { api } from "../services/api";
import type { PredictAll } from "../types/api";
import { ms, probability, urlProblem } from "../utils/format";

export default function Compare() {
  const location = useLocation();
  const [url, setUrl] = useState<string>(location.state?.url ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [data, setData] = useState<PredictAll | null>(null);

  const run = async (target: string) => {
    setBusy(true); setError(null); setData(null);
    try { setData(await api.predictAll(target, false)); } catch (e) { setError(e as Error); } finally { setBusy(false); }
  };
  const autoRun = useRef(false);
  useEffect(() => {
    if (!autoRun.current && location.state?.url && !urlProblem(location.state.url)) { autoRun.current = true; void run(location.state.url); }
  });

  return (
    <>
      <PageHeader title="Model Comparison" subtitle="Run one URL through every trained model." />
      <UrlForm url={url} onUrl={setUrl} busy={busy} submitLabel="Compare All Models" onSubmit={run} onClear={() => { setUrl(""); setData(null); setError(null); }} />
      <div className="mt-5 space-y-4">
        {busy && <Loading label="Running every model (the first request also loads them)…" />}
        {error && <ErrorMessage error={error} />}
        {data && (
          <>
            {data.default_result && <ResultPanel result={data.default_result} title="Default production model result" />}
            <Note>{data.agreement.malicious_votes} of {data.agreement.models_run} models say <strong>malicious</strong>, {data.agreement.benign_votes} say <strong>benign</strong> ({data.agreement.unanimous ? "unanimous" : "they disagree"}). {data.agreement.note}</Note>
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
              {data.results.map((r) => (
                <article key={r.model_id} className="card" aria-label={r.model_name}>
                  <div className="flex items-start justify-between gap-2"><h2 className="text-sm font-semibold">{r.model_name}</h2>{r.model_id === data.default_model && <span className="rounded bg-brand-50 px-2 text-xs font-semibold text-brand-700">default</span>}</div>
                  {r.available ? (
                    <>
                      <div className="mt-2 flex items-center justify-between"><span className="text-xl font-bold capitalize">{r.prediction}</span><RiskBadge level={r.risk_level} /></div>
                      <dl className="mt-3 grid grid-cols-3 gap-2 text-xs"><div><dt className="text-slate-500">Probability</dt><dd className="font-semibold">{probability(r.malicious_probability)}</dd></div><div><dt className="text-slate-500">Threshold</dt><dd className="font-semibold">{r.decision_threshold?.toFixed(3)}</dd></div><div><dt className="text-slate-500">Latency</dt><dd className="font-semibold">{ms(r.inference_time_ms)}</dd></div></dl>
                      <p className="mt-2 text-xs text-green-800">Available</p>
                    </>
                  ) : <p className="mt-2 text-sm text-slate-600">Unavailable: {r.error}</p>}
                </article>
              ))}
            </div>
            {data.ensemble && <p className="text-sm">Soft-voting ensemble ({Object.keys(data.ensemble.members ?? {}).join(", ")}): <strong className="capitalize">{data.ensemble.prediction}</strong>, probability {probability(data.ensemble.malicious_probability)}.</p>}
            <MetricBar title="Estimated malicious probability by model" data={data.results.filter((r) => r.available).map((r) => ({ id: r.model_id, value: r.malicious_probability }))} format={(v) => probability(v)} />
          </>
        )}
      </div>
    </>
  );
}
