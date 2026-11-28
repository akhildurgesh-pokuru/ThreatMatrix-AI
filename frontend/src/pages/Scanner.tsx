import { useEffect, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import ExplanationView, { Indicators } from "../components/Explanation";
import ResultPanel from "../components/ResultPanel";
import UrlCharacteristics from "../components/UrlCharacteristics";
import UrlForm from "../components/UrlForm";
import { ErrorMessage, Loading, PageHeader } from "../components/ui";
import { useApi } from "../hooks/useApi";
import { api } from "../services/api";
import type { Explanation, Features, Prediction } from "../types/api";
import { urlProblem } from "../utils/format";

export default function Scanner() {
  const location = useLocation();
  const navigate = useNavigate();
  const models = useApi(api.models);
  const [url, setUrl] = useState<string>(location.state?.url ?? "");
  const [model, setModel] = useState("");
  const [save, setSave] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [result, setResult] = useState<Prediction | null>(null);
  const [features, setFeatures] = useState<Features | null>(null);
  const [explanation, setExplanation] = useState<Explanation | null>(null);
  const [explaining, setExplaining] = useState(false);
  const [analysed, setAnalysed] = useState("");
  const sequence = useRef(0);

  const reset = () => { sequence.current++; setError(null); setResult(null); setFeatures(null); setExplanation(null); setBusy(false); setExplaining(false); };

  const analyse = async (target: string) => {
    reset();
    const id = sequence.current;
    setBusy(true);
    try {
      const [prediction, characteristics] = await Promise.all([api.predict(target, model, save), api.features(target)]);
      if (id !== sequence.current) return;
      setResult(prediction); setFeatures(characteristics); setAnalysed(target);
    } catch (e) {
      if (id === sequence.current) setError(e as Error);
    } finally {
      if (id === sequence.current) setBusy(false);
    }
  };

  const explain = async () => {
    const id = sequence.current;
    setExplaining(true); setError(null);
    try {
      const data = await api.explain(analysed, result!.model_id);
      if (id === sequence.current) setExplanation(data);
    } catch (e) {
      if (id === sequence.current) setError(e as Error);
    } finally {
      if (id === sequence.current) setExplaining(false);
    }
  };

  const autoRun = useRef(false);
  useEffect(() => {
    if (!autoRun.current && location.state?.url && !urlProblem(location.state.url)) { autoRun.current = true; void analyse(location.state.url); }
  }); // run once for a URL passed from the overview

  return (
    <>
      <PageHeader title="URL Scanner" subtitle="The URL is analysed as text. It is never opened, resolved or downloaded." />
      <UrlForm url={url} onUrl={(v) => { setUrl(v); }} busy={busy} submitLabel="Analyze URL" models={models.data} model={model} onModel={setModel} onSubmit={analyse} onClear={() => { setUrl(""); reset(); }}>
        <button type="button" className="btn-ghost" disabled={busy} onClick={() => navigate("/compare", { state: { url: url.trim() } })}>Compare All Models</button>
        <label className="ml-2 flex items-center gap-2 text-sm"><input type="checkbox" checked={save} onChange={(e) => setSave(e.target.checked)} /> Save to history (sensitive parts are redacted)</label>
      </UrlForm>
      <div className="mt-5 space-y-4">
        {models.error && <ErrorMessage error={models.error} retry={models.reload} />}
        {busy && <Loading label="Running the model…" />}
        {error && <ErrorMessage error={error} />}
        {result && (
          <>
            <ResultPanel result={result} />
            {features && <UrlCharacteristics data={features} />}
            {!explanation && <button className="btn-primary" disabled={explaining} onClick={explain}>{explaining ? "Computing explanation…" : "Explain this prediction"}</button>}
            {!explanation && result.model_id === "ensemble" && <p className="text-xs text-slate-600">An ensemble has no single explanation: its most heavily weighted member will be explained.</p>}
            {explanation ? <ExplanationView data={explanation} /> : features && <Indicators items={features.indicators} />}
          </>
        )}
      </div>
    </>
  );
}
