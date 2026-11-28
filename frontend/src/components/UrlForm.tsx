import { useState, type FormEvent, type ReactNode } from "react";
import type { ModelList } from "../types/api";
import { urlProblem } from "../utils/format";

interface Props {
  url: string; onUrl: (v: string) => void; onSubmit: (url: string) => void; busy: boolean; submitLabel: string;
  models?: ModelList | null; model?: string; onModel?: (v: string) => void; children?: ReactNode; onClear?: () => void;
}

export default function UrlForm({ url, onUrl, onSubmit, busy, submitLabel, models, model, onModel, children, onClear }: Props) {
  const [problem, setProblem] = useState<string | null>(null);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const found = urlProblem(url);
    setProblem(found);
    if (!found) onSubmit(url.trim());
  };
  const ensemble = models?.ensemble;
  return (
    <form onSubmit={submit} noValidate className="card space-y-3">
      <div>
        <label htmlFor="url" className="label">URL to analyse</label>
        <input id="url" className="field font-mono" value={url} maxLength={4000} autoComplete="off" spellCheck={false}
          placeholder="https://example.com/path" aria-invalid={!!problem} aria-describedby={problem ? "url-error" : undefined}
          onChange={(e) => { onUrl(e.target.value); setProblem(null); }} />
        {problem && <p id="url-error" role="alert" className="mt-1 text-sm text-red-700">{problem}</p>}
      </div>
      {onModel && (
        <div className="max-w-md">
          <label htmlFor="model" className="label">Model</label>
          <select id="model" className="field" value={model} onChange={(e) => onModel(e.target.value)}>
            <option value="">Default model{models?.default_model ? ` (${models.models.find((m) => m.model_id === models.default_model)?.display_name ?? "ensemble"})` : ""}</option>
            {models?.models.map((m) => <option key={m.model_id} value={m.model_id} disabled={!m.available}>{m.display_name}{m.available ? "" : " — not trained"}</option>)}
            {ensemble && submitLabel !== "Explain" && <option value="ensemble">Soft-voting ensemble</option>}
          </select>
        </div>
      )}
      <div className="flex flex-wrap items-center gap-2">
        <button type="submit" className="btn-primary" disabled={busy}>{busy ? "Analysing…" : submitLabel}</button>
        {children}
        {onClear && <button type="button" className="btn-ghost" onClick={() => { setProblem(null); onClear(); }}>Clear</button>}
      </div>
    </form>
  );
}
