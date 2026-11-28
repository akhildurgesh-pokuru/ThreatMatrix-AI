import { Download, Trash2 } from "lucide-react";
import { useState } from "react";
import { Empty, ErrorMessage, Loading, PageHeader, PlainUrl, RiskBadge } from "../components/ui";
import { useApi } from "../hooks/useApi";
import { api } from "../services/api";
import { int, ms, probability, SHORT } from "../utils/format";

const EMPTY = { model_id: "", prediction: "", date_from: "", date_to: "", search: "" };

export default function History() {
  const [filters, setFilters] = useState(EMPTY);
  const [confirming, setConfirming] = useState(false);
  const [actionError, setActionError] = useState<Error | null>(null);
  const { data, error, loading, reload } = useApi(() => api.history(filters), JSON.stringify(filters));
  const act = async (fn: () => Promise<unknown>) => { setActionError(null); try { await fn(); setConfirming(false); reload(); } catch (e) { setActionError(e as Error); } };
  const set = (key: keyof typeof EMPTY) => (e: { target: { value: string } }) => setFilters({ ...filters, [key]: e.target.value });
  return (
    <>
      <PageHeader title="Scan History" subtitle="Only scans you chose to save appear here. Credentials, query values, fragments and long tokens are redacted before storage.">
        <div className="flex gap-2">
          <a className="btn-ghost" href={api.exportUrl(filters)} download><Download className="h-4 w-4" aria-hidden /> Export CSV</a>
          {confirming ? (
            <><button className="btn bg-red-700 text-white" onClick={() => act(api.clearHistory)}>Delete all records</button><button className="btn-ghost" onClick={() => setConfirming(false)}>Cancel</button></>
          ) : <button className="btn-ghost" disabled={!data?.total} onClick={() => setConfirming(true)}><Trash2 className="h-4 w-4" aria-hidden /> Clear history</button>}
        </div>
      </PageHeader>
      <div className="card mb-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <label className="label">Model<select className="field" value={filters.model_id} onChange={set("model_id")}><option value="">All</option>{Object.entries(SHORT).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
        <label className="label">Prediction<select className="field" value={filters.prediction} onChange={set("prediction")}><option value="">All</option><option value="benign">Benign</option><option value="malicious">Malicious</option></select></label>
        <label className="label">From (UTC)<input type="date" className="field" value={filters.date_from} onChange={set("date_from")} /></label>
        <label className="label">To (UTC)<input type="date" className="field" value={filters.date_to} onChange={set("date_to")} /></label>
        <label className="label">Search URL<input className="field" value={filters.search} maxLength={200} onChange={set("search")} /></label>
      </div>
      {actionError && <ErrorMessage error={actionError} />}
      {loading && !data && <Loading />}
      {error && <ErrorMessage error={error} retry={reload} />}
      {data && !data.items.length && <Empty>No saved scans match. Tick “Save to history” on the URL Scanner to record one.</Empty>}
      {data && data.items.length > 0 && (
        <div className="card overflow-x-auto p-0">
          <p className="px-3 pt-3 text-xs text-slate-500">Showing {data.items.length} of {int(data.total)} records.</p>
          <table className="w-full"><thead><tr>{["Date and time", "Redacted URL", "Model", "Prediction", "Risk", "Probability", "Latency", ""].map((h) => <th key={h} className="th">{h}</th>)}</tr></thead>
            <tbody>{data.items.map((r) => <tr key={r.id} className="border-t"><td className="td whitespace-nowrap">{new Date(r.timestamp).toLocaleString()}</td><td className="td max-w-sm"><PlainUrl url={r.url} /></td><td className="td">{SHORT[r.model_id] ?? r.model_id}</td><td className="td capitalize">{r.prediction}</td><td className="td"><RiskBadge level={r.risk_level} /></td><td className="td">{probability(r.malicious_probability)}</td><td className="td whitespace-nowrap">{ms(r.inference_time_ms)}</td><td className="td"><button className="rounded p-1 text-slate-500 hover:text-red-700" aria-label={`Delete record ${r.id}`} onClick={() => act(() => api.deleteRecord(r.id))}><Trash2 className="h-4 w-4" /></button></td></tr>)}</tbody></table>
        </div>
      )}
    </>
  );
}
