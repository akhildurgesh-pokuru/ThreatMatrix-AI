import { ArrowRight } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { NAV } from "../components/Layout";
import UrlForm from "../components/UrlForm";
import { Card, ErrorMessage, Loading, PageHeader, ProfileBanner, Stat } from "../components/ui";
import { useApi } from "../hooks/useApi";
import { api } from "../services/api";
import { int, pct } from "../utils/format";

export default function Overview() {
  const { data, error, loading, reload } = useApi(api.overview);
  const [url, setUrl] = useState("");
  const navigate = useNavigate();
  const rows = data?.comparison?.rows.filter((r) => r.status === "evaluated") ?? [];
  const chosen = rows.find((r) => r.model_id === data?.default_model);
  const train = data?.dataset.audit?.train;
  return (
    <>
      <PageHeader title="Overview" subtitle="Detects malicious URLs from their text alone, using classical, deep and hybrid CNN + BiLSTM models trained on the supplied Kaggle dataset." />
      <div className="mb-6">
        <UrlForm url={url} onUrl={setUrl} busy={false} submitLabel="Analyze URL" onSubmit={(u) => navigate("/scanner", { state: { url: u } })} />
      </div>
      {loading && <Loading />}
      {error && <ErrorMessage error={error} retry={reload} />}
      {data && (
        <>
          <ProfileBanner profile={data.profile} />
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Stat label="Trained models" value={`${data.models_available} / ${data.models_total}`} hint="calibrated and ready" />
            <Stat label="Training file" value={train ? int(train.rows) : "—"} hint={train ? `${int(train.labels["1"])} malicious rows` : "dataset audit not available"} />
            <Stat label="Default model test macro F1" value={chosen ? (chosen.macro_f1 as number).toFixed(4) : "—"} hint={chosen ? `${chosen.model} · recall ${pct(chosen.recall as number)}` : "not evaluated yet"} />
            <Stat label="Saved scans" value={data.history_enabled ? int(data.total_scans) : "off"} hint={data.history_enabled ? "only when you opt in" : "history disabled"} />
          </div>
          <div className="mt-6 grid gap-4 lg:grid-cols-2">
            <Card title="Default production model">
              <p className="text-lg font-bold">{chosen?.model ?? data.default_model ?? "None selected"}</p>
              <p className="mt-1 text-sm text-slate-600">{data.default_model_reason ?? "Train and finalise the models to select one."}</p>
              <p className="mt-2 text-sm text-slate-600">The Hybrid CNN + BiLSTM stays available as the primary research model.</p>
            </Card>
            <Card title="Held-out performance">
              {rows.length ? (
                <div className="overflow-x-auto"><table className="w-full"><thead><tr><th className="th">Model</th><th className="th">Accuracy</th><th className="th">Recall</th><th className="th">Macro F1</th></tr></thead>
                  <tbody>{[...rows].sort((a, b) => (b.macro_f1 as number) - (a.macro_f1 as number)).map((r) => <tr key={r.model_id} className="border-t"><td className="td">{r.model}</td><td className="td">{pct(r.test_accuracy as number)}</td><td className="td">{pct(r.recall as number)}</td><td className="td">{(r.macro_f1 as number).toFixed(4)}</td></tr>)}</tbody></table></div>
              ) : <p className="text-sm text-slate-600">No test results yet.</p>}
            </Card>
          </div>
        </>
      )}
      <div className="mt-6 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {NAV.slice(1).map(([to, label, Icon]) => <Link key={to} to={to} className="card flex items-center gap-3 hover:border-brand-500"><Icon className="h-5 w-5 text-brand-600" aria-hidden /><span className="flex-1 text-sm font-semibold">{label}</span><ArrowRight className="h-4 w-4" aria-hidden /></Link>)}
      </div>
    </>
  );
}
