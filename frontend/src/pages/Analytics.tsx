import { useState } from "react";
import { ConfusionMatrix, CurveChart, EpochChart, MetricBar } from "../components/Charts";
import { Card, Empty, ErrorMessage, Loading, PageHeader, ProfileBanner } from "../components/ui";
import { useApi } from "../hooks/useApi";
import { api } from "../services/api";
import type { BinaryMetrics, Subset } from "../types/api";
import { int, ms, num, pct, SHORT } from "../utils/format";

const SUBSETS: Record<Subset, string> = { official: "Official test file", url_overlap_controlled: "URLs not seen in training", domain_overlap_controlled: "Domains not seen in training" };
const QUALITY: [keyof BinaryMetrics, string][] = [["accuracy", "Test accuracy"], ["precision", "Malicious precision"], ["recall", "Malicious recall"], ["f1", "Malicious F1"], ["macro_f1", "Macro F1"], ["balanced_accuracy", "Balanced accuracy"], ["false_positive_rate", "False-positive rate"], ["false_negative_rate", "False-negative rate"]];

export default function Analytics() {
  const metrics = useApi(api.metrics);
  const curves = useApi(api.curves);
  const [subset, setSubset] = useState<Subset>("official");
  const [selected, setSelected] = useState("cnn_bilstm");
  const detail = useApi(() => api.modelMetrics(selected), selected);
  if (metrics.loading) return <Loading />;
  if (metrics.error) return <ErrorMessage error={metrics.error} retry={metrics.reload} />;
  const models = metrics.data!.models;
  const evaluated = models.filter((m) => m.test);
  const pick = (get: (m: (typeof evaluated)[number]) => number | null | undefined) => evaluated.map((m) => ({ id: m.model_id, value: get(m) ?? null }));
  const d = detail.data;
  const test = d?.test?.subsets[subset];
  const history = d?.training?.history;
  return (
    <>
      <PageHeader title="Performance Analytics" subtitle="All values come from saved evaluation files produced by this project's own runs.">
        <div><label htmlFor="subset" className="label">Evaluation split</label><select id="subset" className="field" value={subset} onChange={(e) => setSubset(e.target.value as Subset)}>{Object.entries(SUBSETS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></div>
      </PageHeader>
      <ProfileBanner profile={metrics.data!.profile} />
      {!evaluated.length && <Empty>No test evaluation is available yet. Run <code>python -m evaluation.evaluate_all</code>.</Empty>}
      {evaluated.length > 0 && (
        <>
          <Card title={`Results: ${SUBSETS[subset]}`} className="mb-4">
            <div className="overflow-x-auto"><table className="w-full"><thead><tr>{["Model", "Test rows", "Accuracy", "Precision", "Recall", "F1", "Macro F1", "ROC-AUC", "Avg precision", "FPR", "FNR"].map((h) => <th key={h} className="th">{h}</th>)}</tr></thead>
              <tbody>{models.map((m) => { const s = m.test?.subsets[subset]; return <tr key={m.model_id} className="border-t"><th scope="row" className="td whitespace-nowrap text-left font-semibold">{m.display_name}</th>{s ? <><td className="td">{int(s.samples)}</td><td className="td">{pct(s.accuracy)}</td><td className="td">{pct(s.precision)}</td><td className="td">{pct(s.recall)}</td><td className="td">{num(s.f1)}</td><td className="td">{num(s.macro_f1)}</td><td className="td">{num(s.roc_auc)}</td><td className="td">{num(s.average_precision)}</td><td className="td">{pct(s.false_positive_rate)}</td><td className="td">{pct(s.false_negative_rate)}</td></> : <td className="td text-slate-500" colSpan={10}>pending</td>}</tr>; })}</tbody></table></div>
          </Card>
          <div className="grid gap-4 lg:grid-cols-2">
            {QUALITY.map(([key, title]) => <MetricBar key={key} title={title} data={pick((m) => m.test!.subsets[subset][key])} format={(v) => pct(v)} />)}
            <MetricBar title="Training accuracy" data={models.map((m) => ({ id: m.model_id, value: (m as { train?: BinaryMetrics }).train?.accuracy ?? null }))} format={(v) => pct(v)} />
            <MetricBar title="Validation accuracy" data={models.map((m) => ({ id: m.model_id, value: (m as { validation?: BinaryMetrics }).validation?.accuracy ?? null }))} format={(v) => pct(v)} />
            <MetricBar title="Training duration" log data={pick((m) => (m.test as unknown as { training_seconds?: number }).training_seconds)} format={(v) => `${v.toFixed(1)} s`} />
            <MetricBar title="Median single-URL latency" log data={pick((m) => m.test!.performance?.single_url_latency.median_ms)} format={ms} />
            <MetricBar title="Model size" log data={pick((m) => { const b = (m.test as unknown as { artifact_bytes?: number }).artifact_bytes; return b ? b / 1e6 : null; })} format={(v) => `${v.toFixed(2)} MB`} />
          </div>
          {curves.error && <div className="mt-4"><ErrorMessage error={curves.error} retry={curves.reload} /></div>}
          {curves.data && (
            <div className="mt-4 grid gap-4 xl:grid-cols-2">
              <CurveChart title="ROC curves (official test file)" x="False-positive rate" y="True-positive rate" diagonal series={curves.data.models.map((m) => ({ id: m.model_id, name: SHORT[m.model_id], points: m.roc }))} />
              <CurveChart title="Precision-recall curves (official test file)" x="Recall" y="Precision" series={curves.data.models.map((m) => ({ id: m.model_id, name: SHORT[m.model_id], points: m.pr }))} />
            </div>
          )}
        </>
      )}
      <div className="mt-8 flex flex-wrap items-end justify-between gap-3">
        <h2 className="text-lg font-bold">Model detail</h2>
        <div><label htmlFor="detail" className="label">Model</label><select id="detail" className="field" value={selected} onChange={(e) => setSelected(e.target.value)}>{models.map((m) => <option key={m.model_id} value={m.model_id}>{m.display_name}</option>)}</select></div>
      </div>
      {detail.loading && <Loading />}
      {detail.error && <ErrorMessage error={detail.error} retry={detail.reload} />}
      {d && !detail.loading && (
        <div className="mt-3 grid gap-4 lg:grid-cols-2">
          <Card title={`Confusion matrix: ${SUBSETS[subset]}`}>{test ? <ConfusionMatrix m={test} /> : <Empty>Not evaluated.</Empty>}</Card>
          <Card title="Run details">
            <dl className="space-y-1 text-sm">
              {[["Training rows", int(d.training?.sample_counts?.train)], ["Validation rows", int(d.training?.sample_counts?.validation)], ["Calibration rows", int(d.training?.sample_counts?.calibration)], ["Test rows", int(test?.samples)], ["Training time", d.training?.training_seconds ? `${d.training.training_seconds.toFixed(1)} s` : "—"], ["Calibration", d.calibration?.method ?? "—"], ["Threshold", d.calibration?.threshold.threshold.toFixed(3) ?? "—"], ["p95 latency", ms(d.test?.performance?.single_url_latency.p95_ms)]].map(([k, v]) => <div key={k} className="flex justify-between border-b border-slate-100 py-1"><dt className="text-slate-600">{k}</dt><dd className="font-semibold">{v}</dd></div>)}
            </dl>
            {d.calibration && <p className="mt-2 text-xs text-slate-600">Threshold rule: {d.calibration.threshold.rule}.</p>}
          </Card>
          {history ? (
            <>
              <EpochChart title="Training and validation accuracy" history={history} keys={["accuracy", "val_accuracy"]} />
              <EpochChart title="Training and validation loss" history={history} keys={["loss", "val_loss"]} />
              <p className="text-xs text-slate-500 lg:col-span-2">Best epoch: {d.training?.best_epoch}. Training metrics are averaged during the epoch and use class weights, so they are not directly comparable with validation values.</p>
            </>
          ) : <p className="text-sm text-slate-600 lg:col-span-2">This model is not trained in epochs, so it has no loss curve.</p>}
          {d.test?.by_source && (
            <Card title="Test results by data source" className="lg:col-span-2">
              <p className="mb-2 text-xs text-slate-600">Most sources contain a single class, so this shows where the errors come from.</p>
              <div className="overflow-x-auto"><table className="w-full"><thead><tr>{["Source", "Rows", "Malicious", "Accuracy", "FPR", "FNR"].map((h) => <th key={h} className="th">{h}</th>)}</tr></thead><tbody>{d.test.by_source.map((s) => <tr key={s.source} className="border-t"><td className="td">{s.source}</td><td className="td">{int(s.samples)}</td><td className="td">{int(s.malicious_samples)}</td><td className="td">{pct(s.accuracy)}</td><td className="td">{pct(s.false_positive_rate)}</td><td className="td">{pct(s.false_negative_rate)}</td></tr>)}</tbody></table></div>
            </Card>
          )}
        </div>
      )}
    </>
  );
}
