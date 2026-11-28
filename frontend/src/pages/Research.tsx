import type { ReactNode } from "react";
import { Card, ErrorMessage, PageHeader } from "../components/ui";
import { useApi } from "../hooks/useApi";
import { api } from "../services/api";
import { int, num, pct } from "../utils/format";

const Flow = ({ steps, label }: { steps: string[]; label: string }) => (
  <figure><figcaption className="mb-2 text-sm font-semibold">{label}</figcaption>
    <ol className="flex flex-wrap items-center gap-y-2">{steps.map((s, i) => <li key={s} className="flex items-center"><span className="rounded-lg border border-brand-500 bg-brand-50 px-3 py-1.5 text-xs font-medium">{s}</span>{i < steps.length - 1 && <span aria-hidden className="px-1.5 text-slate-400">→</span>}</li>)}</ol>
  </figure>
);
const List = ({ items }: { items: ReactNode[] }) => <ul className="list-disc space-y-1 pl-5 text-sm text-slate-700">{items.map((x, i) => <li key={i}>{x}</li>)}</ul>;

export default function Research() {
  const dataset = useApi(api.dataset);
  const comparison = useApi(api.comparison);
  const a = dataset.data?.audit;
  const split = dataset.data?.split?.partitions;
  return (
    <div className="space-y-4">
      <PageHeader title="Research & Methodology" />
      <Card title="Problem statement and objectives">
        <p className="mb-2 text-sm">Rule and blacklist approaches struggle with new, obfuscated malicious URLs, and many learned detectors give no explanation.</p>
        <List items={["Classify a URL as benign or malicious from its text.", "Compare classical, neural, convolutional, recurrent and hybrid models under one leakage-safe protocol.", "Explain predictions with model-derived attributions.", "Provide a usable, privacy-preserving application that can be retrained."]} />
      </Card>
      <Card title="Reference paper">
        <p className="text-sm">“Detection of Malicious URLs Using a Hybrid Data-driven Adaptable Framework”, 2026 2nd International Conference on Advances in Intelligent Computing and Applications (AICAPS). DOI: 10.1109/AICAPS68631.2026.11452850.</p>
        <p className="mt-2 text-sm text-slate-700">This project is a <strong>research-inspired adaptation</strong>. The paper uses ISCX-URL2016; this project uses a different Kaggle dataset. The paper reports different CNN + BiLSTM accuracies in different sections, so its figures are neither reproduced nor claimed here.</p>
      </Card>
      <Card title="Dataset">
        {dataset.error && <ErrorMessage error={dataset.error} retry={dataset.reload} />}
        {a ? <p className="text-sm">Training file: <strong>{int(a.train.rows)}</strong> rows ({int(a.train.labels["0"])} benign, {int(a.train.labels["1"])} malicious, {int(a.train.unique_registrable_domains)} registrable domains). Test file: <strong>{int(a.test.rows)}</strong> rows.</p> : <p className="text-sm">Dataset audit not available.</p>}
        {split && <p className="mt-1 text-sm">Used by these models: {Object.entries(split).map(([k, v]) => `${int(v.rows)} ${k}`).join(", ")} rows, with no domain shared between partitions.</p>}
        <p className="mt-2 text-sm text-amber-900">Known bias: nearly every data source contains one class only, and several benign sources contain bare domains only. High test scores can partly reflect how the data was collected.</p>
      </Card>
      <Card title="Pipelines">
        <div className="space-y-4">
          <Flow label="Data preparation" steps={["Raw CSV", "Audit", "Canonicalise URL", "Remove duplicates and conflicts", "Domain-grouped split", "Fit preprocessing on training only"]} />
          <Flow label="Pipeline A — LR, Random Forest, SVM, XGBoost, Gradient Boosting, MLP" steps={["URL", "Parse offline", "Lexical features", "Saved preprocessor", "Model", "Calibration", "Threshold"]} />
          <Flow label="Pipeline B — CNN, BiLSTM" steps={["URL", "Character ids", "Pad / truncate", "Embedding", "Conv or BiLSTM", "Dense", "Calibration", "Threshold"]} />
          <Flow label="Primary research model — Hybrid CNN + BiLSTM" steps={["Character ids", "Embedding 64", "Conv1D", "MaxPooling 2", "BiLSTM 64+64", "Dense 64", "Dropout", "Sigmoid"]} />
          <Flow label="Project extension — Dual-input hybrid" steps={["CNN-BiLSTM branch + numerical dense branch", "Concatenate", "Dense 128", "Dense 64", "Sigmoid"]} />
        </div>
      </Card>
      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Features and tokenisation"><List items={["Lexical features: lengths, character counts, host, path and query structure, entropies and keyword hits, plus frequent-TLD indicators.", "Characters: vocabulary built from training URLs only, with padding and unknown ids; post-padding and post-truncation.", "The dataset's own feature columns are not used: their definitions are unpublished, so they cannot be recomputed at inference time."]} /></Card>
        <Card title="Explainable AI"><List items={["Linear models: coefficient × standardised value.", "Tree ensembles: TreeSHAP.", "MLP: integrated gradients.", "CNN, BiLSTM, hybrid: character and segment occlusion.", "Global: permutation importance and mean |SHAP|."]} /></Card>
      </div>
      <Card title="Experimental results (official test file)">
        {comparison.data ? <div className="overflow-x-auto"><table className="w-full"><thead><tr>{["Model", "Accuracy", "Recall", "Macro F1", "Unseen-domain macro F1"].map((h) => <th key={h} className="th">{h}</th>)}</tr></thead><tbody>{comparison.data.rows.filter((r) => r.status === "evaluated").map((r) => <tr key={r.model_id} className="border-t"><td className="td">{r.model}</td><td className="td">{pct(r.test_accuracy as number)}</td><td className="td">{pct(r.recall as number)}</td><td className="td">{num(r.macro_f1 as number)}</td><td className="td">{num(r.domain_controlled_macro_f1 as number)}</td></tr>)}</tbody></table></div> : <p className="text-sm text-slate-600">Not available yet.</p>}
      </Card>
      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Limitations"><List items={["URL text only: no page content, DNS, WHOIS or reputation data.", "Source and URL-shape bias in the dataset.", "The data is a snapshot; attacker behaviour drifts.", "Calibrated probabilities hold only for data like the calibration set.", "Models were trained on a sample of the data on a laptop CPU."]} /></Card>
        <Card title="Future scope"><List items={["Balanced, time-split data with benign URLs that have paths.", "Full-data training on a GPU.", "Character transformers and adversarial robustness tests.", "Optional sandboxed content analysis as a separate signal."]} /></Card>
      </div>
    </div>
  );
}
