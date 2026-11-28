import { ShieldAlert, ShieldCheck, ShieldQuestion } from "lucide-react";
import type { Prediction } from "../types/api";
import { ms, probability, RISK } from "../utils/format";
import { PlainUrl, RiskBadge } from "./ui";

export default function ResultPanel({ result, title = "Result" }: { result: Prediction; title?: string }) {
  const p = result.malicious_probability;
  const Icon = result.risk_level === "likely_safe" ? ShieldCheck : result.risk_level === "suspicious" ? ShieldQuestion : ShieldAlert;
  const color = RISK[result.risk_level].bar;
  const bands = result.risk_bands;
  return (
    <section className="card border-l-8" style={{ borderLeftColor: color }} aria-live="polite">
      <div className="flex flex-wrap items-center gap-4">
        <Icon className="h-12 w-12" style={{ color }} aria-hidden />
        <div className="flex-1">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">{title}</div>
          <div className="text-2xl font-bold capitalize">{result.prediction}</div>
          <RiskBadge level={result.risk_level} />
        </div>
        <div className="text-right">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-500">Estimated malicious probability</div>
          <div className="text-3xl font-bold">{probability(p)}</div>
        </div>
      </div>
      {p !== null && (
        <div className="mt-4">
          <div className="relative h-3 rounded-full bg-slate-200" role="img" aria-label={`Probability ${probability(p)}, decision threshold ${result.decision_threshold}`}>
            <div className="h-3 rounded-full" style={{ width: `${p * 100}%`, background: color }} />
            {result.decision_threshold !== null && <div className="absolute -top-1 h-5 w-0.5 bg-slate-900" style={{ left: `${result.decision_threshold * 100}%` }} />}
          </div>
          <div className="mt-1 text-xs text-slate-500">Black marker: decision threshold. Bands: likely safe below {bands.suspicious_from.toFixed(3)}, likely malicious from {bands.malicious_from.toFixed(3)}.</div>
        </div>
      )}
      <dl className="mt-4 grid gap-3 text-sm sm:grid-cols-2 lg:grid-cols-5">
        {[["Model", result.model_name], ["Version", result.model_version ?? "—"], ["Prediction time", ms(result.inference_time_ms)],
          ["Decision threshold", result.decision_threshold?.toFixed(3) ?? "—"], ["Calibration", result.calibration_method ?? "—"]].map(([k, v]) => (
          <div key={k}><dt className="text-xs text-slate-500">{k}</dt><dd className="break-words font-medium">{v}</dd></div>
        ))}
      </dl>
      {result.analysed_form && <p className="mt-3 text-xs text-slate-600">Analysed form (scheme and “www.” removed): <PlainUrl url={result.analysed_form} /></p>}
      {result.prediction === "malicious" && /[/?]/.test(result.analysed_form ?? "") && (
        <p className="mt-3 rounded-lg border border-amber-300 bg-amber-50 p-2 text-xs text-amber-900">Known limitation: legitimate links with long paths or ID codes are sometimes flagged with high probability, because few such links were in the benign training data.</p>
      )}
      <p className="mt-3 text-xs text-slate-600">A model estimate is not a guarantee. A “likely safe” result does not mean the website is safe to visit.</p>
    </section>
  );
}
