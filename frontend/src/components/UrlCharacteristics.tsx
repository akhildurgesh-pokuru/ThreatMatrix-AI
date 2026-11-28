import type { Features } from "../types/api";
import { Card } from "./ui";

const SHOWN: [string, string][] = [["url_length", "URL length"], ["hostname_length", "Hostname length"], ["num_dots", "Dots"], ["num_subdomains", "Subdomains"], ["path_depth", "Path depth"], ["num_digits", "Digits"], ["num_special", "Special characters"], ["url_entropy", "URL entropy"], ["host_entropy", "Hostname entropy"], ["num_query_params", "Query parameters"]];

export default function UrlCharacteristics({ data }: { data: Features }) {
  const parts: [string, string][] = [["Subdomain", String(data.parts.subdomain)], ["Domain", String(data.parts.domain)], ["Suffix", String(data.parts.suffix)], ["Port", String(data.parts.port)], ["Path", String(data.parts.path)], ["Query", String(data.parts.query)], ["Fragment", String(data.parts.fragment)]];
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card title="URL structure">
        <dl className="space-y-1.5">
          {parts.filter(([, v]) => v).map(([k, v]) => <div key={k} className="flex gap-3 text-sm"><dt className="w-24 shrink-0 text-slate-500">{k}</dt><dd className="break-all rounded bg-slate-100 px-1.5 font-mono">{v}</dd></div>)}
        </dl>
        <p className="mt-3 text-xs text-slate-600">HTTPS: <strong>{data.https ? "yes" : "no"}</strong>. {data.https_note}</p>
      </Card>
      <Card title="Calculated characteristics">
        <p className="mb-2 text-xs text-slate-600">Measured from the URL text. These are inputs or descriptions, not attributions.</p>
        <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-sm">
          {SHOWN.map(([key, label]) => <div key={key} className="flex justify-between border-b border-slate-100 py-1"><dt className="text-slate-600">{label}</dt><dd className="font-semibold tabular-nums">{Number(data.features[key].toFixed(2))}</dd></div>)}
        </dl>
      </Card>
    </div>
  );
}
