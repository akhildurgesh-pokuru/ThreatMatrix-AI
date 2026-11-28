import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Explanation, Indicator } from "../types/api";
import { Card, Note } from "./ui";

const color = (v: number, alpha: number) => (v >= 0 ? `rgba(220,38,38,${alpha})` : `rgba(22,163,74,${alpha})`);

export function Indicators({ items }: { items: Indicator[] }) {
  return (
    <Card title="URL warning indicators (rule-based)">
      <p className="mb-2 text-xs text-slate-600">Hand-written checks to help you read the URL. They are <strong>not</strong> model explanations and do not affect any prediction.</p>
      {items.length ? <ul className="list-disc space-y-1 pl-5 text-sm">{items.map((i) => <li key={i.indicator}>{i.indicator}</li>)}</ul> : <p className="text-sm text-slate-600">No rule matched. That does not mean the URL is safe.</p>}
    </Card>
  );
}

export default function ExplanationView({ data }: { data: Explanation }) {
  const peak = Math.max(1e-9, ...data.characters.map((c) => Math.abs(c.attribution)));
  const bars = data.features.slice(0, 12).map((f) => ({ ...f, label: f.feature.startsWith("tld=") ? f.feature : `${f.feature} = ${Number(f.value.toFixed(3))}` }));
  return (
    <div className="space-y-4">
      <Note>
        <strong>{data.method}</strong> for {data.model_name}. Values are in {data.unit}; <span className="font-semibold text-red-700">positive (red)</span> pushes this model towards malicious, <span className="font-semibold text-green-700">negative (green)</span> towards benign. Attributions describe the model, not cause and effect.
      </Note>
      {data.characters.length > 0 && (
        <Card title="Character-level importance">
          <div className="flex flex-wrap font-mono text-base leading-loose" role="img" aria-label="URL characters shaded by their influence">
            {data.characters.map((c) => <span key={c.index} title={`${c.char}: ${c.attribution.toFixed(4)}`} className="border-b-2 px-[1px]" style={{ background: color(c.attribution, Math.abs(c.attribution) / peak * 0.75), borderColor: color(c.attribution, 0.5) }}>{c.char}</span>)}
          </div>
          {data.truncated && <p className="mt-2 text-xs text-amber-800">The URL is longer than the model input; only the first characters were analysed.</p>}
        </Card>
      )}
      {data.segments.length > 0 && (
        <Card title="Influential URL segments">
          <div className="overflow-x-auto">
            <table className="w-full">
              <thead><tr><th className="th">Segment</th><th className="th">URL part</th><th className="th">Change in log-odds</th><th className="th">Direction</th></tr></thead>
              <tbody>{data.segments.slice(0, 10).map((s) => <tr key={`${s.start}-${s.text}`} className="border-t"><td className="td break-all font-mono">{s.text}</td><td className="td">{s.part}</td><td className="td tabular-nums">{s.attribution.toFixed(4)}</td><td className="td">{s.direction}</td></tr>)}</tbody>
            </table>
          </div>
        </Card>
      )}
      {bars.length > 0 && (
        <Card title="Feature contributions">
          <div style={{ height: bars.length * 30 + 40 }} role="img" aria-label={`Top contributions: ${bars.map((b) => `${b.label} ${b.attribution.toFixed(3)}`).join(", ")}`}>
            <ResponsiveContainer>
              <BarChart data={bars} layout="vertical" margin={{ left: 8, right: 16 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="label" width={210} tick={{ fontSize: 11 }} interval={0} />
                <ReferenceLine x={0} stroke="#475569" />
                <Tooltip formatter={(v: number) => [v.toFixed(4), data.unit]} />
                <Bar dataKey="attribution" isAnimationActive={false}>{bars.map((b) => <Cell key={b.feature} fill={color(b.attribution, 0.9)} />)}</Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <ul className="mt-2 space-y-1 text-sm text-slate-700">{bars.slice(0, 5).map((b) => <li key={b.feature}><strong>{b.description}</strong> ({Number(b.value.toFixed(3))}) pushed the model {b.direction}.</li>)}</ul>
        </Card>
      )}
      {data.branches && (
        <Card title="Branch contribution (dual-input model)">
          <p className="text-sm">Character branch: <strong>{data.branches.characters.toFixed(3)}</strong> · Numerical branch: <strong>{data.branches.numeric_features.toFixed(3)}</strong></p>
          <p className="text-xs text-slate-600">{data.branches.meaning}.</p>
        </Card>
      )}
      <Indicators items={data.indicators} />
    </div>
  );
}
