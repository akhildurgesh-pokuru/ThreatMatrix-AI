import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { BinaryMetrics } from "../types/api";
import { int, MODEL_COLORS, pct, SHORT } from "../utils/format";
import { Card, Empty } from "./ui";

export interface Point { id: string; value: number | null }

export function MetricBar({ title, data, format = (v: number) => v.toFixed(4), log = false, unit }: { title: string; data: Point[]; format?: (v: number) => string; log?: boolean; unit?: string }) {
  const rows = data.filter((d): d is { id: string; value: number } => d.value !== null && d.value !== undefined).map((d) => ({ ...d, name: SHORT[d.id] ?? d.id }));
  if (!rows.length) return <Card title={title}><Empty>Not available yet.</Empty></Card>;
  const min = Math.min(...rows.map((r) => r.value)), max = Math.max(...rows.map((r) => r.value));
  const truncated = !log && max <= 1 && min > 0.5;
  const domain: [number | string, number | string] = log ? [min * 0.5, max * 1.5] : truncated ? [Math.max(0, Math.floor((min - 0.03) * 20) / 20), 1] : [0, "auto"];
  return (
    <Card title={title}>
      <div className="h-60" role="img" aria-label={`${title}: ${rows.map((r) => `${r.name} ${format(r.value)}`).join(", ")}`}>
        <ResponsiveContainer>
          <BarChart data={rows} margin={{ left: 4, right: 4 }}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="name" interval={0} angle={-35} textAnchor="end" height={62} tick={{ fontSize: 11 }} />
            <YAxis scale={log ? "log" : "auto"} domain={domain} allowDataOverflow tick={{ fontSize: 11 }} width={48} tickFormatter={(v: number) => String(Number(v.toPrecision(2)))} />
            <Tooltip formatter={(v: number) => [format(v), title]} />
            <Bar dataKey="value" isAnimationActive={false}>{rows.map((r) => <Cell key={r.id} fill={MODEL_COLORS[r.id] ?? "#2563eb"} />)}</Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <p className="text-xs text-slate-500">{truncated ? "The vertical axis does not start at zero. " : ""}{log ? "Logarithmic scale. " : ""}{unit}</p>
    </Card>
  );
}

export function CurveChart({ title, series, x, y, diagonal = false }: { title: string; series: { id: string; name: string; points: [number, number][] }[]; x: string; y: string; diagonal?: boolean }) {
  if (!series.length) return <Card title={title}><Empty>Not available yet.</Empty></Card>;
  return (
    <Card title={title}>
      <div className="h-96" role="img" aria-label={title}>
        <ResponsiveContainer>
          <LineChart margin={{ left: 4, right: 12, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis type="number" dataKey="x" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: x, position: "insideBottom", offset: -2, fontSize: 12 }} height={40} />
            <YAxis type="number" dataKey="y" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: y, angle: -90, position: "insideLeft", fontSize: 12 }} />
            <Tooltip formatter={(v: number) => v.toFixed(4)} labelFormatter={(v: number) => `${x}: ${Number(v).toFixed(4)}`} />
            <Legend verticalAlign="top" wrapperStyle={{ fontSize: 11 }} />
            {diagonal && <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#94a3b8" strokeDasharray="4 4" />}
            {series.map((s) => <Line key={s.id} name={s.name} data={s.points.map(([a, b]) => ({ x: a, y: b }))} dataKey="y" stroke={MODEL_COLORS[s.id]} dot={false} isAnimationActive={false} />)}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Card>
  );
}

export function EpochChart({ title, history, keys }: { title: string; history: Record<string, number>[]; keys: [string, string] }) {
  return (
    <Card title={title}>
      <div className="h-60" role="img" aria-label={title}>
        <ResponsiveContainer>
          <LineChart data={history}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
            <YAxis domain={["auto", "auto"]} tick={{ fontSize: 11 }} width={48} tickFormatter={(v: number) => v.toFixed(3)} />
            <Tooltip formatter={(v: number) => v.toFixed(4)} labelFormatter={(v) => `Epoch ${v}`} />
            <Legend wrapperStyle={{ fontSize: 11 }} />
            <Line name="training" dataKey={keys[0]} stroke="#2563eb" isAnimationActive={false} />
            <Line name="validation" dataKey={keys[1]} stroke="#ea580c" isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Card>
  );
}

export function ConfusionMatrix({ m }: { m: BinaryMetrics }) {
  const rows = [["Actual benign", [m.true_negatives, m.false_positives]], ["Actual malicious", [m.false_negatives, m.true_positives]]] as const;
  return (
    <table className="w-full table-fixed text-center text-sm">
      <caption className="sr-only">Confusion matrix</caption>
      <thead><tr><td /><th scope="col" className="th text-center">Predicted benign</th><th scope="col" className="th text-center">Predicted malicious</th></tr></thead>
      <tbody>
        {rows.map(([label, values], i) => (
          <tr key={label}>
            <th scope="row" className="th">{label}</th>
            {values.map((v, j) => {
              const share = v / (values[0] + values[1] || 1);
              return <td key={j} className="border border-white p-4" style={{ background: `rgba(${i === j ? "37,99,235" : "220,38,38"},${0.08 + share * 0.82})`, color: share > 0.55 ? "white" : "#0f172a" }}><div className="text-lg font-bold">{int(v)}</div><div className="text-xs">{pct(share)}</div></td>;
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
