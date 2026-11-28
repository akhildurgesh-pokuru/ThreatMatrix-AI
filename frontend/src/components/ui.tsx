import { AlertCircle, Info, Loader2 } from "lucide-react";
import type { ReactNode } from "react";
import type { RiskLevel } from "../types/api";
import { RISK } from "../utils/format";

export const PageHeader = ({ title, subtitle, children }: { title: string; subtitle?: string; children?: ReactNode }) => (
  <header className="mb-6 flex flex-wrap items-end justify-between gap-3">
    <div>
      <h1 className="text-2xl font-bold tracking-tight">{title}</h1>
      {subtitle && <p className="mt-1 max-w-3xl text-sm text-slate-600">{subtitle}</p>}
    </div>
    {children}
  </header>
);

export const Card = ({ title, children, className = "" }: { title?: string; children: ReactNode; className?: string }) => (
  <section className={`card ${className}`}>
    {title && <h2 className="mb-3 text-base font-semibold">{title}</h2>}
    {children}
  </section>
);

export const Loading = ({ label = "Loading…" }: { label?: string }) => (
  <div role="status" className="flex items-center gap-2 py-8 text-sm text-slate-600"><Loader2 className="h-5 w-5 animate-spin" aria-hidden /> {label}</div>
);

export const ErrorMessage = ({ error, retry }: { error: Error | string; retry?: () => void }) => (
  <div role="alert" className="flex items-start gap-2 rounded-lg border border-red-300 bg-red-50 p-3 text-sm text-red-900">
    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
    <span className="flex-1">{typeof error === "string" ? error : error.message}</span>
    {retry && <button className="font-semibold underline" onClick={retry}>Retry</button>}
  </div>
);

export const Note = ({ children }: { children: ReactNode }) => (
  <p className="flex items-start gap-2 rounded-lg bg-brand-50 p-3 text-sm text-slate-700"><Info className="mt-0.5 h-4 w-4 shrink-0 text-brand-600" aria-hidden /><span>{children}</span></p>
);

export const Empty = ({ children }: { children: ReactNode }) => <div className="rounded-lg border border-dashed border-slate-300 p-8 text-center text-sm text-slate-600">{children}</div>;

export const RiskBadge = ({ level }: { level: RiskLevel }) => (
  <span className={`inline-block rounded-full border px-2.5 py-0.5 text-xs font-semibold ${RISK[level].badge}`}>{RISK[level].label}</span>
);

export const Stat = ({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) => (
  <div className="card"><div className="text-xs font-semibold uppercase tracking-wide text-slate-500">{label}</div><div className="mt-1 text-2xl font-bold">{value}</div>{hint && <div className="mt-1 text-xs text-slate-500">{hint}</div>}</div>
);

/** Submitted URLs are always shown as inert text, never as links. */
export const PlainUrl = ({ url }: { url: string }) => <code className="break-all rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs">{url}</code>;

export const ProfileBanner = ({ profile }: { profile: string }) => (
  profile === "full" ? null : (
    <div className="mb-4">
      <Note>
        {profile === "smoke"
          ? "Smoke profile: these numbers only show that the pipeline runs. They are not results."
          : "Development profile: models were trained on a sample of the training file, not on all of it."}
      </Note>
    </div>
  )
);
