import { Activity, BarChart3, BookOpen, History, Home, Info, Lightbulb, Menu, Search, ShieldCheck, X } from "lucide-react";
import { useState, type ReactNode } from "react";
import { NavLink } from "react-router-dom";

export const NAV = [
  ["/", "Overview", Home], ["/scanner", "URL Scanner", Search], ["/compare", "Model Comparison", Activity],
  ["/analytics", "Performance Analytics", BarChart3], ["/explain", "Explainable AI", Lightbulb],
  ["/history", "Scan History", History], ["/research", "Research & Methodology", BookOpen], ["/about", "About", Info],
] as const;

export default function Layout({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="min-h-screen lg:flex">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:z-50 focus:bg-white focus:p-2">Skip to content</a>
      <aside className="bg-ink text-slate-200 lg:fixed lg:inset-y-0 lg:w-64">
        <div className="flex items-center justify-between p-4">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-8 w-8 text-sky-400" aria-hidden />
            <div><div className="text-lg font-bold text-white">SafeURL-AI</div><div className="text-[11px] leading-tight text-slate-400">Intelligent Malicious URL Detection and Explainable AI Platform</div></div>
          </div>
          <button className="rounded p-2 lg:hidden" onClick={() => setOpen(!open)} aria-expanded={open} aria-controls="nav" aria-label="Toggle navigation">{open ? <X /> : <Menu />}</button>
        </div>
        <nav id="nav" aria-label="Main" className={`${open ? "block" : "hidden"} space-y-1 px-3 pb-4 lg:block`}>
          {NAV.map(([to, label, Icon]) => (
            <NavLink key={to} to={to} end={to === "/"} onClick={() => setOpen(false)}
              className={({ isActive }) => `flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium ${isActive ? "bg-brand-500 text-white" : "text-slate-300 hover:bg-white/10 hover:text-white"}`}>
              <Icon className="h-4 w-4" aria-hidden /> {label}
            </NavLink>
          ))}
        </nav>
      </aside>
      <div className="min-w-0 flex-1 lg:pl-64">
        <main id="main" className="mx-auto max-w-7xl p-4 sm:p-6 lg:p-8">{children}</main>
        <footer className="mx-auto max-w-7xl px-4 pb-6 text-xs text-slate-500 sm:px-6 lg:px-8">
          Academic research prototype. Predictions are estimates from the URL text only and do not guarantee that a website is safe. Submitted URLs are never visited.
        </footer>
      </div>
    </div>
  );
}
