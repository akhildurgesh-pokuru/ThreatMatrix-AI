import { lazy, Suspense } from "react";
import { Link, Route, Routes, useLocation } from "react-router-dom";
import ErrorBoundary from "./components/ErrorBoundary";
import Layout from "./components/Layout";
import { Loading } from "./components/ui";
import About from "./pages/About";
import History from "./pages/History";
import Overview from "./pages/Overview";
import Scanner from "./pages/Scanner";

// Chart-heavy pages are loaded on demand.
const Compare = lazy(() => import("./pages/Compare"));
const Analytics = lazy(() => import("./pages/Analytics"));
const Explain = lazy(() => import("./pages/Explain"));
const Research = lazy(() => import("./pages/Research"));

export default function App() {
  const { pathname } = useLocation();
  return (
    <Layout>
      <ErrorBoundary key={pathname}>
        <Suspense fallback={<Loading />}>
          <Routes>
            <Route path="/" element={<Overview />} />
            <Route path="/scanner" element={<Scanner />} />
            <Route path="/compare" element={<Compare />} />
            <Route path="/analytics" element={<Analytics />} />
            <Route path="/explain" element={<Explain />} />
            <Route path="/history" element={<History />} />
            <Route path="/research" element={<Research />} />
            <Route path="/about" element={<About />} />
            <Route path="*" element={<div className="card">Page not found. <Link className="text-brand-600 underline" to="/">Go to the overview</Link>.</div>} />
          </Routes>
        </Suspense>
      </ErrorBoundary>
    </Layout>
  );
}
