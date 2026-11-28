import { Card, ErrorMessage, Loading, PageHeader } from "../components/ui";
import { useApi } from "../hooks/useApi";
import { api } from "../services/api";

export default function About() {
  const { data, error, loading, reload } = useApi(api.overview);
  if (loading) return <Loading />;
  if (error) return <ErrorMessage error={error} retry={reload} />;
  const { project } = data!;
  const academic = project.academic;
  return (
    <div className="space-y-4">
      <PageHeader title="About" />
      <Card title="Project">
        <p className="font-semibold">{academic.title}</p>
        <p className="mt-1 text-sm">Final-year B.Tech Computer Science and Engineering research project. Version {project.version}, experiment profile “{data!.profile}”.</p>
        <dl className="mt-3 text-sm"><div><dt className="inline text-slate-500">Institution: </dt><dd className="inline">{academic.institution}</dd></div><div><dt className="inline text-slate-500">Students: </dt><dd className="inline">{academic.students.join(", ")}</dd></div><div><dt className="inline text-slate-500">Project guide: </dt><dd className="inline">{academic.guide}</dd></div></dl>
        <p className="mt-2 text-xs text-slate-500">Edit configs/project.yaml to fill in these details.</p>
      </Card>
      <Card title="Research reference"><p className="text-sm">Detection of Malicious URLs Using a Hybrid Data-driven Adaptable Framework, AICAPS 2026, DOI 10.1109/AICAPS68631.2026.11452850.</p></Card>
      <Card title="Technology"><p className="text-sm">Python, scikit-learn, XGBoost, TensorFlow/Keras, SHAP, FastAPI, SQLite, React, TypeScript, Vite, Tailwind CSS, Recharts.</p></Card>
      <Card title="Ethics, security and limitations">
        <ul className="list-disc space-y-1 pl-5 text-sm"><li>For education and research. Do not use it as the only protection against phishing or malware.</li><li>Predictions can be wrong in both directions and never guarantee safety.</li><li>Submitted URLs are not visited, resolved or shared. History is opt-in and redacted.</li><li>Only model files produced by this project are loaded.</li></ul>
      </Card>
    </div>
  );
}
