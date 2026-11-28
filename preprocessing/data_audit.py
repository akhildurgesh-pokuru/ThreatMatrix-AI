"""Out-of-core audit of both raw datasets, with plots and Markdown reports.

Usage: python -m preprocessing.data_audit
Writes evaluation/reports/dataset_audit.json, evaluation/plots/dataset/*.png,
docs/DATASET_AUDIT.md and docs/DATASET_DESCRIPTION.md.
"""
from __future__ import annotations

import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import seaborn as sns

from preprocessing import prepare
from preprocessing.data_loader import ROOT, file_fingerprint, load_config, resolve_paths
from preprocessing.feature_extractor import shannon_entropy
from preprocessing.split_dataset import _connect

REPORT = ROOT / "evaluation" / "reports" / "dataset_audit.json"
PLOTS = ROOT / "evaluation" / "plots" / "dataset"
SAMPLE = 200_000


def audit_file(con, split: str, paths: dict) -> dict:
    raw = f"read_parquet('{paths[f'{split}_parquet'].as_posix()}')"
    columns = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM {raw}").fetchall()}
    numeric = [c for c, t in columns.items() if t not in ("VARCHAR",) and c != "label"]
    rows = con.execute(f"SELECT count(*) FROM {raw}").fetchone()[0]
    missing = con.execute("SELECT " + ",".join(f'count(*) - count("{c}")' for c in columns)
                          + f" FROM {raw}").fetchone()
    invalid = con.execute("SELECT " + ",".join(
        f'sum((isinf("{c}") OR isnan("{c}"))::INT), sum(("{c}" < 0)::INT)' for c in numeric)
        + f" FROM {raw}").fetchone()
    stats = {}
    for c in numeric:
        lo, hi, mean, std = con.execute(
            f'SELECT min("{c}"), max("{c}"), avg("{c}"), stddev_pop("{c}") FROM {raw}').fetchone()
        mode_share = None
        if hi is not None:
            mode_share = con.execute(f'SELECT max(n) FROM (SELECT count(*) n FROM {raw} GROUP BY "{c}")'
                                     ).fetchone()[0] / rows
        stats[c] = {"min": lo, "max": hi, "mean": mean, "std": std, "most_common_value_share": mode_share}
    labels = {str(int(k)): v for k, v in
              con.execute(f"SELECT label, count(*) FROM {raw} GROUP BY 1 ORDER BY 1").fetchall()}
    sources = [{"source": s, "label": int(l), "rows": n, "http_prefix_share": h, "www_prefix_share": w,
                "leading_dot_share": d, "trailing_slash_share": t, "with_path_share": p, "mean_length": m}
               for s, l, n, h, w, d, t, p, m in con.execute(f"""
        SELECT source, label, count(*), avg(regexp_matches(url, '^(?i)https?://')::INT),
               avg(starts_with(lower(url), 'www.')::INT), avg(starts_with(url, '.')::INT),
               avg(ends_with(url, '/')::INT), avg(contains(url, '/')::INT), avg(length(url))
        FROM {raw} GROUP BY 1, 2 ORDER BY 3 DESC""").fetchall()]
    unique, = con.execute(f"SELECT count(DISTINCT url) FROM {raw}").fetchone()
    conflicts, = con.execute(f"SELECT count(*) FROM (SELECT url FROM {raw} GROUP BY url "
                             "HAVING min(label) <> max(label))").fetchone()
    length = con.execute(f"""SELECT min(length(url)), quantile_cont(length(url), [0.25,0.5,0.75,0.9,0.95,0.99,0.999]),
                             max(length(url)), avg(length(url)) FROM {raw}""").fetchone()
    clean = f"read_parquet('{(ROOT / 'data' / 'processed' / f'{split}_clean.parquet').as_posix()}')"
    domains = [{"domain": d, "rows": n, "malicious": int(m)} for d, n, m in con.execute(
        f"SELECT domain, count(*), sum(label) FROM {clean} GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 25").fetchall()]
    unique_domains, = con.execute(f"SELECT count(DISTINCT domain) FROM {clean}").fetchone()
    canon_unique, = con.execute(f"SELECT count(DISTINCT url) FROM {clean}").fetchone()
    hist = con.execute(f"SELECT least(length(url), 250) // 5 * 5, label, count(*) FROM {clean} "
                       "GROUP BY 1, 2 ORDER BY 1, 2").fetchall()
    return {
        "rows": rows, "columns": len(columns), "column_types": columns,
        "csv": {"encoding": "UTF-8", "delimiter": ",", "bytes": paths[f"{split}_csv"].stat().st_size,
                "fingerprint": file_fingerprint(paths[f"{split}_csv"])},
        "labels": labels,
        "missing": {c: int(v) for c, v in zip(columns, missing)},
        "non_finite": {c: int(invalid[2 * i] or 0) for i, c in enumerate(numeric)},
        "negative_values": {c: int(invalid[2 * i + 1] or 0) for i, c in enumerate(numeric)},
        "numeric_stats": stats,
        "constant_columns": [c for c, s in stats.items() if s["min"] == s["max"]],
        "near_constant_columns": [c for c, s in stats.items()
                                  if s["min"] != s["max"] and (s["most_common_value_share"] or 0) >= 0.995],
        "sources": sources, "unique_raw_urls": unique, "duplicate_url_rows": rows - unique,
        "unique_canonical_urls": canon_unique, "duplicate_canonical_rows": rows - canon_unique,
        "urls_with_conflicting_labels": conflicts,
        "url_length": {"min": length[0], "quantiles": dict(zip(
            ["p25", "p50", "p75", "p90", "p95", "p99", "p99.9"], length[1])), "max": length[2], "mean": length[3]},
        "length_histogram": [{"bin": b, "label": int(l), "rows": n} for b, l, n in hist],
        "unique_registrable_domains": unique_domains, "top_domains": domains,
    }


def supplied_feature_checks(frame) -> list[dict]:
    """Can the dataset's own feature columns be reproduced from the URL string?"""
    urls = frame["url"].tolist()
    candidates = {
        "url_len": [len(u) for u in urls],
        "url_entropy": [shannon_entropy(u) for u in urls],
        "url_count_dot": [u.count(".") for u in urls],
        "url_count_hyphen": [u.count("-") for u in urls],
        "url_count_underscore": [u.count("_") for u in urls],
        "url_count_ques": [u.count("?") for u in urls],
        "url_count_equal": [u.count("=") for u in urls],
        "url_count_amp": [u.count("&") for u in urls],
        "url_count_perc": [u.count("%") for u in urls],
        "url_count_atrate": [u.count("@") for u in urls],
        "url_count_digit": [sum(c.isdigit() for c in u) for u in urls],
        "url_count_letter": [sum(c.isalpha() for c in u) for u in urls],
        "url_nunique_chars_ratio": [len(set(u)) / max(len(u), 1) for u in urls],
    }
    return [{"column": c, "agreement": float(np.isclose(frame[c].to_numpy(float), v, atol=1e-6).mean()),
             "checked_rows": len(urls)} for c, v in candidates.items() if c in frame]


def md_table(header, rows) -> str:
    def cell(v):
        return f"{v:,.4f}" if isinstance(v, float) else f"{v:,}" if isinstance(v, int) else str(v).replace("|", "\\|")
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows])


def save(fig, name):
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_plots(report, frame):
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(2)
    for i, split in enumerate(("train", "test")):
        values = [report[split]["labels"][k] for k in ("0", "1")]
        bars = ax.bar(x + i * 0.4, values, 0.4, label=split)
        ax.bar_label(bars, labels=[f"{v:,}" for v in values], fontsize=8)
    ax.set_xticks(x + 0.2, ["benign (0)", "malicious (1)"])
    ax.set(title="Class distribution", ylabel="rows")
    ax.legend()
    save(fig, "class_distribution.png")
    cols = list(report["train"]["missing"])
    fig, ax = plt.subplots(figsize=(13, 3.8))
    for split in ("train", "test"):
        ax.plot(cols, [100 * report[split]["missing"][c] / report[split]["rows"] for c in cols], "o", label=split)
    ax.set(title="Missing values per column (every column is 0% when all points lie on zero)", ylabel="% missing",
           ylim=(-1, 100))
    ax.tick_params(axis="x", rotation=90, labelsize=6)
    ax.legend()
    save(fig, "missing_values.png")
    fig, ax = plt.subplots(figsize=(9, 4))
    for label, name in ((0, "benign"), (1, "malicious")):
        data = [(h["bin"], h["rows"]) for h in report["train"]["length_histogram"] if h["label"] == label]
        total = sum(n for _, n in data)
        ax.step([b for b, _ in data], [n / total for _, n in data], where="post", label=name)
    ax.axvline(load_config("training")["sequence"]["max_len"], color="k", ls=":", label="tokenizer max length")
    ax.set(title="URL length distribution (training file; last bin is ≥250)", xlabel="characters",
           ylabel="share of class")
    ax.legend()
    save(fig, "url_length.png")
    chosen = ["url_len", "url_entropy", "url_count_dot", "url_count_digit", "path_len", "pdomain_len",
              "subdomain_len", "url_count_hyphen", "url_nunique_chars_ratio"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    for ax, column in zip(axes.ravel(), chosen):
        hi = frame[column].quantile(0.99)
        for label, name in ((0, "benign"), (1, "malicious")):
            ax.hist(frame.loc[frame.label == label, column].clip(upper=hi), bins=40, density=True, alpha=0.55,
                    label=name)
        ax.set_title(column)
    axes[0, 0].legend()
    fig.suptitle(f"Supplied feature distributions ({len(frame):,} sampled rows, clipped at p99)")
    fig.tight_layout()
    save(fig, "feature_distributions.png")
    numeric = frame.drop(columns=["url", "source", "tld"], errors="ignore")
    numeric = numeric.loc[:, numeric.nunique() > 1]
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(15, 13))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, xticklabels=True, yticklabels=True)
    ax.tick_params(labelsize=7)
    ax.set_title(f"Correlation of supplied numeric columns ({len(frame):,} sampled rows)")
    save(fig, "correlation_heatmap.png")
    train_sources = report["train"]["sources"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    names = [f"{s['source']} ({s['label']})" for s in train_sources]
    ax.barh(names[::-1], [s["rows"] for s in train_sources][::-1],
            color=["#dc2626" if s["label"] else "#16a34a" for s in train_sources][::-1])
    ax.set(title="Rows per source and label (green benign, red malicious)", xscale="log")
    save(fig, "source_label.png")
    ov = report["overlap"]
    keys = ["official", "url_overlap_controlled", "domain_overlap_controlled"]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(keys, [ov[k]["rows"] for k in keys], color="#2563eb")
    ax.bar_label(bars, labels=[f"{ov[k]['rows']:,}" for k in keys])
    ax.set(title="Test subsets after controlling for train overlap", ylabel="rows")
    save(fig, "overlap.png")
    return corr


def run() -> dict:
    preparation = prepare.run()
    paths, con = resolve_paths(), _connect()
    report = {split: audit_file(con, split, paths) for split in ("train", "test")}
    report["overlap"] = preparation["test_overlap"]
    report["preparation"] = preparation
    report["label_mapping"] = load_config("dataset")["label_mapping"]
    pf = pq.ParquetFile(paths["train_parquet"])
    rng = np.random.default_rng(42)
    per_group = SAMPLE // pf.num_row_groups + 1
    parts = []
    for i in range(pf.num_row_groups):
        table = pf.read_row_group(i)
        idx = np.sort(rng.choice(table.num_rows, min(per_group, table.num_rows), replace=False))
        parts.append(table.take(idx).to_pandas())
    import pandas as pd
    frame = pd.concat(parts, ignore_index=True)
    report["feature_reproducibility"] = supplied_feature_checks(frame.iloc[:20000])
    corr = make_plots(report, frame)
    pairs = [(a, b, float(corr.loc[a, b])) for i, a in enumerate(corr) for b in list(corr)[i + 1:]
             if abs(corr.loc[a, b]) >= 0.95]
    report["highly_correlated_pairs"] = sorted(pairs, key=lambda p: -abs(p[2]))
    report["label_correlation"] = sorted(((c, float(corr.loc[c, "label"])) for c in corr if c != "label"),
                                         key=lambda p: -abs(p[1]))
    pure = {}
    for s in report["train"]["sources"]:
        pure.setdefault(s["source"], {}).setdefault(s["label"], s["rows"])
    report["source_purity"] = {name: max(c.values()) / sum(c.values()) for name, c in pure.items()}
    report["rows_in_single_label_sources"] = sum(
        sum(pure[n].values()) for n, p in report["source_purity"].items() if p >= 0.999) / report["train"]["rows"]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=1, default=float))
    write_docs(report)
    return report


def write_docs(r: dict) -> None:
    tr, te, ov, pool = r["train"], r["test"], r["overlap"], r["preparation"]["training_pool"]
    max_len = load_config("training")["sequence"]["max_len"]
    source_rows = [[s["source"], s["label"], s["rows"], s["with_path_share"], s["trailing_slash_share"],
                    s["leading_dot_share"], s["mean_length"]] for s in tr["sources"]]
    description = f"""# Dataset description

Source: [Kaggle - tabular dataset ready for malicious URL detection]({load_config('dataset')['source_url']})
(files supplied by the project owner; no other data is used). *Generated by `python -m preprocessing.data_audit`.*

| File | Rows | Columns | Size | Fingerprint |
|---|---|---|---|---|
| train_dataset.csv | {tr['rows']:,} | {tr['columns']} | {tr['csv']['bytes'] / 1e9:.2f} GB | `{tr['csv']['fingerprint']}` |
| test_dataset.csv | {te['rows']:,} | {te['columns']} | {te['csv']['bytes'] / 1e9:.2f} GB | `{te['csv']['fingerprint']}` |

UTF-8, comma separated. Columns: `url` (raw URL text), `label` (target), `source` (collection the row came from),
{tr['columns'] - 4} pre-computed numeric columns and `tld`.

## Label mapping
`0 = benign`, `1 = malicious`. Verified from the source column: rank lists and directories
(majestic_million, alexatop1m, tranco, domcop, dmoz) are entirely 0, and threat feeds
(phishtank, openphish, aa419, ALL-phishing-*) are entirely 1.

## Class distribution
{md_table(['file', 'benign', 'malicious', 'malicious share'],
          [[n, d['labels']['0'], d['labels']['1'], d['labels']['1'] / d['rows']] for n, d in (('train', tr), ('test', te))])}

## Sources (training file)
{md_table(['source', 'label', 'rows', 'has "/"', 'ends with "/"', 'starts with "."', 'mean length'], source_rows)}

## Columns supplied by the dataset
{md_table(['column', 'type'], [[c, t] for c, t in tr['column_types'].items()])}
"""
    quant = tr["url_length"]["quantiles"]
    audit = f"""# Dataset audit

*Generated by `python -m preprocessing.data_audit`. Full numbers: `evaluation/reports/dataset_audit.json`;
plots: `evaluation/plots/dataset/`.*

## Quality checks
{md_table(['check', 'train', 'test'], [
    ['missing values (all columns)', sum(tr['missing'].values()), sum(te['missing'].values())],
    ['NaN / infinite numeric values', sum(tr['non_finite'].values()), sum(te['non_finite'].values())],
    ['negative numeric values', sum(tr['negative_values'].values()), sum(te['negative_values'].values())],
    ['duplicate raw-URL rows', tr['duplicate_url_rows'], te['duplicate_url_rows']],
    ['duplicate rows after canonicalisation', tr['duplicate_canonical_rows'], te['duplicate_canonical_rows']],
    ['URLs with both labels', tr['urls_with_conflicting_labels'], te['urls_with_conflicting_labels']],
    ['constant columns', len(tr['constant_columns']), len(te['constant_columns'])],
    ['near-constant columns (>=99.5% one value)', len(tr['near_constant_columns']), len(te['near_constant_columns'])],
    ['unique registrable domains', tr['unique_registrable_domains'], te['unique_registrable_domains']],
])}

Near-constant columns (train): {', '.join(f'`{c}`' for c in tr['near_constant_columns']) or 'none'}.

## URL length (training file)
min {tr['url_length']['min']}, mean {tr['url_length']['mean']:.1f}, {', '.join(f'{k} {v:.0f}' for k, v in quant.items())}, max {tr['url_length']['max']}.
The character models use a maximum length of {max_len}.

## Leakage and bias risks
1. **Source leakage (high).** {r['rows_in_single_label_sources']:.1%} of training rows come from sources that contain
   only one class. A model can learn how a collection was gathered instead of what makes a URL malicious.
2. **URL-shape bias (high).** Several large benign lists contain bare domains only, while many malicious rows have
   paths. "Has a path" is therefore partly a source marker. Results are also reported separately for bare domains and
   URLs with paths.
3. **Formatting artefacts (removed).** Leading dots occur only in one benign source and trailing root slashes mainly in
   some sources. Canonicalisation removes both.
4. **No scheme and no `www.`** appear in the data, so HTTPS cannot be a feature; user input is canonicalised the same way.
5. **Train/test overlap.** {ov['rows_with_url_in_train']:,} test rows ({ov['rows_with_url_in_train'] / te['rows']:.1%}) repeat a
   training URL and {ov['rows_with_domain_in_train']:,} ({ov['rows_with_domain_in_train'] / te['rows']:.1%}) share a registrable domain.

## Test evaluation subsets
{md_table(['subset', 'rows', 'malicious'], [[k, ov[k]['rows'], ov[k]['malicious']] for k in
          ('official', 'url_overlap_controlled', 'domain_overlap_controlled')])}

## Training pool after cleaning
Duplicates removed: {pool['duplicate_rows_removed']:,}. Conflicting URLs removed: {pool['conflicting_urls_removed']:,}
({pool['rows_with_conflicting_urls']:,} rows). Eligible rows: {pool['eligible_rows']:,}.
Domains appearing in more than one partition: {pool['domains_in_multiple_partitions']}.

{md_table(['partition', 'label', 'rows', 'domains'], [[p['partition'], p['label'], p['rows'], p['domains']] for p in pool['partitions']])}

## Most frequent registrable domains (training file)
{md_table(['domain', 'rows', 'malicious'], [[d['domain'], d['rows'], d['malicious']] for d in tr['top_domains'][:15]])}

## Can the supplied feature columns be reproduced?
Share of 20,000 sampled rows for which the obvious definition matches the supplied value:

{md_table(['column', 'agreement'], [[c['column'], c['agreement']] for c in r['feature_reproducibility']])}

The dataset ships no extraction code, and several columns (for example the `url_hamming_*` family, the sensitive-word
counts and `pdomain_min_distance`) have no published definition. Training on them would make real-time inference
inconsistent. **All models therefore use the project's own lexical features** (`docs/FEATURE_DICTIONARY.md`),
recomputed from the URL for every split and at inference time. The supplied columns are only audited, never used.

## Highly correlated supplied columns (|r| >= 0.95)
{md_table(['column A', 'column B', 'r'], [list(p) for p in r['highly_correlated_pairs'][:20]]) if r['highly_correlated_pairs'] else 'None in the sample.'}

## Columns most correlated with the label
{md_table(['column', 'Pearson r'], [list(p) for p in r['label_correlation'][:10]])}
"""
    (ROOT / "docs").mkdir(exist_ok=True)
    clean = lambda t: re.sub(r"\n{3,}", "\n\n", t)
    (ROOT / "docs" / "DATASET_DESCRIPTION.md").write_text(clean(description), encoding="utf-8")
    (ROOT / "docs" / "DATASET_AUDIT.md").write_text(clean(audit), encoding="utf-8")


if __name__ == "__main__":
    result = run()
    print(json.dumps({"train_rows": result["train"]["rows"], "test_rows": result["test"]["rows"],
                      "report": str(REPORT)}, indent=1))
