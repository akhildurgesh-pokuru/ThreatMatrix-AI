# Project limitations

## Data
* **Different dataset from the paper.** Results cannot be compared with the paper's figures.
* **Source bias (most important).** Most rows come from sources containing a single class. Benign rank lists and
  directories are mostly bare domains; many malicious rows have paths. A model can partly learn the collection method.
  Ordinary benign URLs with long paths (deep links, search results, documents) are under-represented, so expect false
  positives on them even though test scores look good. Check the per-source and per-URL-shape tables in
  `RESULTS_AND_DISCUSSION.md`.
* **Random-looking test split.** The supplied test file shares many URLs and domains with the training file; use the
  unseen-domain subset to judge generalisation.
* **Age and drift.** The files are a snapshot (dated February 2024). Attack patterns change.
* **Imbalance.** About one row in five is malicious; class weights are used.
* **Labels** come from third-party lists and may contain errors.
* **No scheme or `www.`** in the data, so HTTPS cannot be used.

## Observed failure cases
* A legitimate shop product link with an ID code in its path was flagged by all ten models with probability near 1.
* About 30 % of malicious bare domains in the test file are missed by the default model.

## Method
* URL text only: no page content, redirects, DNS, WHOIS, certificates or reputation. A harmless-looking address on a
  compromised site cannot be detected from text.
* Character models read at most 128 characters; the end of longer URLs is ignored.
* Small, bounded hyperparameter searches; one random seed; no confidence intervals or significance tests.
* Calibration holds for data resembling the calibration partition. Under a different malicious share the probabilities
  will be off.
* False positives and false negatives both occur. "Likely safe" is not a safety guarantee.
* Attributions describe model sensitivity, not causes. Occlusion depends on the replacement token and can miss
  interactions between characters; TreeSHAP on the random forest explains the uncalibrated score.
* Adversarial evasion has not been tested.

## Computing
* 8 GB Apple M2 laptop, CPU only. Models use a 200,000-row training sample, a small share of the available rows.
  The `full` profile is implemented but has not been run, and the pipeline loads each partition into memory.
* Latency numbers were measured on that machine and will differ elsewhere.

## Software
* History has no user accounts; do not expose the server publicly without authentication.
* The rate limiter is per process and in memory.
* A request that exceeds the time limit returns 504, but its worker thread finishes in the background.
* Developed and tested on macOS only; Windows and Linux are supported in code but have not been run.
* Colab and Kaggle notebooks are provided but not executed there.
