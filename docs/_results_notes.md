## 15. Interpretation
*Written after reading the development-profile run of 28 November 2026. Re-check it if the models are retrained.*

* **Character models beat feature models.** CNN, hybrid and dual-input models lead the single models. The raw
  characters carry patterns that 64 summary features lose. Part of that advantage may be learning how individual
  sources write their URLs, which this evaluation cannot separate.
* **The hybrid helps over each of its parts** on this run (test macro F1 0.9265 against 0.9172 for the CNN and 0.9060
  for the BiLSTM), at roughly 50 times the CNN's single-URL latency.
* **The dual-input extension adds little over the hybrid.** Its test macro F1 differs by 0.0005, with higher recall,
  a higher false-positive rate and no gain on unseen domains.
* **Trees and the MLP** are close to one another (0.894 to 0.904) and far cheaper than the recurrent models.
* **Linear models underfit:** training, validation and test scores are all near 0.85, so the features interact in ways
  a linear boundary cannot express.
* **No strong overfitting** is visible: test scores are close to validation scores.
* **Bare domains are the hard case.** The default ensemble catches about 98 % of malicious URLs that have a path but only
  about 70 % of malicious bare domains. The `aa419` source (about 10 % recall) and `ALL-phishing-domains` (about 65 %)
  account for much of this: a plausible-looking domain name gives little textual evidence.
* **Legitimate deep links are the main false-positive risk.** Its false-positive rate is about 1 % on bare domains and
  9 % on URLs with a path or query, and about half on the small `manual` source of long benign URLs. In a manual spot
  check, an ordinary shop product link with an ID code was flagged by all ten models with probability near 1. This
  follows from the source and URL-shape bias described in the dataset audit. Calibrated probabilities are therefore
  **not trustworthy for URL types that were rare among benign training rows**.
* **Unseen domains** lower macro F1 by about 0.03. This subset also has a lower malicious share, which affects
  precision-based measures, so compare recall and false-positive rate as well.
* **Latency caveats.** Single-URL times were measured on a memory-constrained laptop with eager TensorFlow calls. The
  recurrent models and the single-row overhead of HistGradientBoosting could both be optimised; batch throughput is the
  fairer measure of model cost.
