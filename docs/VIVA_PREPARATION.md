# Viva preparation

Quote numbers from [RESULTS_AND_DISCUSSION.md](RESULTS_AND_DISCUSSION.md); they come from the real runs.

## The project
**What is the problem statement?** Attackers use malicious URLs for phishing and malware. Blacklists miss new URLs and
many models cannot explain themselves. We classify a URL from its text and show why.

**Why this IEEE paper?** It proposes a hybrid CNN + BiLSTM framework with explainability and a dashboard, which can be
built and tested end to end. We also found inconsistencies in its reported numbers, so we re-ran everything with a
stricter protocol and report our own results.

**Why this dataset?** It is large (millions of labelled URLs), includes the raw URL needed by character models, and
comes with separate train and test files. Its weakness is source bias, which we measure and disclose.

**What is a malicious URL?** An address used to harm the visitor: phishing pages, malware downloads, scams.

**What improvements did you add beyond the paper?** Domain-disjoint splits, a test file used only once for reporting,
unseen-domain evaluation, ten independent models, calibration, a threshold rule, faithful explanations, an API and web
application, retraining with rollback, security measures and automated tests.

## Data
**What is lexical feature extraction?** Computing numbers from the text of the URL: lengths, counts of characters,
number of subdomains, path depth, entropy and keyword hits.

**Why are URL characteristics important?** Attackers often use long or random strings, many subdomains, brand names in
the wrong place, IP addresses or odd domain endings. These are visible without opening the page.

**Why not use the dataset's ready-made columns?** Several have no published definition. If we cannot recompute them for
a new URL, training and prediction would differ. So we define our own features and use one function for both.

**Why is preprocessing important?** Models learn whatever differences exist, including formatting accidents. We found
leading dots in one benign source and trailing slashes mostly in some sources, and removed them.

**Why separate training and test data?** To estimate performance on data the model has not learned from.

**What is data leakage?** Information from evaluation data reaching training, or a shortcut that will not exist in real
use. Examples: the same domain in training and validation, fitting a scaler on all data, or a column revealing the
source. We split by domain and fit everything on training rows only.

**What is overfitting?** Doing much better on training data than on new data. We watch the training-validation gap and
use early stopping, dropout and tree limits. **Underfitting** is doing poorly on both, as simple linear models can.

**What is class imbalance?** One class is much more common. A model that always says "benign" would look accurate. We
use class weights and report recall, F1 and balanced accuracy.

## Metrics
**Precision:** of the URLs flagged malicious, the share that really are. **Recall:** of the malicious URLs, the share we
catch. **F1:** their harmonic mean. **Macro F1:** average of the F1 of both classes.

**Why is the false-negative rate important?** A false negative is a malicious URL that we let through.

**Why is accuracy alone not enough?** With about 79 % benign test rows, always answering "benign" gives about 79 %
accuracy and catches nothing.

**ROC-AUC:** how well scores rank a malicious URL above a benign one, over all thresholds. **PR-AUC:** area under the
precision-recall curve; more informative when the positive class is rarer.

**What is calibration?** Adjusting scores so that, among URLs given 0.8, about 80 % are malicious. We use separate
calibration data. The SVM needs this because it outputs a margin, not a probability.

**How was the threshold chosen?** On validation data: high recall at near-best macro F1 with false-positive rate at most
2 % where achievable.

## Models
**Why multiple models?** To have baselines, to see what complexity buys, and to compare speed, size and explainability.

**Logistic Regression:** a weighted sum of features passed through the sigmoid function; weights are learned by
minimising log loss with L2 regularisation.

**Random Forest:** many decision trees, each trained on a bootstrap sample and random feature subsets; their
probabilities are averaged, which reduces variance.

**SVM:** finds the separating hyperplane with the largest margin. We use a linear SVM because kernel SVMs scale badly
with hundreds of thousands of rows.

**Gradient Boosting:** trees added one at a time, each correcting the errors (gradient of the loss) of the current
model. Our implementation is scikit-learn's histogram-based version.

**XGBoost:** gradient boosting with second-order gradients, explicit regularisation, column and row sampling, and fast
histogram tree building.

**MLP:** layers of weighted sums with ReLU activations, trained by back-propagation, ending in a sigmoid.

**CNN:** small filters slide over the character sequence and fire on local patterns such as `.php?` or `login`; max
pooling keeps the strongest responses.

**BiLSTM:** an LSTM keeps a memory controlled by gates; one reads the URL left to right and another right to left.

**Why combine CNN and BiLSTM?** The CNN finds local patterns; the BiLSTM models their order and context. Whether this
beats each part alone is an experimental question; see the ablation table and say what it showed.

**Hybrid versus ensemble?** The hybrid is one network trained jointly. An ensemble combines the outputs of separately
trained models.

**What is character-level tokenization?** Each character becomes an integer id; sequences are padded or cut to 128.

**What does the embedding layer do?** Turns each id into a learned vector so related characters can behave similarly.

**What is max pooling?** Keeping the largest value in each window: shorter sequences, strongest signals retained.

**How is padding handled in the hybrid?** A mask computed from the ids is pooled with the same stride and given to the
LSTM, so it ignores padding.

## Our measured results (development run, official test file of 1,682,213 URLs)
| Model | Accuracy | Malicious recall | Macro F1 |
|---|---|---|---|
| Soft-voting ensemble (default) | 95.46 % | 85.49 % | 0.9307 |
| Dual-input hybrid (extension) | 95.24 % | 84.48 % | 0.9270 |
| Hybrid CNN + BiLSTM (research model) | 95.22 % | 83.89 % | 0.9265 |
| CNN | 94.69 % | 80.86 % | 0.9172 |
| BiLSTM | 94.02 % | 78.50 % | 0.9060 |
| Gradient Boosting | 93.88 % | 78.23 % | 0.9039 |
| XGBoost | 93.80 % | 77.66 % | 0.9023 |
| MLP | 93.47 % | 76.50 % | 0.8968 |
| Random Forest | 93.37 % | 74.86 % | 0.8940 |
| Logistic Regression | 91.02 % | 66.29 % | 0.8525 |
| Linear SVM | 90.75 % | 65.47 % | 0.8478 |

**What did the ablation show?** The hybrid beat the standalone CNN by about 0.009 and the BiLSTM by about 0.021 in
macro F1 on this single run, but it is far slower than the CNN.

**Where does the system fail?** Legitimate links with long paths or ID codes can be flagged as malicious with high
probability, and malicious bare domains are often missed. Both come from how the dataset was collected. Say this openly
in a demonstration.

**Why do your numbers differ from the paper?** Different dataset, binary labels, 200,000 training rows and a
domain-disjoint protocol. The paper's own figures also disagree with each other.

## Explainability
**What is Explainable AI?** Methods that show which inputs influenced a prediction.

**How does SHAP work?** It treats features as players and gives each its average marginal contribution to the output over
combinations of features (Shapley values). The contributions plus a base value add up to the model output. TreeSHAP
computes this efficiently for trees.

**Neural models?** Occlusion: hide a character or segment and measure the change in the output. Integrated gradients:
accumulate gradients from a baseline input to the real input. Neither is attention, and neither proves causation.

## The system
**How does the frontend communicate with the models?** React sends JSON over HTTP to FastAPI, which calls the inference
service; it loads saved models once and returns structured results.

**How is a new URL analysed?** Validate → canonicalise → extract features and/or tokenise → saved model → calibration →
threshold → risk band → response. No training happens at request time.

**Why does the system not visit URLs?** Visiting could expose the server to malware, tell the attacker the link was
opened, or allow server-side request forgery.

**Limitations?** Source bias in the data, URL text only, a training sample on one laptop, drift over time, imperfect
calibration and no adversarial testing. See [PROJECT_LIMITATIONS.md](PROJECT_LIMITATIONS.md).

**How can the model be updated?** Collect human-verified labels, run `training.retrain check` (quality and drift), train
a candidate, compare on unchanged validation data, promote only if better, and roll back if needed. User submissions
are never used as labels automatically.
