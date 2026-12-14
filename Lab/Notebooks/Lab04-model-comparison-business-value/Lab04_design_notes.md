# Lab 4 – Comparing classifiers + business value of a decision (Tue 15 Dec 2026) – design notes

Files (this folder): `Lab04_ModelComparison.ipynb` (student, with `...` to fill) + `.html`, `Lab04_ModelComparison_solution.ipynb` + `.html` (with answers, executed on the real data, sklearn 1.9.1 / pandas 3.0.5; full run ≈ 3 min, of which the home grid search ≈ 100 s).

Short lab as decided from Lab 3 on: core sections 0–4 in class, section 5 = home exercises.

## Structure (2h)
0. Setup + recap: same prep and split as Lab 3 (RANDOM_STATE=42, cv5); preprocessing wrapped in `make_preprocess(num_cols, cat_cols)`, one-hot with `sparse_output=False` (GaussianNB needs dense) – 5'
1. Three classifiers in the same pipeline (Lab 2 best tree, k-NN k=50, GaussianNB); `cross_validate` with accuracy/precision/recall/AUC + fit/score times – 25'
2. k-NN: CV AUC vs k (5…201) with and without scaler, plot – 20'
3. Custom business value (adapted from the cost-matrix snippet) – 35'
   - 3.1 matrix in € for Bank Marketing (positive = subscriber): TN 0, FP −2 (useless call), FN −10 (subscriber lost, opportunity cost), TP +10 (net margin); `business_value` = (confusion matrix × VALUE).sum() / n (per client, `labels=[0,1]`), `make_scorer`; baselines call everybody / nobody
   - 3.2 CV value of the three models at threshold 0.5
   - 3.3 theoretical threshold p > 2/22 = 1/11 from expected value; `TunedThresholdClassifierCV(scoring=value_scorer)` per model
   - 3.4 test once: value per client, total €, calls, subscribers, test AUC
4. Wrap-up questions – 5'
5. Home: 5.1 GridSearchCV k-NN (k, weights, p) on AUC – why not on value_scorer; 5.2 CategoricalNB on categorical only and with numeric binned (fixed category lists + `min_categories`); 5.3 sensitivity to the matrix (FN = 0 → threshold 1/6; 10TP−2FP−10FN = 20TP−2FP−10P); 5.4 NB and correlated economic indicators (AUC vs over-confidence)

Adaptation of the original snippet: the original explanation (credit risk) swapped FP and FN (with positive = risky client, FP = rejecting a good client, FN = approving a risky one) and did not match Bank Marketing; the matrix values were kept, re-interpreted for the call campaign. Scorer returns the value per client instead of the total (comparability CV vs test) and uses `labels=[0,1]` (robust when a fold has no predicted yes).

## Reference results (solution run on bank-additional-full.csv)
- CV (5-fold, training): tree acc 0.901 / prec 0.652 / rec 0.255 / AUC 0.777; k-NN 0.899 / 0.648 / 0.232 / 0.775 (score time 1.5 s vs 0.03); GaussianNB 0.731 / 0.249 / 0.689 / 0.765
- k-NN CV AUC with/without scaler: k=5 0.724/0.720, 15 0.756/0.752, 31 0.769/0.760, 51 0.775/0.768, 101 0.782/0.774, 201 0.783/0.779
- Baselines (training): call everybody −0.648 €/client, call nobody −1.127
- CV value at 0.5: tree −0.583, k-NN −0.632, NB −0.043
- Tuned thresholds (theory 0.091): tree 0.099 (CV −0.008), k-NN 0.114 (−0.004), NB 0.333 (−0.037)
- Test (12,353 clients): tree 0.054 €/client = 672 €, 2,516 calls, 892 of 1,392 subscribers, AUC 0.798; k-NN 570 €, 2,952 calls, 927 subs, AUC 0.790; NB 138 €, 4,114 calls, 1,013 subs, AUC 0.778; call everybody −8,002 €; call nobody −13,920 €
- Home 5.1: best k=201, p=1, uniform, CV AUC 0.785, test AUC 0.800 (optimum on grid border)
- Home 5.2: CategoricalNB categorical only 0.748; + numeric binned 0.778 (vs GaussianNB 0.765, tree 0.777)
- Home 5.3 (FN=0): theory 1/6; tuned tree threshold 0.146 → 2,005 calls, 826 subscribers, accounting value 5,902 € on test
- Home 5.4: corr emp.var.rate–euribor3m 0.97, euribor3m–nr.employed 0.94; NB all vs without emp.var.rate, euribor3m: AUC 0.764 → 0.756, share p>0.9 0.264 → 0.237, mean prob 0.322 → 0.336 (true rate 0.113); tree AUC 0.777 → 0.781
