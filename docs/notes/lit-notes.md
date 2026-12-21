# Literature notes

Full-text summaries of papers in `docs/txt/lit/`. Each entry: citation, problem, data, methods, key results, relevance to this term paper.

---

## 1. Rodrigues, Markou, Pereira (2019) — `1808.05535v1.txt`

**Citation:** Rodrigues, F., Markou, I., & Pereira, F. C. Combining time-series and textual data for taxi demand prediction in event areas: a deep learning approach. *Information Fusion*. https://doi.org/10.1016/j.inffus.2018.07.007 (arXiv preprint Aug 2018).

**Problem:** Forecast next-day taxi demand in areas with special events (concerts, sports). Routine-based models fail under non-recurrent events.

**Data:** 1.1 billion NYC taxi trips (Jan 2009 – Jun 2016); two study areas (~500 m boxes) around Barclays Center and Terminal 5; daily pickup counts. Weather from NOAA (Central Park). Event data scraped from venue website (751 events) and Facebook API (315 events): title, date, time, description.

**Methods:**
- Detrending with a historical-averages model (mean per time-of-day × day-of-week from train set); models predict residuals. Authors say this makes even simple linear models competitive baselines.
- Text: preprocessing (HTML removal, lowercasing, tokenisation, lemmatisation, stopword removal), GloVe 300-d embeddings, three 1D conv layers + max-pooling, optional soft attention conditioned on the time-series representation.
- Two fusion architectures: DL-LSTM (LSTM over series + event indicator) and DL-FC (fully connected layers over lagged observations). Latent vectors combined in a final dense layer. Adam, batch size 64, validation set for model selection.
- Baselines: SVR (linear kernel), Gaussian processes; incremental inputs L (lags), +W (weather), +E (event presence), +T (event text).
- Metrics: MAE, RMSE, MAPE, R². 30 runs averaged.
- Splits: Barclays train Jan 2013–Sep 2014, val rest of 2014, test Jan 2015–Jun 2016; Terminal 5 train 2013–2014, val 2015, test 2016.

**Key results:**
- Lags only: at Barclays, LSTM did not beat DL-FC or SVR (supports Gers et al. that LSTM superiority does not carry over to simple time-window tasks); at Terminal 5, LSTM was best. The best architecture depends on the area's characteristics.
- Event presence gave the largest gain (DL-FC Barclays: MAE −20.8%, RMSE −16.0%). Text added more (Barclays DL-FC MAPE 15.6 → 12.3; Terminal 5 DL-FC MAPE 19.6 → 16.1).
- Errors are larger on event days (non-recurrent, harder to forecast).

**Relevance:**
- Supports simple baselines + detrending (historical averages) as strong comparators.
- Shows LSTM is not automatically better than MLP on lagged count series; architecture choice is data-dependent.
- Exogenous inputs (weather, events) substantially improve count forecasts — motivates adding LHMT weather / planned events from Spinta.
- Metric set (MAE, RMSE, MAPE, R²) reusable.

---

## 2. Rabbani, Medri, Samad (2024) — `2401.04266v1.txt`

**Citation:** Rabbani, S. B., Medri, I. V., & Samad, M. D. (2024). Attention versus contrastive learning of tabular data — a data-centric benchmarking. arXiv:2401.04266.

**Problem:** Deep learning has not clearly beaten traditional ML on tabular data; prior benchmarks use few, selectively chosen (often very large) datasets and limited baselines, biasing conclusions.

**Data:** 28 OpenML classification datasets — 14 "hard" (GBT beats logistic regression by ≥4% accuracy, idea from Grinsztajn et al.) and 14 "easy". Median UCI tabular dataset: ~660 samples, ~18 features. Dataset stats reported: feature-to-sample ratio (F-S), mean absolute feature correlation (C-score).

**Methods (13):** LR, GBT; DNN, DNN with autoencoder pretraining (DNN-AE); attention: TabNet, FT-Transformer, NPT, SAINT; contrastive (SCARF framework) with corruption strategies Pass, Noise, Sample, CutMix, RFC, and proposed WCR. 30 random 70/10/20 splits; default hyperparameters for DL, tuned for ML; weighted F1, average rank, Wilcoxon signed-rank test (α=0.05), win matrix.

**Key results:**
- No single best method across all tabular datasets; rank ordering varies with dataset heterogeneity → dataset/baseline choice can bias benchmarks.
- Hard datasets: SAINT (attention + contrastive) best average rank 1.69, NPT 3.75, GBT 5.79, DNN-AE 6.21, DNN 8.57. SAINT statistically beats GBT on 17/22 datasets.
- Easy datasets: DNN-AE best average rank (4.64); traditional DL wins 9/14; attention methods rank poorly (TabNet 11.92). TabNet had the lowest F1 on 19/28 datasets.
- Attention methods (NPT, SAINT) run out of memory with ~100+ features; contrastive learning preferred for high-dimensional data. GBT best on low F-S (tall) data.
- Compute: GBT fastest by orders of magnitude (37 s vs DNN 894 s, FTT 3407 s, NPT 27978 s on one dataset). FTT offers a good time/performance trade-off.
- Recommendation: use the LR-vs-GBT gap to judge whether a dataset is worth advanced deep methods.

**Relevance:**
- Supports the "no universally best method" argument and data-dependent method selection.
- Warns against TabNet as a default; FT-Transformer as a reasonable cost/performance choice.
- Methodology ideas: multiple random runs, Wilcoxon test, average rank across datasets — applicable when comparing methods on 3+ Spinta datasets.
- Classification only; not time series.

---

## 3. Ye, Liu, Cai, Zhou, Zhan (2025) — `2407.00956v4.txt`

**Citation:** Ye, H.-J., Liu, S.-Y., Cai, H.-R., Zhou, Q.-L., & Zhan, D.-C. (2025). A closer look at deep learning methods on tabular datasets. arXiv:2407.00956v4. Code/data: https://github.com/LAMDA-Tabular/TALENT

*Read: main text §1–8. Skipped: per-dataset Table 1, figure data, appendix tables.*

**Problem:** Tabular domain lacks a unifying benchmark (no ImageNet equivalent); narrow/outdated benchmarks give biased conclusions. Need broad, up-to-date comparison including pretrained foundation models.

**Data:** TALENT: 300 datasets (120 binary, 80 multi-class, 100 regression) from UCI, OpenML, Kaggle, 13 domains. Filters: N ≥ 500, d ≥ 5, ≤ 20% missing, no trivial tasks, dedup. Talent-tiny (45 datasets) for fast evaluation; Talent-extension for high-dim, many-class, very large data. Notes that some datasets have temporal distribution shift and 13 have leakage.

**Methods (40):** Dummy, LR, KNN, SVM, RFM/xRFM; RF, XGBoost, LightGBM, CatBoost; MLP variants (MLP, ResNet, SNN, MLP-PLR, RealMLP); DCNv2, TabCaps; token-based (AutoInt, TabTransformer, FT-T, ExcelFormer); regularisation-based (TANGOS, SwitchTab, PTaRL); tree-mimic (NODE, GrowNet, TabNet, DANets); neighbourhood (TabR, ModernNCA); ensemble DNNs (TabM, MNCA-ens); foundation models (TabPFN v1/v2, TabICL, + adaptations).
- Protocol: 64/16/20 split, Optuna 100 trials per method–dataset, 15 seeds; preprocessing: mean imputation, standardisation, ordinal/one-hot encoding; AdamW, batch 1024.
- Criteria: average rank, Wilcoxon–Holm critical difference, relative improvement over MLP, shifted geometric mean error / nRMSE, PAMA (share of datasets where method is best). Regression: RMSE, MAE, R².

**Key results:**
- Foundation models (TabPFN v2, TabICL) rank best overall and narrow — but do not eliminate — the tree advantage.
- GBDTs (CatBoost, LightGBM, XGBoost) remain strong, stable, statistically robust baselines; no significant differences among them; CatBoost particularly strong in regression and at large scale.
- Tuned MLPs (RealMLP, MLP-PLR) and ModernNCA rival ensembles; vanilla MLP weak. Outperforming a well-tuned MLP is non-trivial.
- Token-based (FT-T) stable but not decisively better than ensembles; FT-T degrades with high d and >10 classes.
- NODE, TabNet, GrowNet, SwitchTab underperform / unstable.
- Fewer than 10 methods account for >80% of best results (shortlist: TabICL, TabPFN v2, MNCA-ens, ModernNCA, CatBoost, LightGBM, TabM).
- Large equivalence groups in statistical tests → no universally dominant method.
- Raw-feature DNNs (MLP, RealMLP) worst on mixed numerical+categorical data; trees best there; FT-T closer to trees thanks to embeddings. TabPFN v2 weakest on purely categorical data.
- Heterogeneity (categorical–numerical interplay, sparsity, entropy variance) largely determines which family wins.
- Stress tests: at very large scale trees regain the edge; in ultra-high-dim, linear models are competitive.

**Relevance:**
- Strong citation for "GBDT remains a strong baseline; deep methods competitive but no universal winner" (supports comparing DL against a baseline in this term paper).
- Recommends tuned MLP as a baseline to beat — relevant for lagged-feature forecasting.
- Warns TabNet is unreliable; FT-T/RealMLP/TabM reasonable DL candidates for tabular features.
- Mentions time-series forecasting as a tabular application and temporal distribution shift as an open problem — relevant because forecasting requires time-ordered splits, not random splits.

---

## 4. Somvanshi, Das, Javed, Antariksa, Hossain (2024) — `2410.12034v1.txt`

**Citation:** Somvanshi, S., Das, S., Javed, S. A., Antariksa, G., & Hossain, A. (2024). A survey on deep tabular learning. arXiv:2410.12034.

*Read: main text §1–8. Skipped: reference list.*

**Problem:** Survey of how deep learning has been adapted to tabular data, which lacks spatial/sequential structure and is dominated by tree ensembles. Focus on historical evolution and architectures, explicitly *not* on a systematic performance comparison.

**Data:** No new experiments (one illustrative TabNet vs FT-Transformer random-search plot, Fig. 12). Authors are from transportation engineering; examples use crash-severity tables.

**Methods (reviewed):**
- Challenges: heterogeneous feature types (numerical, categorical, timestamps, text, images…), no spatial/temporal locality (column order meaningless), overfitting on small datasets.
- Classical: LR, SVM, decision trees, GBDT — strengths (interpretability, speed, robustness to uninformative features, learn irregular/locally constant functions) and weaknesses (scalability of deep trees, overfitting, univariate splits, imbalance).
- Timeline tables: 2016–20 (Wide&Deep, DeepFM, RLN, TabNN, xDeepFM, SuperTML, DeepGBM, NODE, TabNet, TabTransformer, Net-DNF, NON, VIME); 2021–22 (SCARF, IGTD, DNN2LR, Boost-GNN, regularised DNNs, SAINT, NPT, ARM-Net, GANDALF, Ptab, TabDDPM, TabLLM); 2023–24 (XTab, Trompt, GNN4TDL, ReConTab, HYTREL, TabR, TabTranSELU, LF-Transformer, BiSHop, CARTE, SwitchTab, TP-BERTa, MambaTab).
- Shallow nets: MLPs can rival GBDT with tuning/regularisation (Kadra et al. "regularisation cocktail"; Grinsztajn: ResNet/MLP competitive with regularisation; MLP+ with leaky gates, ghost batch norm).
- Architecture families: attention (TabNet, TabTransformer, FT-Transformer, SAINT, TaBERT, TabTranSELU), hybrid tree–NN (NODE, DeepGBM), regularisation (Mixup, dropout, weight decay, RLN, MLR).
- Training strategies: data augmentation (SMOTE, CTGAN, WCGAN-GP, VAEs), cross-validation (k-fold, stratified, nested, LOOCV — cost vs bias), transfer learning (TransTab, TP-BERTa, pseudo-features), self-supervised learning (SubTab, VIME, STab, masked encoding).
- Future directions: explainability (SHAP, LIME, Integrated Gradients) and SSL.

**Key results / claims:**
- Tree ensembles (XGBoost, RF) still often outperform DL on medium-sized tabular data even after tuning; TabNet frequently beaten by XGBoost, needs more tuning, trains slowly, overfits small data.
- FT-Transformer beats ResNet/MLP on many tasks and outperformed TabNet in the authors' illustrative search; but attention scales quadratically in the number of features.
- NODE/DeepGBM add training cost and tuning burden; NODE combined with XGBoost helps.
- Deeper DANets show diminishing returns due to limited feature space.
- Increasing CV folds (5 → 10) raises compute without proportional gains; nested CV is least biased but expensive.
- Acknowledged limitation: no rigorous cross-model benchmark — claims are largely qualitative, taken from cited papers.

**Relevance:**
- Useful background/taxonomy citation for the related-work chapter (DL families for tabular data, their trade-offs).
- Reinforces "GBDT is a strong baseline; tuned MLP can compete" and cautions against TabNet — consistent with papers #2 and #3.
- Notes timestamps should be decomposed into day/month/hour features — matches calendar feature engineering for count forecasting.
- Survey explicitly treats rows as order-free (no temporal dependence); time-series forecasting needs time-ordered validation rather than the random/stratified k-fold CV it reviews.
- Weak as evidence for performance claims (no own benchmark); prefer #2/#3 for quantitative statements.

---

## 5. Ren, Zhao, Huang, Honavar (2025) — `2501.03540v1.txt`

**Citation:** Ren, W., Zhao, T., Huang, Y., & Honavar, V. (2025). Deep learning within tabular data: foundations, challenges, advances and future directions. arXiv:2501.03540.

*Read: full text §1–4. Skipped: reference list. Note: marked "ongoing work"; text has duplicated sections (§2.2/2.4, §2.3/2.5) and missing citations.*

**Problem:** Survey of tabular *representation learning*, organised around three design elements — training data, architectures, learning objectives — with emphasis on universality across downstream tasks.

**Data:** No experiments. 127 papers (2020+, deep learning only) from ACM DL, IEEE Xplore, Google/Semantic Scholar, DBLP; most from ICLR, NeurIPS, AAAI, ICML.

**Methods (taxonomy):**
- Task definitions: classification, regression, clustering, anomaly detection, imputation, retrieval, test-time adaptation.
- Tabular properties: heterogeneity (types and marginal distributions), context-dependent semantics (value "100" meaningless without header), row/column permutation invariance, noise and missingness (incl. missing-not-at-random), inter-column and inter-row relations.
- **Attribute encoding:** feature tokenisers (linear per-column embedding, as in FT-Transformer/TabTransformer); two-stage VAE latent representations; discretisation into bins with piecewise-linear or periodic encodings; "header is value" cell serialisation; knowledge-graph-enhanced feature embeddings.
- **Inter-column dependency:** hierarchical (tree hybrids: DeepGBM, NODE, GrowNet; neural modules: TabCaps, TANGOS, Net-DNF; GNNs over feature/instance/bipartite graphs); interactive/sequential (TabNet, SAINT, NON, differentiable decision trees); latent structure discovery (NAS: AGEBO-Tabular, TabNAS).
- **Side tasks:** generation (GAN: medGAN, TableGAN, CTGAN; VAE: VAEM, TabSyn, HH-VAE, GOGGLE; diffusion: CoDi, TabDDPM, STaSy, SOS); imputation (statistics-, KNN-, graph-based); pretraining (within-table: VIME, SCARF, SubTab; across-table: TransTab, MediTab, TabRet, UniTabE; cross-domain: XTab; LLM-based: TabLLM, AnyPredict, GReaT, GraphCare, Chain-of-Table).
- Distribution-shift types for transfer: covariate shift, varying columns, cross-domain.

**Key results / claims:**
- Qualitative only; no benchmark numbers.
- Bin-based numerical embeddings noted as giving large gains (element representation).
- Open problems: theory, transferability of tabular representations, **temporal dependency modelling** (most work assumes static rows), missing features/labels, continual distribution shift, test-time adaptation, LLM integration.

**Relevance:**
- Background citation for tabular data properties (heterogeneity, permutation invariance) and a taxonomy of DL approaches.
- Explicitly identifies temporal/sequential tabular data and continual distribution shift as under-studied — can be used to motivate that time-series count forecasting is not covered by standard tabular DL benchmarks.
- Numerical embeddings (binning, periodic encoding) are a possible input-encoding choice for lag/calendar features.
- Low evidential weight (preprint, no experiments, editing issues); cite for framing only.

---

## 6. Jiang, Liu, Cai, Zhou, Ye (2025) — `2504.16109v1.txt`

**Citation:** Jiang, J.-P., Liu, S.-Y., Cai, H.-R., Zhou, Q., & Ye, H.-J. (2025). Representation learning for tabular data: a comprehensive survey. arXiv:2504.16109. Repo: https://github.com/LAMDA-Tabular/Tabular-Survey

*Read: main text §1–11. Skipped: reference list. Same LAMDA group as #3 (TALENT).*

**Problem:** Systematic survey of deep tabular representation learning for supervised classification/regression, incl. evaluation practice, tree-vs-DNN debate and the new foundation-model line.

**Data:** No new experiments. Reviews benchmarks: Fernández-Delgado (179 classifiers, 121 datasets; RF best), Grinsztajn (45 datasets), TabZilla (176 datasets; TabPFN best on average but limited tuning), Rabbani et al. (28 datasets, = #2), TALENT (300+ datasets, = #3); semantic-rich corpora (UniTabE, OpenTabs, TabLib, T4) for pretraining.

**Methods (taxonomy):**
- **Specialized** (train/test on one dataset):
  - Feature aspect — encoding (ordinal, one-hot, target/leave-one-out; numerical PLE and periodic embeddings from MLP-PLR; "frequency reduction"; feature tokenisers as in AutoInt, TabTransformer, SAINT, FT-T), selection (GrowNet, NODE, NODE-GAM, TabNet, GRANDE), projection (MLP/ResNet from RTDL, regularisation cocktails, RealMLP, SNN, NAM, BiSHop), interaction (DCNv2, AutoInt, TabTransformer, DANets, SwitchTab, ExcelFormer, AMFormer).
  - Sample aspect — sample interaction (SAINT, NPT, Hopular, Trompt, PTaRL), neighbour retrieval (DNNR, TabR, ModernNCA).
  - Objective aspect — PTaRL prototypes, RLN, regularisation cocktails, TANGOS.
- **Transferable** (pretrain + fine-tune): homogeneous (VIME, SubTab, SEFS, MET, SCARF, STab, DACL+, supervised/target-aware pretraining), heterogeneous (TabRet, ORCA, TabToken, pseudo-features, XTab, DEN), language-model based (TransTab, UniTabE, CM2, TP-BERTa, CARTE; LLM feature engineering CAAFE, FeatLLM; serialisation LIFT, TabLLM, UniPredict), vision-model based (DeepInsight, REFINED, TAC, IGTD, SuperTML, Tab2Visual).
- **General / foundation** (zero-shot): TabPTM, HyperFast, MotherNet; TabPFN v1 (N<1000, d<100, C<10), TabPFN v2 (N<10k, d<500, two-way attention, built-in ensembling), TabICL, TabForestPFN, etc.; LLM-based TabuLa-8B, GTL, MediTab.
- **Ensembles:** joint (TabM with BatchEnsemble, BETA, LLM-/PFN-Boost), post-hoc (seed bagging, TabPFN perturbation/portfolio ensembles).
- Extensions: clustering, anomaly detection, generation, interpretability, open-environment/distribution shift, multimodal, table understanding.

**Evaluation practice (§2.4–2.5):**
- Single-task metrics: accuracy, AUC, F1, ECE; regression MSE, MAE, RMSE, R².
- Multi-dataset aggregation: average (Friedman) rank + critical-difference tests (Wilcoxon–Holm, Friedman, Nemenyi), PAMA, P95, normalised accuracy / nRMSE, shifted geometric mean error, relative improvement over MLP, ELO scores.
- Protocol: 64/16/20 split; Optuna tuning; early stopping on validation; multiple seeds and/or cross-validation. Holdout tuning can overfit the validation set; 5-fold CV tuning overturned TabZilla's meta-feature conclusions; reshuffling splits can make holdout competitive.

**Key results / claims:**
- DNN advantages: high-order interactions, end-to-end learning, multimodal integration (incl. time series), online/incremental learning, transfer.
- Tree advantages: learn high-frequency/irregular functions, handle mixed types natively, cheaper to train, robust to noise/missing values/outliers/skew, interpretable. GBDT remains the standard strong baseline; DL advantage shrinks as more datasets are added.
- Well-tuned simple MLP/ResNet are competitive; regularisation cocktails can beat XGBoost.
- Standard tabular ML assumes i.i.d. rows. **Temporal shift:** TabReD argues for time-based train/test splits; most methods degrade under temporal shift, TabM is relatively robust; a temporal embedding (trend + periodicity) plus refined training protocol restores competitiveness (e.g. ModernNCA). Drift-Resilient TabPFN models shift explicitly. TabPFN also applied to time-series forecasting.
- Open questions: dynamic/open environments, scope and scaling of foundation models, whether foundation models always help, efficiency, multimodality.

**Relevance:**
- Best single overview citation for the tabular-DL landscape and evaluation methodology (more rigorous than #4/#5).
- Supports the evaluation design: MAE/RMSE/R², multiple seeds, rank aggregation across datasets, relative improvement over MLP baseline.
- Directly supports **time-ordered splits** (TabReD) and temporal embeddings for trend/periodicity — relevant to calendar/lag feature design for count forecasting.
- Candidate models for a lagged-feature regression setup: tuned MLP / RealMLP, TabM (robust under temporal shift), CatBoost/LightGBM baselines; TabPFN v2 feasible only if N < 10k.

---

## 7. Jiang, Song, Huang, Song, Xia, Cai, Wang, Kim, Shibasaki (2019) — `3292500.3330654.txt`

**Citation:** Jiang, R., Song, X., Huang, D., Song, X., Xia, T., Cai, Z., Wang, Z., Kim, K.-S., & Shibasaki, R. (2019). DeepUrbanEvent: A system for predicting citywide crowd dynamics at big events. *KDD '19*, 2114–2122. https://doi.org/10.1145/3292500.3330654. Code: github.com/deepkashiwa/DeepUrbanEvent

**Problem:** Short-term (30/60 min ahead) citywide prediction of crowd density and crowd flow during big events (earthquake, typhoon, New Year, marathon), when mobility decouples from daily routines. Aim: predict only from the most recent observations, deployable online.

**Data:** NTT DoCoMo "Konzatsu-Tokei" GPS logs, ~1.6 M users (~1% of Japan's population), Aug 2010 – Jul 2013; ~100–130k users/day in Greater Tokyo. Interpolated to 5-min sampling; 80×80 grid of ~500 m cells. Density = people per cell; flow = transitions to each of 15×15 neighbouring cells (225 channels).

**Methods:**
- Crowd density/flow framed as video prediction: 4D tensors (timestep, height, width, channel).
- CNN autoencoder (1×1 convs) compresses flow channels 225 → 4.
- Multitask ConvLSTM encoder–decoder (seq2seq, 4 ConvLSTM layers, batch norm), shared latent for density + flow, loss = 0.5·MSE_density + 0.5·MSE_flow. Multi-step-to-multi-step output to avoid error accumulation of autoregressive one-step models.
- Input/output: α = β = 6 steps (30 min) or 12 steps (60 min).
- Training: only 10 days before each event (2,880 timeslots); random 80/20 train/val split of sample pairs; test = event day. Adam, lr 1e-4, batch 4, 200 epochs; fixed scaling factors (density /500, flow /100).
- Baselines: HistoricalAverage (mean of last 10 days), CopyYesterday, CopyLastFrame (persistence), per-cell ARIMA, VAR, CityMomentum, ST-ResNet, CNN, CNN Enc.-Dec., multitask CNN Enc.-Dec., ConvLSTM, ConvLSTM Enc.-Dec.
- Metric: MSE only.

**Key results:**
- Multitask ConvLSTM Enc.-Dec. best on all four events for density (e.g. 30-min density MSE, earthquake: 5.55 vs ST-ResNet 6.54, CopyLastFrame 7.82, ARIMA 10.43, HistoricalAverage 106.0).
- **Persistence (CopyLastFrame) is a very strong baseline** — beats ARIMA, VAR, CityMomentum, and plain CNN at 30 min; routine-based baselines (HistoricalAverage, CopyYesterday) fail badly under events.
- ConvLSTM > CNN on video-like data; encoder–decoder > autoregressive for multi-step; multitask learning helps.
- Gap between deep models and persistence grows with horizon (60 min).
- Limitations: data covers ~1% of population; no transport network or other external data.

**Relevance:**
- Evidence that under non-recurrent events, **historical-average/seasonal baselines break down** while persistence stays strong — complements #1, where detrending with historical averages helped for next-day forecasting. Baseline choice must match horizon and regime.
- Supports including naive baselines (last value, same time yesterday/last week, historical mean) in the comparison.
- Encoder–decoder multi-step output vs recursive one-step forecasting is a design choice relevant if multi-step horizons are predicted.
- Different setting (dense GPS grids, minutes-ahead, video-style spatial models) — spatial ConvLSTM approach not directly applicable to tabular event-count data; single metric (MSE) and only 10 training days per event limit generality.

---

## 8. Wu, Huang, Zhang, Chawla (2020) — `3366423.3380296.txt`

**Citation:** Wu, X., Huang, C., Zhang, C., & Chawla, N. V. (2020). Hierarchically structured transformer networks for fine-grained spatial event forecasting. *WWW '20*, 2320–2330. https://doi.org/10.1145/3366423.3380296

**Problem:** Predict next-day occurrence of crime events per category in fine-grained grid cells. At fine resolution the region–time–category tensor is extremely sparse/imbalanced (most cells have non-zero ratio in (0, 0.1]), which hurts standard deep ST models.

**Data:** Crime reports, NYC (Burglary 31.8k, Robbery 33.5k, Felony Assault 40.4k, Grand Larceny 85.9k) and Chicago (Theft 124.6k, Battery 99.4k, Criminal Damage 59.9k, Assault 38.0k). Daily time step. Grids 1 km × 1 km (NYC 830, Chicago 664 regions) and 2 km × 2 km (region counts reported inconsistently: 248/189 vs 368/286). Target is **binary** (event occurred or not), not counts.

**Methods:**
- STtrans: (1) spatial-temporal transformer — multi-head self-attention over an L×L neighbourhood × T past days, inputs = region embedding + sinusoidal relative-time embedding; (2) average pooling over time; (3) cross-category transformer to share information between crime types; (4) MLP + dropout + sigmoid; binary cross-entropy.
- Adversarial training (FGM-style parameter perturbations, loss L + λL(Θ+Δ_adv)) for robustness under imbalance.
- Protocol: 6 months chronological, train:val = 5:1, test = following month; repeated for Jan/Mar/May/Jul/Sep/Nov; averaged over test days. Adam, lr 1e-3, batch 64, hidden 64, sequence length T = 10, early stopping.
- Baselines: ARIMA, SVR, ST-RNN, DRN (stacked LSTM), DeepCrime (attentive RNN), ARM, Conv-R (CNN + RNN), NeurMF.
- Metrics: Micro-/Macro-F1 across categories; per-category F1 and AUC. (Formulas for Micro/Macro in the paper appear swapped.)

**Key results:**
- STtrans best overall; 1 km grid Macro-F1: NYC 0.294 vs DeepCrime 0.264, ARIMA 0.214; Chicago 0.358 vs 0.328, ARIMA 0.259.
- Coarser grid (2 km) much easier (Macro-F1 ~0.52–0.55): sparsity is the main difficulty.
- ARIMA/SVR clearly worst at 1 km; at 2 km the gap narrows (Chicago Macro-F1: ARIMA 0.516 > ST-RNN 0.496, Conv-R 0.506). Attentive/conv-recurrent models mostly > plain RNNs.
- Not uniformly best: e.g. NYC March Micro-F1 STtrans 0.232 < DeepCrime 0.236.
- Gap to baselines grows as data become sparser. Ablations: removing cross-region, temporal pooling, or cross-category module each hurts.
- Performance saturates at T ≈ 10 past days; larger hidden size can overfit on sparse data.

**Relevance:**
- Relevant analogue for **sparse, zero-inflated event counts** at fine spatial granularity — aggregation level strongly controls difficulty; supports choosing a coarser aggregation (e.g. municipality/day) for the term paper.
- Uses chronological train/val/test splits and rolling test months across seasons — good protocol to mirror.
- Cross-category sharing suggests multi-output models across event types can help sparse categories.
- Limitations for comparison: binary target (not count regression), no naive/historical-average baseline, no significance tests, single runs; classical baselines (ARIMA/SVR) likely weakly configured.

---

## 9. Jiang, Cai, Wang, Yang, Fan, Chen, Song, Shibasaki (2022) — `3472300.txt`

**Citation:** Jiang, R., Cai, Z., Wang, Z., Yang, C., Fan, Z., Chen, Q., Song, X., & Shibasaki, R. (2022). Predicting citywide crowd dynamics at big events: a deep learning system. *ACM Transactions on Intelligent Systems and Technology*, 13(2), Article 21. https://doi.org/10.1145/3472300. Code: github.com/deepkashiwa20/DeepUrbanEvent

*Journal extension of #7 (DeepUrbanEvent, KDD '19). Same data, model, protocol and — verbatim — the same result tables. Only differences are noted below.*

**Problem / Data / Methods:** As in #7. Additions:
- Expanded related work: trajectory-based (ST-RNN, DeepMove, CityMomentum), mesh-based (density/demand: DeepSD, DMVST-Net, Periodic-CRN; in/out-flow: ST-ResNet, STDN, DeepSTN+; transitions: MDL, GEML) and network/graph-based (DCRNN, STGCN, Graph WaveNet, GMAN, etc.).
- Data representativeness: 145,507 users in Greater Tokyo (~1% of population), skewed towards young people; GPS-derived home population vs census on 1 km mesh: linear fit with R² = 0.79.
- Loss weight λ·MSE_density + (1−λ)·MSE_flow, λ = 0.5.
- **Dynamic crowd mobility graph:** weighted K-means (K = 100) on predicted density → nodes (regions of interest); predicted flow → transition matrices, chained to multi-step transition probabilities Ω₁:β → edges.

**Key results (new beyond #7):**
- Predicted graph nodes match ground truth well; edge transition probabilities are **underestimated**.
- Efficiency: 271k parameters; ~80 epochs to converge (30 min), ~100 (60 min); ~120 s/epoch; inference < 1 s.
- Hyperparameters: MSE increases gradually as α/β grows from 3 to 15 (LSTM limit on long sequences); λ trades off density vs flow error as expected.
- Prototype system deployed/planned with Tokyo Metropolitan Government.

**Relevance:**
- Cite together with #7; adds the representativeness check (sample vs census, R²) — a useful pattern if Spinta data coverage/under-reporting needs to be discussed.
- Error rises as α/β grows, but α and β are varied jointly, so this confounds input window length with forecast horizon — weak evidence on lag-window choice alone.
- Otherwise same relevance/limitations as #7.

---

## 10. Li, Tsai, Chen, Liao (2025) — `3744918.txt`

**Citation:** Li, C.-T., Tsai, Y.-C., Chen, C.-Y., & Liao, J. C. (2025). Graph neural networks for tabular data learning: a survey with taxonomy and directions. *ACM Computing Surveys*, 58(1), Article 16. https://doi.org/10.1145/3744918. Repo: https://github.com/Roytsai27/awesome-GNN4TDL

*Read: main text §1–7 and supplementary appendices A–D. Skipped: reference list.*

**Problem:** Deep tabular models under-exploit latent correlations between instances and between features. Survey of how GNNs are used for tabular data learning (GNN4TDL): graph formulation, construction, representation learning, training plans, applications.

**Data:** Survey. Small own benchmark (App. B): California Housing (CA, 20.6k, regression), House (HO, 22.8k, regression), EM (10.9k, 3 classes), Helena (HE, 65k, 100 classes), Adult (AD, 44.8k, binary); 80/20 random split, 5 seeds; MSE / accuracy.

**Methods (taxonomy):**
- Motivation for GNNs: instance correlation, feature interaction, high-order connectivity, semi-supervised label propagation, inductive capability.
- **Graph formulation:** homogeneous instance graphs (rows as nodes; typically ≤ 64 features), homogeneous feature graphs (columns as nodes: Fi-GNN, T2G-Former, Table2Graph), heterogeneous (instance–feature bipartite: GRAPE, FATE; multi-relational/multiplex: TabGNN; knowledge graphs: PLATO; relational DBs: RelBench), hypergraphs (HCL, HyTrel, PET).
- **Graph construction:** intrinsic structure (instance–feature, shared values, foreign keys), rule-based (kNN, thresholding, fully connected, same feature value), learning-based (metric/kernel: IDGL, DGM; neural: SLAPS, SUBLIME, TabGSL; direct learnable adjacency: LDS, Table2Graph), retrieval- and knowledge-based.
- **Representation learning:** GCN, GAT, GraphSAGE, GIN, GGNN, GAE; heterogeneous HAN, HGT; specialised designs for label adjustment, feature-relation modelling, neighbour sampling, missing values, temporal dependency (MedGraph, ST-GNN), heterophily, permutation invariance.
- **Training plans:** auxiliary tasks (feature reconstruction, denoising AE, contrastive, graph/sparsity regularisation, property preservation); strategies (two-stage, adversarial, bi-level, pretrain–finetune, end-to-end — most common).
- Applications: fraud/anomaly detection, CTR, medical prediction, missing-data imputation (e.g. GRIN for spatio-temporal sensor data), fintech, relational databases.

**Key results / claims:**
- Own benchmark: feature-graph T2G-Former best on all 5 datasets (e.g. HE acc 53.9% vs SUBLIME 43.1%, CA MSE 1.05e5 vs FATE 1.17e5). Runner-up varies by dataset (FATE on CA, SUBLIME on HO/HE, Fi-GNN on EM/AD); authors nonetheless argue feature graphs > instance graphs, heterogeneous mixed. Conclusion: no one-size-fits-all formulation.
- Caveats on that benchmark: **no GBDT or MLP baselines**; random split; Adult accuracies of 5.6–29% for a binary task are implausibly low, suggesting an evaluation/reporting problem.
- Open problems: inheriting tree-model strengths (irregular boundaries, robustness to irrelevant features), graph transformers, scalability, non-homogeneous structure learning, which features to use as nodes/edges/attributes, graph SSL, robustness (noisy edges, distribution shift, oversmoothing), interpretability, graph-enhanced foundation models.

**Relevance:**
- Low direct relevance: the term paper's data are aggregated count time series, not relational/tabular graphs. Useful only if spatial relations between municipalities were modelled (e.g. adjacency graph + GNN, as in spatio-temporal GRIN-type models).
- Supports the general point that DL architectures add complexity without guaranteed gains and that tree-model inductive biases remain hard to match.
- Weak quantitative evidence (no standard baselines, questionable numbers) — cite for taxonomy only.

---

## 11. Somvanshi, Das, Javed, Antariksa, Hossain (2026) — `3807777.txt`

**Citation:** Somvanshi, S., Das, S., Javed, S., Antariksa, G., & Hossain, A. (2026). A survey on tabular data: from tree-based methods to tabular deep learning. *ACM Computing Surveys* (accepted 1 Apr 2026). https://doi.org/10.1145/3807777

*Peer-reviewed, substantially revised version of #4 (same authors). Read: main text §1–10 and supplementary A.1–A.2. Skipped: reference list. Notes below focus on what differs from #4.*

**Problem:** Same scope as #4, but reframed: GBDTs are the default for tabular data; the survey asks *when* deep learning gives real gains, treating DL as complementary rather than a replacement.

**Data:** No new experiments. Adds aggregated tables from prior benchmarks (Grinsztajn et al., Shwartz-Ziv & Armon, Gorishniy et al., McElfresh et al.) and the same TabNet vs FT-Transformer random-search plot as #4, now identified as a large real-world crash dataset.

**Methods / new content vs #4:**
- New primer on tree-based methods (XGBoost regularised objective and second-order split gain; LightGBM histograms, leaf-wise growth, GOSS, EFB; CatBoost ordered target statistics and oblivious trees; NGBoost, AutoGluon).
- Clarifies that tabular rows/columns have no inherent order; token sequences (TabTransformer) or image grids (IGTD) are model-induced; timestamps give periodic features (hour/day/month) without making the table sequential.
- Size regimes: low-dim < 100 features, medium 100–1000, high > 1000.
- **Practical model-selection guide** (Table 1, Fig. 14 flowchart): small/medium (≤ 100k) → XGBoost/LightGBM/CatBoost, TabPFN/TabICL; large (> 100k) → FT-Transformer, CatBoost, Mitra, TabDPT; high-cardinality categoricals → CatBoost/TabTransformer; multimodal → TaBERT/TabLLM; transfer/few-shot → TabPFN/TransTab/TabICL; streaming/drift → SwitchTab/ReConTab (GBDTs need full retraining).
- Runtime/performance table (Table 2), e.g. Adult: XGBoost AUC 0.874 in 8–12 s vs FT-Transformer 0.870 in 10–12 min; Epsilon: LightGBM 0.901 vs FT-T 0.903 (2.5–3 h, 8–10 GB).
- Recommends standard benchmarking: task-aligned metrics (RMSE/MAE for regression), and reporting training time, memory and hyperparameter sensitivity.
- Adds 2025 models to the timeline: XTFormer, Mitra, TabICL, TabKAN, TabDPT, iLTM.

**Key results / claims:**
- GBDTs beat standard NNs on > 70% of datasets under 10k samples; win rate ~80–90% (< 10k), ~65–75% (10k–100k), ~50–60% (100k–1M) (Table 5, adapted from prior benchmarks).
- Trees train 10–100× faster, run on CPU, use less memory; DL gains mostly in high-dimensional/high-cardinality, large-scale, multimodal or transfer settings.
- MLP weaknesses: sensitive to uninformative features, rotation-invariant (cannot exploit axis-aligned structure), poor at irregular functions; reported 5–15% train–test gap on ~10k-sample datasets.
- TabNet ~26M parameters vs 0.1–2M for MLPs; typically below tuned GBDTs under 50k samples, 3–5× slower inference. NODE 2–7M parameters, 2–4× slower training than LightGBM.
- Limitation acknowledged again: no controlled cross-model benchmark of its own.

**Relevance:**
- Prefer this version over #4 for citation (peer-reviewed, more balanced). Good for the argument "GBDT = strong default; DL justified only in specific regimes", and for a model-selection rationale.
- For a small dataset (likely < 100k rows after aggregation), supports GBDT as main baseline and a tuned MLP as the DL comparison; recommends reporting runtime and memory next to RMSE/MAE.
- Caveats: many numbers are secondary aggregates (win rates, "+3–7% accuracy") and cannot be traced to one controlled experiment — cite the original benchmarks for exact figures. The guide lists TabPFN for up to 100k samples, but #6 gives TabPFN v2 a limit of about N < 10k. Its cross-validation advice (stratified k-fold) assumes i.i.d. data and does not apply to time series.

---
