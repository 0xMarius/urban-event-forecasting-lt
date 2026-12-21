Based on `docs/notes/lit-notes.md` (6 papers summarized there), here's the landscape of tabular-data methods described in your literature, organized by family:

## 1. Classical / tree-based
- **LR, SVM, decision trees, GBDT** (XGBoost, LightGBM, CatBoost, RF) — the long-standing default. Strengths: handle mixed categorical/numerical types natively, robust to noise/missingness/outliers/skew, cheap to train, interpretable, learn irregular/high-frequency/locally-constant functions well. Weaknesses: univariate splits, scalability of very deep trees, no native multimodal/online learning (papers #2, #3, #4, #6).
- Across every paper, **GBDT remains the strong, stable baseline** — "no significant differences among CatBoost/LightGBM/XGBoost" (#3), and the DL-vs-tree advantage *shrinks* as more datasets are added to a benchmark (#6).

## 2. Deep learning — plain/regularized MLPs
- Vanilla **MLP/ResNet**, **SNN**, **MLP-PLR** (periodic/piecewise-linear numerical embeddings), **RealMLP** — "well-tuned simple MLP/ResNet are competitive," and "regularisation cocktails" (Kadra et al., dropout/weight-decay/leaky-gates/ghost-batch-norm) can beat XGBoost (#3, #4, #6). Vanilla MLP alone is consistently the weak baseline though (#2, #3).

## 3. Attention / Transformer-based
- **TabNet, TabTransformer, FT-Transformer (FT-T), SAINT, NPT, AutoInt, ExcelFormer** — learn feature interactions via attention/feature tokenization. **TabNet is repeatedly flagged as unreliable** — beaten by XGBoost, slow, overfits small data, worst F1 on 19/28 datasets in one benchmark (#2, #3, #4). **FT-Transformer** is the more consistently reasonable attention-based choice, though it scales quadratically in feature count and degrades with high dimensionality/many classes (#3, #4).

## 4. Tree-mimic / hybrid neural-tree
- **NODE, GrowNet, DANets, DeepGBM, TabCaps** — differentiable trees or tree-NN hybrids. Generally underperform or add training/tuning cost without matching GBDT (#3, #4).

## 5. Neighborhood / retrieval-based
- **TabR, ModernNCA, DNNR, Hopular, Trompt** — learn from retrieved similar rows rather than global function approximation. **ModernNCA rivals ensembles** in the broadest benchmark (#3, #6).

## 6. Ensembles
- **TabM** (BatchEnsemble-style), **MNCA-ens**, seed bagging, PFN/LLM-boosted ensembles — among the few methods accounting for most "best result" wins across 300 datasets (#3, #6).

## 7. Foundation / pretrained ("zero-shot") models
- **TabPFN v1/v2, TabICL, TabForestPFN, HyperFast, MotherNet** — in-context-learning transformers pretrained on synthetic tabular tasks. **TabPFN v2/TabICL rank best overall in the largest benchmark**, narrowing but *not eliminating* the tree advantage (#3, #6); TabPFN v1 has strict size limits (N<1000, d<100), v2 relaxes them (N<10k, d<500).

## 8. Self-supervised / contrastive pretraining
- **SCARF** (with corruption strategies: Pass, Noise, Sample, CutMix, RFC, WCR), **VIME, SubTab, SEFS, STab** — pretrain on unlabeled tabular data. **SAINT (attention+contrastive) was the best method on "hard" datasets** in one benchmark, but attention methods run out of memory past ~100 features, favoring contrastive learning for high-dimensional data instead (#2).

## 9. Generative models (a side task, not forecasting)
- GAN-based (**medGAN, TableGAN, CTGAN**), VAE-based (**VAEM, TabSyn, GOGGLE**), diffusion-based (**TabDDPM, STaSy**) — synthetic tabular data generation (#5).

## 10. LLM-integrated
- **TabLLM, TransTab, CARTE, TP-BERTa, GReaT** — serialize rows as text/use language-model backbones, enabling transfer across differently-shaped tables (#5, #6).

## The recurring verdict across all 6 papers (directly relevant to this project)
**"No universal winner"** — which method wins depends on dataset heterogeneity (categorical/numerical mix, feature-to-sample ratio, entropy). GBDT is the default strong baseline to beat; a well-tuned MLP is a legitimate deep-learning counterpart; TabNet specifically should not be trusted as a default. And — the point most directly relevant to what you're actually doing in `bpc_forecast.py`/`nvsc_forecast.py`/etc. — **standard tabular benchmarks assume i.i.d. rows and use random/k-fold splits, but papers #3 and #6 explicitly call out that this breaks under temporal distribution shift**, and that time-ordered splits are necessary for forecasting tasks like yours. That's the literature-grounded justification for every one of your scripts' `time_split()` (chronological, never random) and for running the GBDT-vs-embedding-MLP ablation at all rather than assuming one architecture wins by default.