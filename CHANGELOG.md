# Changelog

All notable changes to FerroML are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [1.0.3] — 2026-12-26

### Fixed — confidence intervals on CV scores
- AutoML cross-validation score intervals now use the exact Student-t critical
  value for n-1 degrees of freedom at the requested confidence level. Before, only
  95% and 99% were handled (any other level silently got the 95% value) and more
  than 10 folds fell back to the normal approximation.
- Intervals are clipped to the metric's range. The README quick start on iris
  printed "95% CI: [0.9194, 1.0273]", an accuracy above 100%.

### Documentation
- READMEs: GPU acceleration is a Rust feature flag and is not in the PyPI wheels;
  the text-classification examples run as pasted; removed the Claude Code plugin
  section (its install command does not exist).


### Security — dependency upgrade
- polars 0.46 → 0.55, pyo3 0.24 → 0.29, numpy (Rust) 0.24 → 0.29, pyo3-polars
  0.21 → 0.28. Clears RUSTSEC-2026-0300 (skiplist use-after-free, via
  polars-compute), RUSTSEC-2026-0176/0177 (pyo3 out-of-bounds read / missing `Sync`
  bound) and RUSTSEC-2026-0049 (rustls-webpki); all four are removed from the
  `deny.toml` and CI audit ignore lists. Still ignored: quick-xml 0194/0195 (pinned
  by polars → object_store) and four unmaintained-crate notices.
- pyo3-polars no longer needs its `derive` feature; polars types come from the
  direct `polars` dependency.

### Added
- `ferroml.preprocessing.Binarizer` (the Rust transformer existed but was never
  bound to Python).
- `ferroml-python/tests/test_binding_completeness.py`: every Rust estimator must have
  a PyO3 wrapper, be registered, declare its module, and be re-exported from that
  module's `__all__`. `CalibratedClassifierCV` is the one documented exception.

### Fixed — bindings and toolchain
- Minimum supported Rust version is now stated truthfully: 1.95.0 (was 1.75.0).
  The CI "MSRV" job had been running latest stable, because `rust-toolchain.toml`
  overrode the toolchain it installed; it now runs `cargo +1.95.0`.
- 12 Python classes (all `ferroml.cv` splitters, `GridSearchCV`, `RandomSearchCV`,
  `Study`, `Normalizer`) reported `__module__ == "builtins"`; they now report their
  real module.

## [1.0.2] — 2026-10-25

### Fixed — Random forest feature sampling
- Decision trees with `max_features` set (every `RandomForest*` model, and any tree
  given `max_features`) drew one feature subset per tree and reused it at every
  split, so a tree never looked at more than `max_features` columns. Each split now
  draws a fresh subset, seeded from `random_state` and the node, so fits stay
  reproducible. Measured on the 1.0.1 wheel, 20 features, 5 seeds, matched settings
  (`max_features="sqrt"`): FerroML R² 0.42 vs sklearn 0.79 before this fix.
- Python `RandomForestRegressor` / `RandomForestClassifier`: `max_features="none"` /
  `"all"` used to fall back to n/3 (regressor) or sqrt (classifier). They now mean
  every feature.

### Changed
- Python `RandomForestRegressor` default `max_features` is now `"all"`, matching
  sklearn's regressor default (was `"sqrt"`). Pass `max_features="sqrt"` for the old
  behaviour. Fitted results for a given seed differ from earlier releases.

### Added — Intelligent AutoML selection (P3)
- `AutoMLResult::statistically_best_model()` — selects the simplest model that is
  not statistically distinguishable from the leaderboard top-1 (corrected pairwise
  tests, complexity class, training-time tie-break) and returns a `SelectionRationale`
  with the evidence: scores ± std, 95% CI, corrected p-value vs top-1, complexity
  classes, correction method, and a human-readable explanation
- `AutoMLResult::render_benchmark_report(ReportFormat)` — honest benchmark report as
  Markdown or JSON (`schema_version: 1`): leaderboard (top-10 in Markdown, stated cap),
  pairwise significance matrix, and explicit "statistically indistinguishable"
  conclusions when that is the truth
- `ModelCardGenerator::from_automl_result()` + `model_card_for_algorithm()` — Markdown
  model card for the selected model merging static algorithm metadata with run evidence
  (CV protocol, score ± std, CI, training time, selection rationale)
- `AlgorithmType::complexity()` lookup and ordered `AlgorithmComplexity` (`Low < Medium < High`)
- Python bindings: `result.statistically_best_model()`, `result.benchmark_report(format=...)`,
  `result.model_card()`, and `ferroml.automl.SelectionRationale`
- README "Intelligent Model Selection" section with real run output

### Docs
- Re-ran the cross-library benchmark on 1.0.2 (`docs/cross-library-benchmark.md`,
  median of three runs). RandomForest now scores the same as sklearn and fits
  2.4-2.8x faster at 10K × 20. README performance tables updated from this run.

## [1.0.1] — 2026-03-31

### Docs
- README: Claude Code plugin section; license badge points to PyPI.

## [1.0.0] — 2026-03-31

### Performance — Plan Y: SVC + HistGBT + SAG/SAGA
- SVC: slab-based LRU kernel cache with WSS3 selection (6.8x→0.44x vs sklearn)
- HistGBT: AoS histogram layout for cache-friendly access (15x→2x)
- SAG/SAGA solver for LogisticRegression with scalar gradient trick (2.5x faster)
- Auto solver selection: SAG for very large datasets, IRLS/L-BFGS otherwise

### Performance — Plan Z: faer SVD + Linear Algebra Overhaul
- Replace nalgebra Jacobi SVD with faer divide-and-conquer SVD (10-13x faster)
- PCA: covariance eigendecomposition solver for tall-and-thin data (13.8x→1.2x)
- OLS: Cholesky normal equations when n >> d (3.3x→1.1x)
- Ridge: faer-backed Cholesky replacing hand-rolled solver (3.8x→2.0x)
- LinearSVC: active set shrinking + ndarray zero-copy (9.6x→1.1x)
- KMeans Elkan: zero-copy ndarray access, flat bounds array (3.2x→1.9x)
- SVC RBF: lower FULL_MATRIX_THRESHOLD for better cache behavior (6.8x→0.44x, 2.3x FASTER than sklearn)
- Added symmetric_eigh() and thin_svd() to unified linalg module

### Bug Fixes
- Fix 6 pre-existing Python test failures (TemperatureScaling, IncrementalPCA)
- Fix SVC RBF kernel WSS3 j-selection convergence bug
- Add pseudoinverse fallback in FactorAnalysis matrix inversion

## [0.3.1] - 2026-03-16

### Fixed

- SVC RBF kernel convergence bug: WSS3 second-order j-selection caused wrong convergence on ill-conditioned kernel matrices. Replaced with robust Platt first-order heuristic (max |Ei-Ej|)
- Disabled SMO shrinking for small datasets (< 500 samples) to prevent premature convergence
- RidgeCV predict NaN: `with_defaults()` computed `ln(-4.0)` instead of using `1e-4` (Plan V)
- ONNX RandomForestClassifier roundtrip: argmax tie-breaking now uses first-wins to match sklearn/ONNX (Plan V)

### Added

- `cross_validate()` in `model_selection` with timing info
- `train_test_split`, `roc_curve`, `precision_recall_curve` in Python API
- `KFold`, `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit` CV splitters
- `Normalizer` preprocessor
- TestPyPI publishing target in CI workflow
- `py.typed` marker (PEP 561)
- `gaussian_process` module in Python `__init__.py` exports
- 200+ cross-library correctness tests (vs sklearn, scipy, xgboost, lightgbm, statsmodels, linfa)
- Statistical verification tests (116 model tests + 35 vs statsmodels/scipy)

### Changed

- README updated to v0.3.1 with benchmark table, accurate test counts (5,650+)
- PyPI README rewritten with benchmarks, full model listing, usage examples

## [0.3.0] - 2026-03-15

### Added

#### Plan U — sklearn API Parity (2026-03-15)

- `score(X, y)` on 55+ models: R² for regressors, accuracy for classifiers, negative inertia for KMeans
- `partial_fit` on 10 models: SGDClassifier, SGDRegressor, GaussianNB, MultinomialNB, BernoulliNB, CategoricalNB, Perceptron, PassiveAggressiveClassifier, IncrementalPCA
- `decision_function` on 13 classifiers: LogReg, SVC, LinearSVC, SGDClassifier, RidgeClassifier, Perceptron, PassiveAggressiveClassifier, DecisionTreeClassifier, RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, AdaBoostClassifier
- `IncrementalModel` trait implementation for Perceptron and PassiveAggressiveClassifier
- 69 new Python tests (test_score_all_models, test_partial_fit, test_decision_function)

#### Plan T — Performance Optimization & Feature Parity (2026-03-14)

- Feature parity scorecard (auto-generated comparison vs sklearn/statsmodels/xgboost/lightgbm)
- warm_start expansion from 7 to 13 models
- feature_importances_ for linear models

### Performance

- HistGradientBoosting optimized (reduced gap vs sklearn)
- KMeans optimized
- LogisticRegression optimized

#### Plan S — Sparse/Approximate GP, Text Pipeline, Voting & Stacking (2026-03-12 — 2026-03-13)

- SparseGPRegressor: FITC and VFE sparse approximations with O(nm^2) complexity
- SparseGPClassifier: sparse GP binary classification via Laplace approximation
- SVGPRegressor: stochastic variational GP with mini-batch training and natural gradients
- Inducing point selection: KMeans, GreedyVariance, RandomSubset strategies
- Sparse GP performance benchmarks (Criterion + Python benchmark script)
- 88 Rust + Python tests for sparse GP models

#### Plan S — Voting & Stacking Ensemble Python Bindings (2026-03-12)

- VotingClassifier Python bindings (hard/soft voting, weighted, 10 classifier types)
- VotingRegressor Python bindings (weighted averaging, 10 regressor types)
- StackingClassifier Python bindings (CV-based meta-features, passthrough, custom meta-learner)
- StackingRegressor Python bindings (CV-based stacking, passthrough, custom meta-learner)
- String-based estimator dispatch for multi-estimator ensembles
- 71+ new Python tests including sklearn correctness comparisons
- FerroML vs scikit-learn benchmark comparison documentation

## [0.2.0] - 2026-03-11

### Added

#### Plan R — Feature Completion & v0.2.0 Release (2026-03-11)

- CountVectorizer with TextTransformer trait, n-gram support (unigrams through trigrams), min_df/max_df filtering
- Python sparse round-trip: scipy.sparse <-> CsrMatrix without densification
- GaussianProcessRegressor + GaussianProcessClassifier with RBF, Matern, Constant, White kernels
- MultiOutputRegressor + MultiOutputClassifier wrappers
- 84 new Rust tests + 64 new Python tests

#### Plan Q — GPU Shader Expansion & Native Sparse (2026-03-10)

- 8 new WGSL shaders (relu, sigmoid, softmax, row_reduce, bias_add, relu_grad, sigmoid_grad, elementwise_mul)
- GpuBackend trait expanded to 12 methods
- GPU integration in DBSCAN, HDBSCAN, t-SNE, GradientBoosting (`with_gpu()` builder, CPU fallback)
- MLP full forward/backward on GPU (activation shaders, gradient shaders)
- GpuDispatcher auto CPU/GPU dispatch with GpuDispatchPolicy (Always/Auto/Never)
- SparseModel trait updated for CsrMatrix, implemented for 12 models (KNN, KNNRegressor, NearestCentroid, DBSCAN, GaussianNB, MultinomialNB, BernoulliNB, CategoricalNB, LinearSVC, LinearSVR, LogisticRegression, Ridge)
- TfidfTransformer + sparse StandardScaler/MaxAbsScaler/Normalizer
- ~188 GPU tests, ~55 sparse model tests

#### Plan P — SVM Polish (2026-03-09)

- Public `decision_function()` on SVC, SVR, LinearSVC, LinearSVR (Rust + Python)
- Loss parameter exposed on PyLinearSVC/PyLinearSVR
- Custom class weights via dict on PySVC/PyLinearSVC
- Dedicated Rust SVM test module (37 tests)
- SVR docstring fixed

#### Plans M-O: Validation & Optimization (2026-03-08 — 2026-03-09)

**Plan M — Real-World Validation (2026-03-08):**
- 279 side-by-side comparison tests against sklearn on real datasets (iris, wine, breast_cancer, diabetes)
- Performance benchmarks: fit/predict time comparison across 15 models at 4 dataset sizes
- Edge case testing: high dimensionality, class imbalance, near-constant features, multicollinearity
- Zero bugs found during validation

**Plan N — Performance Optimization (2026-03-08):**
- DBSCAN 2.4x faster, KNN 1.75x faster, DecisionTree 1.5x faster
- RandomForest predict 1.92x faster, GradientBoosting fit 1.46x faster
- Barnes-Hut t-SNE: O(N log N) via VP-tree + QuadTree (was O(N²))
- Memory allocation reduction in HistGB predict, gradient buffers, KMeans
- Parallel predict for GradientBoosting and KNN via rayon
- SVM incremental error update optimization
- Benchmark CI workflow with regression detection script
- SIMD batch distance computation

**Plan O — System Validation + Features (2026-03-09):**
- CategoricalNB: Categorical Naive Bayes (~450 lines, 25 Rust + 13 Python tests) — completes NB family 4/4
- HDBSCAN: Hierarchical density-based clustering (~780 lines, 33 Rust + 12 Python tests, VP-tree k-NN, Prim's MST, condensed tree, excess-of-mass extraction)
- 20 AutoML Rust system tests (end-to-end pipeline validation)
- 17 AutoML Python system tests
- LogReg/Quantile X'WX triple loop replaced with ndarray .dot() (BLAS-backed GEMM, ~2-3x speedup)
- faer-backend enabled by default with faer Cholesky dispatch
- CategoricalNB wired into AutoML classification portfolio

#### Plans F-L: v0.1.0 Completion (2026-03-02 — 2026-03-08)

**Plan F — CI Fixes & Tests (2026-03-02):**
- Fixed Python virtualenv detection in CI (`maturin develop` failures across 9 jobs)
- Fixed Rust linker OOM / disk exhaustion on CI runners
- Updated `bytes` crate to fix RUSTSEC-2026-0007 security advisory
- Fixed `cargo deny check advisories` and license compliance jobs
- Fixed GitHub Pages docs deployment step
- Added 120 Python tests for BaggingRegressor and RFE

**Plan G — Python Bindings for 14 Models + CI Hardening (2026-03-07):**
- Naive Bayes bindings: GaussianNB, MultinomialNB, BernoulliNB (30 Python tests)
- Regularized CV bindings: RidgeCV, LassoCV, ElasticNetCV, RidgeClassifier (36 Python tests)
- Specialized model bindings: RobustRegression, QuantileRegression, Perceptron, NearestCentroid (27 Python tests)
- LinearSVC, LinearSVR, TemperatureScalingCalibrator bindings (22 Python tests)
- CI hardening: strict clippy (`-D warnings`), removed `|| true` patterns, strict pytest
- README synced with actual Python exports

**Plan H — Gaussian Mixture Models (2026-03-07):**
- `GaussianMixture` implementing `ClusteringModel` trait with full EM algorithm
- 4 covariance types: Full, Tied, Diagonal, Spherical
- BIC/AIC for model selection, `predict_proba()` for soft clustering, `sample()` for generation
- Cholesky decomposition and triangular solvers added to `linalg.rs`
- 29 Rust tests + 30 Python tests

**Plan I — Anomaly Detection (2026-03-07):**
- `IsolationForest` with random isolation trees, anomaly scoring, contamination threshold
- `LocalOutlierFactor` with k-nearest neighbor density estimation
- New `OutlierDetector` trait for shared anomaly detection interface
- Python bindings for both models + anomaly module
- 58 Rust tests + 30 Python tests

**Plan J — t-SNE (2026-03-07):**
- `TSNE` implementing `Transformer` trait for nonlinear dimensionality reduction
- Exact O(N^2) algorithm with gradient descent and momentum
- 3 distance metrics (Euclidean, Manhattan, Cosine), PCA/random initialization
- Configurable perplexity, learning rate, early exaggeration
- 28 Rust tests + 19 Python tests

**Plan K — QDA + IsotonicRegression (2026-03-07):**
- `QuadraticDiscriminantAnalysis` with per-class covariance matrices, regularization
- `IsotonicRegression` wrapping PAVA algorithm (generalized beyond [0,1] clipping)
- Python bindings + tests for both
- 43 Rust tests + 24 Python tests

**Plan L — Testing Phases 23-28 (2026-03-08):**
- 6 new test modules: multioutput, cv_advanced, ensemble_advanced, categorical, incremental, metrics_custom
- 218 Rust tests covering multi-output prediction, advanced CV (learning_curve, validation_curve), ensemble stacking, categorical features (HistGradientBoosting, ColumnTransformer), warm start / incremental learning, custom metrics

**Final Completion (2026-03-08):**
- Phases 29-32: Fairness testing, drift detection, regression baselines, mutation testing
- GPU backend tests (67 tests) for wgpu acceleration
- Kernel SVM Python bindings (SVC/SVR)
- Code deduplication: shared math/helper modules, deduplicated PyO3 bindings
- `cargo fmt --all` and clippy clean across all new files

### Fixed

- RidgeCV NaN panic: `partial_cmp().unwrap()` on NaN cv_scores (Plan G)
- Class extraction epsilon bug in model deduplication (post-Plan L)

#### Plans A-E: Hardening & Correctness (2026-03-01)

**Plan A — Clustering Hardening:**
- 102 correctness tests for KMeans, DBSCAN, AgglomerativeClustering
- Tests cover all linkage methods (Ward, complete, average, single), clustering metrics (silhouette, ARI, NMI, CH, DB, Hopkins, Dunn), edge cases, and diagnostics

**Plan B — Neural Network Hardening:**
- 49 correctness tests for MLPClassifier, MLPRegressor
- Tests cover training convergence, activation functions, multi-class/multi-output, diagnostics, and edge cases

**Plan C — Performance Benchmarks:**
- 15 new Criterion benchmark functions (86+ total)
- Added benchmarks for RidgeCV, LassoCV, ElasticNetCV, RobustRegression, QuantileRegression, PassiveAggressive, RidgeClassifier, CalibratedClassifierCV, LDA, FactorAnalysis, and 5 scaling benchmarks
- Created `baseline.json` for regression detection

**Plan D — Python Bindings Completion:**
- Decomposition module: PCA, IncrementalPCA, TruncatedSVD, LDA, FactorAnalysis
- Ensemble module: ExtraTrees, AdaBoost, SGD, PassiveAggressive
- Explainability module: TreeSHAP, permutation importance (10 model types), PDP, 2D PDP, ICE, H-statistic
- Preprocessing additions: SelectFromModel, SMOTE, ADASYN, RandomUnderSampler, RandomOverSampler
- AgglomerativeClustering bindings
- Overall Python binding coverage: 35% → 85%

**Plan E — Preprocessing Correctness Tests:**
- 101 correctness tests covering all transformers, scalers, encoders, imputers, and resamplers

### Fixed

#### Plans A-B: Bug Fixes (2026-03-01)

**Clustering (3 bugs):**
- Ward linkage Lance-Williams formula: was squaring already-squared distances (d^4 → d^2)
- Empty cluster handling: now re-initializes to random data point instead of keeping stale center
- KMeans predict() validation: now returns ShapeMismatch error instead of panicking

**Neural Networks (7 bugs):**
- Double gradient application: output layer was applying activation derivative on top of loss gradient
- Softmax derivative: was returning sigmoid derivative — now bypassed for output layer
- Multi-output MSE: now divides by n_samples × n_outputs (was missing n_outputs)
- Cross-entropy clipping: now only clips for log(), gradient uses unclipped predictions
- ELU derivative boundary: changed `>` to `>=` at x=0
- RNG reseeding: MLP now has persistent RNG field instead of recreating every forward pass
- Empty input validation: added n_samples==0 checks in fit/predict

#### Plan 6: Advanced Features (2026-02-11)
- Bootstrap BCa confidence intervals — bias-corrected and accelerated CIs via jackknife acceleration (`compute_bca()`)
- Probit activation — standard normal CDF transform for inference operators (`PostTransform::Probit`)
- SaveOptions/LoadOptions API — configurable serialization with metadata toggle, progress callbacks, version compatibility
- Streaming serialization — chunked bincode format with `StreamingWriter`/`StreamingReader`, CRC32 integrity verification

#### Plan 4: Neural Networks (2026-02-10)
- MLPClassifier — multi-layer perceptron for classification with softmax output, early stopping, training diagnostics
- MLPRegressor — multi-layer perceptron for regression with target normalization
- 7 activation functions: ReLU, Sigmoid, Tanh, Softmax, LeakyReLU, ELU, Linear
- Optimizers: SGD with momentum, Adam with bias correction
- Learning rate schedules: Constant, InverseScaling, Adaptive
- Training diagnostics: convergence detection, gradient statistics, dead neuron detection
- Uncertainty estimation: MC Dropout, confidence intervals, calibration analysis (ECE, MCE)
- Python bindings: `PyMLPClassifier`, `PyMLPRegressor`

#### Plan 3: Clustering (2026-02-09)
- KMeans — k-means++ initialization, silhouette score, Davies-Bouldin index, inertia, Calinski-Harabasz index
- DBSCAN — eps-neighborhood density clustering with core point detection
- Clustering metrics: inertia, silhouette, Davies-Bouldin, Calinski-Harabasz
- Clustering diagnostics: cluster size distribution, separation metrics, stability analysis
- Python bindings: `PyKMeans`, `PyDBSCAN`, 7 metric functions

#### Plan 2: Doctest Fixes (2026-02-09)
- Enabled 19 module-level doctests with proper test data
- Doctests: 82 passing, 0 failing

#### Plan 1: Sklearn Accuracy Testing (2026-02-09)
- Added KNN Python bindings (`KNeighborsClassifier`, `KNeighborsRegressor`)
- Accuracy validation: LinearRegression, DecisionTree, RandomForest match sklearn within tolerances

### Changed

#### Plan 5: Code Quality (2026-02-11)
- Removed unused `portfolio` and `study` fields from AutoML
- Removed unused tree functions (`gini_impurity`, `entropy`, `build_tree`, `find_best_split`)
- Removed unused linear model functions (`breusch_pagan_test`, `chi_squared_cdf`, gamma functions)
- Removed `gpu = []` feature flag
- Reduced `#[allow(dead_code)]` from 18 to 1 (only `KernelDensityEstimator` justified)

### Fixed

#### Bug Audit & Quality Hardening (2026-02-06 — 2026-02-08)

**Critical fixes:**
- LogisticRegression.predict_proba — returned shape `(n, 1)` instead of `(n, 2)`
- RandomForestClassifier OOB — out-of-bounds array access when bootstrap misses classes
- LinearRegression — `z_inv_normal` variable shadowing, VIF formula error, coefficient sign bug
- DecisionTreeRegressor MAE — used mean instead of median for leaf values
- SVM SMO — incorrect bounds calculation with class weights
- Pipeline — cache key used original input (defeating caching), `fit_transform` computed twice
- StackingClassifier — ignored user's `final_estimator`
- StandardScaler — used sample variance (n-1) instead of population variance (n)

**Algorithm rewrites:**
- TreeSHAP — complete rewrite using Lundberg's Algorithm 2 (2018)
- TPE sampler — true l(x)/g(x) density ratio with KDE and Laplace-smoothed categoricals
- LDA eigenvalue solver — symmetric Cholesky + SVD fallback
- Incomplete beta function — Lentz's continued fraction algorithm

**Precision improvements:**
- Applied `mul_add()` optimization (287 clippy suboptimal_flops warnings eliminated)
- Eliminated ~163 `unwrap`/`expect`/`panic` calls in library code
- Added CRC32 integrity checksums on all bincode serialization paths
- Added `SemanticVersion` type with proper Ord implementation
- Added Fisher z-transform r=+/-1 guard, log-scale bounds, Box-Muller clamp

### Removed
- Dead code: unused tree, linear, HPO, ensemble, and serialization functions (Plan 5)
- `gpu = []` feature flag (Plan 5)
- Redundant `beta()` functions replaced by Lentz's algorithm

## [0.1.0] - 2026-01

### Added
- Initial release with 37+ ML algorithms
- **Linear models**: LinearRegression, LogisticRegression, Ridge, Lasso, ElasticNet, QuantileRegression, RobustRegression
- **Tree-based models**: DecisionTree, RandomForest, GradientBoosting, HistGradientBoosting (classifiers and regressors)
- **Distance-based**: KNeighborsClassifier, KNeighborsRegressor
- **SVM**: SVC, SVR, LinearSVC, LinearSVR
- **Bayesian**: GaussianNB, MultinomialNB, BernoulliNB
- **Preprocessing**: 23+ transformers (scalers, encoders, imputers, feature selection, SMOTE variants)
- **Explainability**: TreeSHAP, KernelSHAP, PDP, ICE, permutation importance, H-statistic
- **HPO**: TPE, Hyperband, ASHA, BOHB, Bayesian optimization, grid/random search
- **AutoML**: Automated model selection with statistical model comparison
- **Statistics**: Hypothesis testing, confidence intervals, effect sizes, multiple testing correction, bootstrap
- **Pipeline**: DAG-based execution with caching and parallelization
- **Cross-validation**: K-Fold, Stratified, GroupK-Fold, TimeSeriesSplit, Nested CV
- **Metrics**: Classification (ROC-AUC, F1, MCC, PR-AUC) and regression (R², RMSE, MAE)
- **ONNX export**: Model serialization to ONNX format
- **Python bindings**: PyO3-based with NumPy/Polars integration
- **Datasets**: Iris, Diabetes, Wine, synthetic generators
- **Performance**: SIMD acceleration, Rayon parallelism, sparse matrix support
