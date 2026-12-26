# FerroML

[![CI](https://github.com/robertlupo1997/ferroml/actions/workflows/ci.yml/badge.svg)](https://github.com/robertlupo1997/ferroml/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/ferroml.svg)](https://pypi.org/project/ferroml/)
[![PyPI](https://img.shields.io/pypi/v/ferroml.svg)](https://pypi.org/project/ferroml/)
[![Tests](https://img.shields.io/badge/tests-8%2C196%20passing-brightgreen)](docs/test-runs/SUMMARY.md)

**Statistically rigorous AutoML in Rust with Python bindings.**

> **Status: v1.0.3**, on PyPI (`pip install ferroml`). 1.0.2 added [Intelligent Model Selection](#intelligent-model-selection); 1.0.3 fixes the confidence intervals on cross-validation scores (see the [changelog](CHANGELOG.md)). The Rust crate is not on crates.io; use the git dependency below.
>
> 55+ ML algorithms, 8,196 tests passing at v1.0.2 (5,225 Rust + 2,971 Python, [recorded run](docs/test-runs/SUMMARY.md)), optional GPU acceleration for Rust builds, native sparse support, sklearn-compatible API (`score`, `partial_fit`, `decision_function`), validated against sklearn/scipy/xgboost/lightgbm/statsmodels/linfa with 489+ cross-library correctness tests and 5-layer correctness verification (Reference-Match, Textbook, Property/Invariant, Adversarial, Frankenstein). See [Project Status](#project-status) for details.

FerroML is a high-performance machine learning library that prioritizes statistical rigor over black-box automation. Unlike traditional AutoML tools that hide statistical assumptions, FerroML makes them explicit and testable.

## Key Features

- **Statistical Rigor First** — Confidence intervals on CV scores, prediction intervals on the models that support them (linear, regularized, robust, quantile, KNN, SVM, naive Bayes), hypothesis testing for model comparison, multiple testing correction (Bonferroni, Holm, Benjamini-Hochberg)
- **Transparent Assumptions** — All statistical assumptions are documented and tested. No hidden magic.
- **Reproducible Results** — Explicit randomness control via seeds; RandomForest and ExtraTrees also need `n_jobs=1` to be deterministic (see [Known Limitations](#known-limitations))
- **High Performance** — Written in Rust with SIMD acceleration, parallel processing via Rayon, and native sparse matrix support. Rust builds can also turn on GPU acceleration via wgpu (the `gpu` feature); the PyPI wheels are built without it
- **Python Bindings** — Seamless NumPy/Polars integration via PyO3

## Installation

### Python (3.10+)

```bash
pip install ferroml
```

Pre-built wheels cover Linux (x86_64, aarch64), macOS (Intel, Apple Silicon) and Windows (x86_64). CI tests Python 3.10–3.12; the Python examples below were also run against a 1.0.2 build on 3.13.

To build from source instead (needs a Rust toolchain):

```bash
git clone https://github.com/robertlupo1997/ferroml && cd ferroml
python -m venv .venv && source .venv/bin/activate
pip install maturin
maturin develop --release -m ferroml-python/Cargo.toml
```

### Rust

`ferroml-core` is not published on crates.io. Use a git dependency:

```toml
[dependencies]
ferroml-core = { git = "https://github.com/robertlupo1997/ferroml" }
```

## Quick Start

### Rust

```rust
use ferroml_core::{AutoML, AutoMLConfig, Metric, Task};
use ferroml_core::datasets::load_iris;

fn main() -> ferroml_core::Result<()> {
    // Load dataset
    let (dataset, _info) = load_iris();
    let (train, _test) = dataset.train_test_split(0.2, true, Some(42))?;
    let (x, y) = train.into_arrays();

    // Configure AutoML with statistical controls
    let config = AutoMLConfig {
        task: Task::Classification,
        metric: Metric::Accuracy,
        time_budget_seconds: 60,
        cv_folds: 5,
        statistical_tests: true,
        confidence_level: 0.95,
        seed: Some(42),
        ..Default::default()
    };

    // Run AutoML
    let automl = AutoML::new(config);
    let result = automl.fit(&x, &y)?;

    // Results include confidence intervals and statistical tests
    if let Some(best) = result.best_model() {
        println!("Best: {:?}", best.algorithm);
        println!("Score: {:.4} ± {:.4}", best.cv_score, best.cv_std);
        println!("95% CI: [{:.4}, {:.4}]", best.ci_lower, best.ci_upper);
    }

    Ok(())
}
```

### Python

```python
import ferroml as fml

# Load data
dataset, info = fml.datasets.load_iris()
X, y = dataset.x, dataset.y

# Create and fit a model
config = fml.automl.AutoMLConfig(
    task="classification",
    metric="accuracy",
    time_budget_seconds=60,
)
automl = fml.automl.AutoML(config)
result = automl.fit(X, y)

# Results with statistical guarantees
best = result.best_model()
print(f"Best: {best.algorithm}")
print(f"Score: {best.cv_score:.4f} ± {best.cv_std:.4f}")
print(f"95% CI: [{best.ci_lower:.4f}, {best.ci_upper:.4f}]")

# For statistically-grounded selection see "Intelligent Model Selection" below
```

### Text Classification Pipeline (Python)

```python
import numpy as np
from ferroml.preprocessing import CountVectorizer, TfidfTransformer
from ferroml.naive_bayes import MultinomialNB

documents = ["cheap pills buy now", "meeting moved to friday",
             "buy cheap watches now", "lunch on friday?"]
y = np.array([1.0, 0.0, 1.0, 0.0])  # 1 = spam

cv = CountVectorizer()
X_counts = cv.fit_transform(documents)
tfidf = TfidfTransformer()
X_tfidf = tfidf.fit_transform(X_counts)
clf = MultinomialNB()
clf.fit(X_tfidf, y)
print(clf.predict(tfidf.transform(cv.transform(["buy now"]))))
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    FerroML Architecture                      │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │   stats     │  │   models    │  │    hpo      │        │
│  │             │  │             │  │             │        │
│  │ Hypothesis  │  │ Linear      │  │ Bayesian    │        │
│  │ Tests       │  │ Tree-based  │  │ Optim       │        │
│  │ Confidence  │  │ Ensemble    │  │ Hyperband   │        │
│  │ Intervals   │  │ Boosting    │  │ ASHA        │        │
│  └─────────────┘  └─────────────┘  └─────────────┘        │
│         │                │                │                │
│         └────────────────┼────────────────┘                │
│                          ▼                                 │
│  ┌─────────────────────────────────────────────────┐      │
│  │              preprocessing                       │      │
│  │  Imputation, Encoding, Scaling, Selection       │      │
│  └─────────────────────────────────────────────────┘      │
│                          │                                 │
│                          ▼                                 │
│  ┌─────────────────────────────────────────────────┐      │
│  │                 pipeline                         │      │
│  │  DAG execution, Caching, Parallelization        │      │
│  └─────────────────────────────────────────────────┘      │
│                          │                                 │
│                          ▼                                 │
│  ┌─────────────────────────────────────────────────┐      │
│  │                    cv                            │      │
│  │  K-Fold, Stratified, TimeSeries, Nested         │      │
│  └─────────────────────────────────────────────────┘      │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## Modules

| Module | Description |
|--------|-------------|
| `stats` | Hypothesis testing, confidence intervals, effect sizes, multiple testing correction |
| `models` | Linear, logistic, ridge, lasso, elastic net, decision trees, random forests, gradient boosting, SVM (kernel + linear), KNN, naive bayes (Gaussian/Multinomial/Bernoulli/Categorical), extra trees, AdaBoost, SGD, QDA, isotonic regression, isolation forest, LOF, Gaussian processes |
| `ensemble` | Bagging, stacking, voting classifiers with diversity-weighted selection |
| `hpo` | Bayesian optimization, Hyperband, ASHA, random/grid search |
| `preprocessing` | Imputation, one-hot/target encoding, standard/robust scaling, feature selection, SMOTE/ADASYN resampling, CountVectorizer, TfidfTransformer |
| `clustering` | KMeans (k-means++), DBSCAN, HDBSCAN, AgglomerativeClustering (Ward/complete/average/single), GaussianMixture (EM, 4 covariance types) |
| `neural` | MLPClassifier, MLPRegressor with training diagnostics, MC Dropout uncertainty |
| `decomposition` | PCA, IncrementalPCA, TruncatedSVD, LDA, FactorAnalysis, t-SNE |
| `pipeline` | DAG-based pipeline execution with caching and parallel processing |
| `cv` | K-Fold, Stratified K-Fold, Group K-Fold, Time Series Split, Nested CV |
| `automl` | Automated model selection with statistical model comparison |
| `explainability` | Permutation importance, SHAP values, partial dependence |
| `metrics` | Classification (ROC-AUC, F1, MCC) and regression (R², RMSE, MAE) metrics |
| `onnx` | Export trained models to ONNX format for deployment |
| `datasets` | Built-in datasets (Iris, Diabetes, etc.) for testing and examples |

## Statistical Features

FerroML distinguishes itself through rigorous statistical methodology:

- **Corrected Resampled t-test** (Nadeau-Bengio) for comparing cross-validated models
- **Multiple Testing Correction** — Bonferroni, Holm-Bonferroni, Benjamini-Hochberg FDR
- **Confidence Intervals** on all CV scores and predictions
- **Assumption Testing** — Normality, homoscedasticity, independence checks
- **Effect Size Reporting** — Cohen's d, confidence intervals for differences

## Intelligent Model Selection

Most AutoML returns the leaderboard top-1 and calls it a day. FerroML computes
corrected resampled t-tests (Nadeau-Bengio) between top models, applies
multiple-testing correction, and then selects **the simplest model that is not
statistically distinguishable from the best** — and shows you the evidence:

```python
from ferroml.automl import AutoML, AutoMLConfig

config = AutoMLConfig(task="classification", metric="accuracy",
                      time_budget_seconds=15, statistical_tests=True, seed=42)
result = AutoML(config).fit(X, y)

entry, rationale = result.statistically_best_model()
print(rationale.explanation)

print(result.benchmark_report())                  # honest Markdown benchmark report
report = result.benchmark_report(format="json")   # machine-readable, schema_version 1
card = result.model_card()                        # Markdown model card for the selected model
```

Real (excerpted) output from the run above — 420 trials on a 250 × 8 synthetic
classification dataset:

```text
Multiple Linear SVC configurations are statistically indistinguishable at the
top of the leaderboard (corrected p = 1.0000 vs the top-ranked one); the
fastest-training configuration was selected.

# AutoML Benchmark Report

- **Task:** Classification · **Metric:** accuracy (higher is better) · **CV folds:** 5
- **Dataset:** 250 samples × 8 features

| Rank | Model      | CV mean | Std    | 95% CI           | Train time (s) |
|------|------------|---------|--------|------------------|----------------|
| 1    | Linear SVC | 0.7720  | 0.0390 | [0.7236, 0.8204] | 0.01           |
| 2    | Linear SVC | 0.7720  | 0.0390 | [0.7236, 0.8204] | 0.01           |
…and 410 more trials not shown (the JSON report contains the full leaderboard).

**Conclusion:** no statistically significant difference was found between the
top-ranked model and 9 competitor(s); these models are statistically
indistinguishable on this dataset.
```

The report says "statistically indistinguishable" out loud when that is the
truth — absence of significance is a result, not an embarrassment. When a
simpler model class is within statistical reach of a more complex top scorer,
the simpler model wins the selection; when the evidence says the complex model
really is better, no downgrade happens.

## Examples

Run the included examples:

```bash
cargo run --example automl
cargo run --example linear_regression
cargo run --example classification
cargo run --example gradient_boosting
cargo run --example pipeline
```

## Feature Flags

```toml
[dependencies]
ferroml-core = { git = "https://github.com/robertlupo1997/ferroml", features = ["simd", "sparse", "onnx"] }
```

| Feature | Description |
|---------|-------------|
| `parallel` | Parallel processing (enabled by default) |
| `simd` | SIMD acceleration for distance calculations |
| `sparse` | Native sparse matrix operations |
| `onnx` | ONNX model export (enabled by default) |
| `faer-backend` | BLAS-backed linear algebra via faer (enabled by default) |
| `gpu` | GPU acceleration via wgpu (GEMM, distance matrix) |

## Documentation

- **Rust API**: Generated by `cargo doc` — see [API docs](https://robertlupo1997.github.io/ferroml/ferroml_core/index.html)
- **Python API**: Generated by pdoc — see [Python docs](https://robertlupo1997.github.io/ferroml/python/ferroml.html)

## Performance

### Benchmarks vs scikit-learn

Fit time relative to sklearn, from the cross-library benchmark re-run for 1.0.2 on 2026-10-25 (10K samples × 20 features, SVC on 5K; median of three runs on a 4-core Linux VM; lower is faster). Raw numbers, including predict times and scores: [docs/cross-library-benchmark.md](docs/cross-library-benchmark.md).

| Model | vs sklearn | Status |
|-------|-----------|--------|
| StandardScaler | **0.26x** | **3.8x faster** |
| GaussianNB | **0.32x** | **3.1x faster** |
| RandomForest | **0.36-0.41x** | **2.4-2.8x faster**, same score |
| DecisionTree | 0.58-0.81x | Faster |
| GradientBoosting | 0.65-0.69x | Faster |
| KMeans | 0.73x | ~1.4x faster (noisy at ~20 ms) |
| LinearRegression / Ridge | 1.2x | ~Parity |
| SVC RBF | 1.3x | Competitive |
| HistGBT | 1.8-2.0x | Competitive |
| LogReg | 2.3x | Competitive |
| KNN | 3.1x | Known limitation |

No model's fit was more than 5x slower than sklearn's. Read the scores alongside the times: every model scores within 0.01 of sklearn except GradientBoostingClassifier (accuracy 0.906 vs 0.929). RandomForest now matches sklearn (R² 0.785 vs 0.786, accuracy 0.925 vs 0.930); before the 1.0.2 fix it scored R² 0.45, because trees sampled their candidate features once per tree instead of at every split. Predict is faster for most models but slower for KNN (3.3x) and HistGBT (1.6-1.7x).

A separate, larger-workload run ([docs/benchmarks.md](docs/benchmarks.md), v0.4.0-dev) found different ratios for some models: KMeans 4.25x slower on 5000×50 with k=10, and SVC RBF 6.2x slower on 2000×20. Speed depends on data shape; check both reports for your case.

### Architecture

- **Rayon parallelism** — Automatic parallel iteration for ensemble training
- **SIMD operations** — Vectorized distance calculations
- **GPU acceleration** — wgpu-based GEMM, distance matrices, MLP forward/backward (8 WGSL shaders with auto CPU/GPU dispatch)
- **Native sparse support** — CsrMatrix operations for 12 models, TfidfTransformer, sparse scalers
- **faer-backend** — BLAS-accelerated linear algebra (Cholesky, matrix solve) via faer
- **Barnes-Hut t-SNE** — O(N log N) visualization with VP-tree and QuadTree
- **LTO optimization** — Link-time optimization in release builds

## How this was built

FerroML was built by directing AI coding agents (Claude Code, with OpenAI Codex as an independent reviewer), not by writing the code by hand. My part is the statistics and the checking: what each model has to report, which reference library it has to agree with, and what counts as a pass. The agent-loop scripts at the repository root (`loop.sh`, `ralph.sh`, `PROMPT_build.md`, `PROMPT_plan.md`) and the plans in `docs/plans/` are that working process, left in the open on purpose. You don't have to trust the process: the tests, the [recorded test run](docs/test-runs/SUMMARY.md) and the cross-library comparisons are there to check.

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.

## Project Status

### Current State (v1.0.3)

FerroML is **v1.0.3**, hardened through 32 plans (1-6, A-Z) and 4 v1.0 phases of correctness, performance, and feature work:

| Metric | Status |
|--------|--------|
| **Tests** | 8,196 passing (5,225 Rust + 2,971 Python), 0 failing, 30 Rust ignored + 21 Python skipped + 4 xfailed. Recorded run: [`docs/test-runs/SUMMARY.md`](docs/test-runs/SUMMARY.md) |
| **Correctness Tests** | 1,169 (582 edge_cases + 304 correctness + 88 adversarial + 103 integration + 36 regression + 56 vs_linfa) |
| **Cross-Library Validation** | 489+ tests (vs sklearn, scipy, xgboost, lightgbm, statsmodels, linfa) |
| **Frankenstein Tests** | 37 Python + 8 Rust composition tests (pipeline, ensemble, serialization, thread safety) |
| **5-Layer Verification** | Reference-Match, Textbook, Property/Invariant, Adversarial, Frankenstein — all passing |
| **Python Test Files** | 60+ end-to-end test files |
| **Python Bindings** | ~99% coverage (55+ models, 22+ preprocessors, 6 decomposition, 37 explainability) |
| **sklearn API** | `score()` on 56 models, `partial_fit` on 10, `decision_function` on 13 classifiers |
| **Benchmarks** | 86+ Criterion benchmarks with CI regression baseline |
| **GPU Tests** | ~188 tests for wgpu shader acceleration |
| **Sparse Tests** | ~55 sparse model tests + 90 sparse infrastructure tests |

### What's Implemented

- **Linear Models**: LinearRegression, LogisticRegression, Ridge, Lasso, ElasticNet, RidgeCV, LassoCV, ElasticNetCV, RidgeClassifier, Quantile, Robust, Perceptron, SGD
- **Trees & Ensembles**: DecisionTree, RandomForest, ExtraTrees, GradientBoosting, HistGradientBoosting, AdaBoost, Bagging, Stacking, Voting
- **Instance-Based**: KNN (classifier + regressor) with KD-Tree/Ball-Tree acceleration, NearestCentroid
- **SVM**: SVC, SVR (kernel), LinearSVC, LinearSVR
- **Probabilistic**: Gaussian/Multinomial/Bernoulli/Categorical Naive Bayes, QuadraticDiscriminantAnalysis (QDA)
- **Gaussian Processes**: GaussianProcessRegressor, GaussianProcessClassifier (RBF, Matern, Constant, White kernels)
- **Multi-Output**: MultiOutputRegressor, MultiOutputClassifier wrappers
- **Anomaly Detection**: IsolationForest, LocalOutlierFactor (LOF)
- **Clustering**: KMeans (k-means++), DBSCAN, HDBSCAN, AgglomerativeClustering (4 linkage methods), GaussianMixture (EM, 4 covariance types, BIC/AIC)
- **Calibration**: TemperatureScaling, Sigmoid (Platt), Isotonic
- **Regression**: IsotonicRegression (monotonic constraints)
- **Neural Networks**: MLPClassifier, MLPRegressor with training diagnostics, MC Dropout
- **Decomposition**: PCA, IncrementalPCA, TruncatedSVD, LDA, FactorAnalysis, t-SNE
- **Preprocessing**: 25+ transformers (scalers, encoders, imputers, SMOTE variants, RFE, CountVectorizer, TfidfTransformer)
- **Explainability**: TreeSHAP (Lundberg 2018), KernelSHAP (10 typed variants), PDP, ICE, H-statistic
- **HPO**: TPE, Hyperband, ASHA, BOHB, Bayesian optimization

### Accuracy Validation

FerroML is validated against scikit-learn with 58 fixture-based comparisons and 489+ cross-library correctness tests:

| Category | Tests | Status |
|----------|-------|--------|
| Models (sklearn comparison) | 17 | All passing |
| Preprocessing (sklearn comparison) | 15 | All passing |
| Clustering correctness | 102 | All passing |
| Neural network correctness | 49 | All passing |
| Preprocessing correctness | 101 | All passing |

| Algorithm Type | Tolerance |
|----------------|-----------|
| Closed-form (Linear, PCA) | 1e-8 |
| Iterative (Lasso, Logistic) | 1e-4 |
| Tree-based | 1e-6 |
| Ensemble (RF, GB) | 5% (RNG variance) |

Full accuracy report: [docs/accuracy-report.md](docs/accuracy-report.md)

See [CHANGELOG.md](CHANGELOG.md) for detailed change history.

## Common Gotchas

Things that have bitten us. Learn from our mistakes.

### Adding a Model (The #1 Mistake)

Every new model requires **three** updates — miss one and Python silently breaks:

1. Rust impl in `ferroml-core/src/`
2. PyO3 wrapper in `ferroml-python/src/`
3. Re-export in `ferroml-python/python/ferroml/<submodule>/__init__.py`

### Module Layout Surprises

- **Gradient boosting lives in `ferroml.trees`**, not `ferroml.ensemble`. This trips everyone up.
- **AutoML classes are in `ferroml.automl`**, not re-exported at the top level. Use `from ferroml.automl import AutoML, AutoMLConfig`.
- **`ensemble`** is only for meta-estimators (Bagging, Stacking, Voting).

### Build & Test

- **Always use `--release`** with maturin: `maturin develop --release`. Debug builds are 10-50x slower and will make you think models are broken.
- **`cargo test` only tests `ferroml-core`** (workspace default-members). Python bindings are tested via `pytest`, not `cargo test --workspace`.
- **Don't add new `.rs` files in `ferroml-core/tests/`** — each file becomes a separate binary. We consolidated from 19 to 6 files to shrink the debug build from 350 GB to 14 GB.
- **Clippy uses `-D warnings`** — all warnings are errors. If your algorithm has 200+ lines, add `#[allow(clippy::too_many_lines)]`.

### Linear Algebra

- **Use `nalgebra` or `faer`, never `ndarray-linalg`**. We removed ndarray-linalg to eliminate the OpenBLAS system dependency. Do not re-add it.

### Numerical Stability

- **Tolerances vary by algorithm type** when comparing to sklearn: closed-form (1e-8), iterative (1e-4), tree-based (1e-6), ensemble (5% for RNG variance). Using the wrong tolerance gives false test failures.
- **SVC with RBF kernels** is 1.3x slower than sklearn on 5K×20 and 6.2x slower on 2K×20 in the two benchmark runs.
- **IncrementalPCA** accumulates rounding errors in streaming mode — this is inherent to the algorithm, not a FerroML bug.

### ONNX Export

ONNX roundtrip is finicky. We've fixed subtle issues in AdaBoost (weighted-sum approximation), HistGBT (bin-threshold ULP nudge), BernoulliNB (neg_prob for absent features), and SVM (requires 2 outputs). Always test roundtrips aggressively after touching model serialization.

## Known Limitations

FerroML has the following known limitations. For model-specific details, see the Notes section in each model's docstring (`help(Model)`).

### RandomForest Parallel Non-Determinism

RandomForest and ExtraTrees use Rayon for parallel tree construction. Due to work-stealing scheduling, results may vary slightly between runs even with the same `random_state`. For reproducible results, set `n_jobs=1`.

### Sparse Algorithm Support

12 models support sparse input (CSR format) via the `fit_sparse()`/`predict_sparse()` API. For unsupported models, sparse matrices are converted to dense automatically. Very large sparse datasets (>100K features) may cause memory issues during conversion.

### ONNX Export (ort RC)

ONNX export depends on `ort 2.0.0-rc.11` (release candidate). The API is stable and all 118 roundtrip tests pass, but users should be aware this is a pre-release dependency. Pin your ort version to avoid surprises on upgrade.

### Per-Model Notes

See individual model docstrings for model-specific limitations and recommendations (e.g., SVC scaling sensitivity, GP models without pickle support, HistGBT NaN handling behavior). Use `help(Model)` or check the Notes section in each model's documentation.

### Benchmarks

Speed relative to scikit-learn depends on data shape. The two recorded runs disagree for KMeans (1.4x faster on 10K×20, 4.25x slower on 5000×50) and SVC RBF (1.3x vs 6.2x slower). Details: [Performance](#performance), [docs/cross-library-benchmark.md](docs/cross-library-benchmark.md), [docs/benchmarks.md](docs/benchmarks.md).

## Contributing

Contributions are welcome! Please read the contributing guidelines before submitting PRs.

### Development Setup

1. **Install pre-commit hooks** (recommended):

   ```bash
   # Install pre-commit (if not already installed)
   pip install pre-commit

   # Install the git hooks
   pre-commit install
   ```

   Pre-commit hooks will automatically run on every commit to ensure:
   - Code is formatted with `cargo fmt`
   - Code passes `cargo clippy` lints
   - Quick unit tests pass
   - No debug macros (`todo!()`, `unimplemented!()`, `dbg!()`) in production code
   - No large files (>1MB) are accidentally committed

2. **Run hooks manually** (useful before pushing):

   ```bash
   pre-commit run --all-files
   ```

3. **Troubleshoot hook failures**: If a hook fails, fix the underlying issue rather than skipping hooks.
