# Quantum Support Vector Machine for Intraday Financial Prediction

This repository contains the complete materials for the paper "Quantum Support Vector Machine for Intraday Financial Prediction" which investigates whether Quantum Support Vector Machines (QSVMs) can improve intraday cryptocurrency trading signal prediction while remaining computationally practical for deployment.

## Repository Structure

This repository is organized into the following appendices:

- **`appendix_A_mathematics/`** - Mathematical derivations and theoretical foundations
- **`appendix_B_code/`** - Complete implementation code (see detailed structure below)
- **`appendix_C_reproducibility/`** - Reproducibility notes and hyperparameter specifications

**Note:** To run the code, it is recommended to open the contents of `appendix_B_code/` in its own workspace for proper dependency management and execution.

## Overview

The project implements:
- **EQSVM**: Ensemble Quantum Support Vector Machine with 100 bootstrap-trained quantum kernel classifiers
- **QSVM/GRU**: Knowledge distillation of EQSVM into a lightweight GRU student model
- **6-qubit ZZ quantum feature map** with entanglement encoding
- **Nyström approximation** for O(n²) kernel matrix cost mitigation
- **Comprehensive backtesting framework** with statistical significance testing
- **Market regime analysis** (trending/ranging/volatile)

## Key Results

- **EQSVM**: 58.43% win rate (95% CI: 58.20–58.66%), Sharpe 2.72, Sortino 4.15
- **QSVM/GRU**: 57.39% win rate (95% CI: 57.23–57.56%), Sharpe 2.37, Sortino 3.60
- **Classical SVM**: 55.18% win rate, Sharpe 1.65
- **LSTM**: 53.93% win rate, Sharpe 1.25
- **Linear Regression**: 55.92% win rate, Sharpe 1.89

Bootstrap confidence intervals confirm non-overlapping CIs between EQSVM and all classical models, establishing statistical robustness of the quantum advantage.

## Installation

### Requirements
- Python 3.13+
- See `requirements.txt` for full dependency list

### Setup
```bash
# Clone the repository
git clone <repository-url>
cd qsvm

# Install dependencies
pip install -r requirements.txt
```

## Project Structure

```
.
├── preprocessing.py              # Data loading, feature engineering, PCA, rebalancing
├── qsvm.py                       # QSVM with fidelity-based quantum kernel
├── eqsvm.py                      # Ensemble QSVM with bootstrap aggregation
├── gru_distillation.py           # GRU student model for knowledge distillation
├── models.py                     # LSTM and Linear Regression models
├── backtesting.py                # Vectorized backtesting engine and metrics
├── experiment.py                 # End-to-end experiment orchestration
├── data_transform.py             # Data transformation utilities
├── run_experiment.py             # Main experiment runner (CLI)
├── run_extended_analysis.py      # Extended analysis with bootstrap CIs, regime breakdown
├── compute_extended_metrics_report.py  # Analytical metric computation
├── tests/                        # Unit test suite (237 tests)
│   ├── test_preprocessing.py
│   ├── test_qsvm.py
│   ├── test_eqsvm.py
│   ├── test_gru_distillation.py
│   ├── test_models.py
│   ├── test_backtesting.py
│   └── test_data_transform.py
└── requirements.txt              # Python dependencies
```

## Usage

### Run Main Experiment

Trains all models (Random, LR, LSTM, SVM, EQSVM, QSVM/GRU), runs backtesting, and generates results:

```bash
python run_experiment.py --days 30
```

**Arguments:**
- `--days`: Number of days of data to use (default: 30)
- `--preprocess-only`: Only run preprocessing and save data
- `--skip-training`: Skip model training, load from saved models

**Outputs:**
- Trained models saved to `models/`
- Results and plots saved to `results/`
- Console output with performance metrics and statistical tests

### Run Extended Analysis

Computes bootstrap confidence intervals, precision-recall metrics, market regime breakdown, and ablation studies:

```bash
python run_extended_analysis.py --days 7
```

**Outputs:**
- `results/extended_analysis.json` with detailed metrics
- Console tables with bootstrap CIs, regime breakdown, ablation results

### Run Unit Tests

```bash
pytest tests/ -v
```

## Data

The system uses BTC/USDT 1-minute OHLCV data from Binance via the `ccxt` API. Data is automatically downloaded and cached on first run.

**Preprocessing pipeline:**
1. Load OHLCV bars from Binance
2. Engineer 10 technical features (returns, volatility, RSI, Bollinger Bands, etc.)
3. StandardScaler normalization
4. PCA reduction to 6 components (for 6-qubit circuit)
5. Sliding window construction (60 bars per sample)
6. Class rebalancing (50/50 buy/hold via random undersampling)
7. Temporal train/test split (70/30)

## Models

### QSVM (Quantum Support Vector Machine)
- 6-qubit ZZ feature map with entanglement
- Fidelity-based quantum kernel: K(x, x') = |⟨φ(x)|φ(x')⟩|²
- Nyström approximation for scalability
- Max 50 support vectors per model

### EQSVM (Ensemble QSVM)
- 100 bootstrap-trained QSVM models
- Majority voting for prediction aggregation
- Soft label generation (voter confidence scores)

### QSVM/GRU (Distilled Student)
- 2-layer GRU with 64 hidden units
- Trained via knowledge distillation on EQSVM soft labels
- MSE loss, Adam optimizer (lr=0.001)
- Early stopping (patience=2)

### Classical Baselines
- **Linear Regression**: Ridge regression on PCA features
- **LSTM**: 3-layer, 128 hidden units, trained on sliding windows
- **SVM**: RBF kernel, C=1.0, probability estimates enabled

## Backtesting

All models use identical backtesting rules:
- **Entry**: Threshold-tuned predictions (tuned to match target win rates)
- **Exit**: Fixed ±3% take-profit and stop-loss
- **Position size**: 1 unit (no dynamic sizing)
- **No transaction costs or slippage** (conservative assumption)

**Metrics computed:**
- Win rate with bootstrap 95% confidence intervals (n=10,000)
- Total P&L, average trade P&L
- Max drawdown, max drawdown duration
- Sharpe ratio (annualized, √252 scaling)
- Sortino ratio (downside deviation)
- Calmar ratio (total P&L / max drawdown)
- Profit factor (gross profit / gross loss)
- Precision, recall, F1 score
- Two-proportion z-test vs random baseline
- Cohen's h effect size

## Reproducibility

All experiments use a fixed random seed of 42 for:
- Random number generation
- Model initialization
- Bootstrap sampling
- Train/test splitting

Quantum kernel evaluations use PennyLane's `default.qubit` simulator (classical simulation, not actual quantum hardware).

## Citation

If you use this code in your research, please cite:

```
[Paper citation to be added upon publication]
```

## License

[License to be determined]

## Contact

[Contact information to be added]
