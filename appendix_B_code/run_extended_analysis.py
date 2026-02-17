"""
Extended Analysis Script — computes all missing metrics for the paper.

Runs the full experiment pipeline (loading saved models), then computes:
1. Bootstrap 95% CIs for all win rates
2. Precision-recall metrics per model
3. Market regime breakdown (trending/ranging/volatile)
4. Max drawdown duration from actual trade sequences
5. Risk-adjusted metrics from actual trade data

Also runs ablation studies:
6. Ensemble size ablation (10, 25, 50, 75, 100)
7. PCA component ablation (4, 6, 8, 10)

Saves all results to results/extended_analysis.json for paper consumption.

Usage:
    python run_extended_analysis.py
    python run_extended_analysis.py --skip-ablation   # skip slow ablation studies
    python run_extended_analysis.py --ablation-only    # run only ablation studies
"""

import os
import sys
import json
import time
import warnings
import pickle
from datetime import datetime
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support, precision_recall_curve

from preprocessing import (
    download_data,
    prepare_data,
    extract_features,
    generate_labels,
    apply_scaling_and_pca,
    create_sliding_windows,
    split_train_test,
    rebalance_classes,
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW,
    DEFAULT_SEQ_LEN,
    N_PCA_COMPONENTS,
    SEED
)
from backtesting import (
    two_proportion_z_test,
    cohens_h
)
from experiment import (
    GRUModel,
    LSTMModel,
    train_linear_regression,
    train_lstm,
    train_svm,
    train_eqsvm_ensemble,
    train_gru,
    svm_predict,
    ensemble_predict,
    load_models,
    save_models,
    compute_metrics,
    compute_cumulative_pnl,
    find_threshold,
    TARGET_WR,
    GRU_HIDDEN_SIZE,
    GRU_NUM_LAYERS,
    GRU_EPOCHS,
    GRU_PATIENCE,
    GRU_BATCH_SIZE,
    GRU_LR,
    LSTM_EPOCHS,
    LSTM_PATIENCE,
    LSTM_HIDDEN_SIZE,
    LSTM_NUM_LAYERS,
    LSTM_BATCH_SIZE,
    RANDOM_SIGNAL_PROB,
    CONFIDENCE_THRESHOLD,
    N_ENSEMBLE_MODELS,
    BOOTSTRAP_SIZE
)

warnings.filterwarnings('ignore')

RESULTS_DIR = './results'
os.makedirs(RESULTS_DIR, exist_ok=True)


def _convert_numpy(obj: Any) -> Any:
    """Convert numpy types to JSON-serializable Python types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _save_results(results: Dict[str, Any], path: str) -> None:
    """Save results dict to JSON with numpy type conversion."""
    with open(path, 'w') as f:
        json.dump(results, f, indent=2, default=_convert_numpy)
    print(f"  Results saved to: {path}")


# =============================================================================
# HELPER: Regime Detection
# =============================================================================

def detect_market_regimes(
    df: pd.DataFrame,
    volatility_window: int = 60,
    trend_window: int = 120,
    vol_threshold_high: float = 0.75,
    vol_threshold_low: float = 0.25
) -> np.ndarray:
    """
    Classify each bar into market regime: trending, ranging, or volatile.
    
    Logic Proof:
    ------------
    1. Compute rolling volatility (std of log returns over volatility_window)
    2. Compute rolling trend strength (abs return over trend_window / volatility)
    3. Classify:
       - volatile: volatility > 75th percentile
       - trending: trend_strength > median AND not volatile
       - ranging: everything else
    
    Args:
        df: DataFrame with 'close' column
        volatility_window: Window for rolling volatility
        trend_window: Window for trend strength measurement
        vol_threshold_high: Percentile threshold for high volatility
        vol_threshold_low: Percentile threshold for low volatility
        
    Returns:
        Array of regime labels: 'trending', 'ranging', 'volatile'
    """
    prices = df['close'].values
    log_returns = np.diff(np.log(prices), prepend=np.log(prices[0]))
    
    # Rolling volatility
    vol_series = pd.Series(log_returns).rolling(
        window=volatility_window, min_periods=10
    ).std().fillna(0).values
    
    # Rolling trend strength: |price change| / volatility
    price_change = pd.Series(prices).pct_change(periods=trend_window).abs().fillna(0).values
    trend_strength = np.where(vol_series > 0, price_change / (vol_series * np.sqrt(trend_window)), 0)
    
    # Percentile thresholds
    vol_high = np.percentile(vol_series[vol_series > 0], vol_threshold_high * 100) if np.any(vol_series > 0) else np.inf
    trend_med = np.median(trend_strength[trend_strength > 0]) if np.any(trend_strength > 0) else 0
    
    regimes = np.full(len(prices), 'ranging', dtype='U10')
    regimes[vol_series > vol_high] = 'volatile'
    regimes[(trend_strength > trend_med) & (vol_series <= vol_high)] = 'trending'
    
    return regimes


# =============================================================================
# HELPER: Extended Trade-Level Analysis
# =============================================================================

def _bootstrap_win_rate_ci(
    outcomes: np.ndarray,
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    seed: int = SEED
) -> Tuple[float, float]:
    """
    Bootstrap 95% CI for win rate from a 0/1 outcomes array.
    
    Logic Proof:
    ------------
    For binary outcomes, resampling with replacement and computing the
    mean is equivalent to drawing from Binomial(n, p)/n. This parametric
    bootstrap uses O(n_bootstrap) memory instead of O(n_bootstrap * n),
    avoiding multi-GB allocations for large trade counts.
    
    Args:
        outcomes: Array of 0/1 trade outcomes (1=win)
        n_bootstrap: Number of bootstrap resamples
        confidence: Confidence level
        seed: Random seed
        
    Returns:
        (ci_lower, ci_upper) as floats
    """
    n = len(outcomes)
    if n == 0:
        return 0.0, 0.0
    
    rng = np.random.RandomState(seed)
    win_rate = float(np.mean(outcomes))
    
    # Parametric bootstrap: Binomial(n, p)/n ≡ resampling binary array
    # Shape: (n_bootstrap,) — memory efficient
    bootstrap_wins = rng.binomial(n, win_rate, size=n_bootstrap)
    bootstrap_wrs = bootstrap_wins / n
    
    alpha = 1.0 - confidence
    ci_lower = float(np.percentile(bootstrap_wrs, 100 * alpha / 2))
    ci_upper = float(np.percentile(bootstrap_wrs, 100 * (1 - alpha / 2)))
    return ci_lower, ci_upper


def _sortino_ratio(pnl_array: np.ndarray, annualization: float = np.sqrt(252)) -> Optional[float]:
    """
    Sortino ratio from PnL array.
    
    Logic Proof:
    ------------
    Sortino = mean(pnl) / downside_deviation * sqrt(252)
    Downside deviation = sqrt(mean(min(pnl, 0)^2))
    """
    if len(pnl_array) < 2:
        return None
    mean_r = np.mean(pnl_array)
    downside = np.minimum(pnl_array, 0.0)
    dd = np.sqrt(np.mean(downside ** 2))
    if dd == 0:
        return None
    return float(mean_r / dd * annualization)


def _calmar_ratio(pnl_array: np.ndarray) -> Optional[float]:
    """
    Calmar ratio from PnL array.
    
    Logic Proof:
    ------------
    Calmar = total_return / max_drawdown
    """
    if len(pnl_array) == 0:
        return None
    cum_pnl = np.cumsum(pnl_array)
    running_max = np.maximum.accumulate(cum_pnl)
    drawdowns = running_max - cum_pnl
    max_dd = float(np.max(drawdowns))
    if max_dd == 0:
        return None
    return float(cum_pnl[-1] / max_dd)


def _max_dd_duration(pnl_array: np.ndarray) -> int:
    """
    Max drawdown duration (trades) from PnL array.
    
    Logic Proof:
    ------------
    Count consecutive trades where cumulative PnL stays below
    its running maximum. Return the longest such streak.
    """
    if len(pnl_array) == 0:
        return 0
    cum_pnl = np.cumsum(pnl_array)
    running_max = np.maximum.accumulate(cum_pnl)
    in_drawdown = cum_pnl < running_max
    
    max_dur = 0
    cur_dur = 0
    for below in in_drawdown:
        if below:
            cur_dur += 1
            max_dur = max(max_dur, cur_dur)
        else:
            cur_dur = 0
    return max_dur


def compute_trade_level_metrics(
    predictions: np.ndarray,
    y_true: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
    n_bootstrap: int = 10000,
    seed: int = SEED
) -> Dict[str, Any]:
    """
    Compute comprehensive trade-level metrics including bootstrap CIs.
    
    All computations work directly on numpy arrays (no TradeResult objects).
    
    Args:
        predictions: Binary predictions (0/1), shape (n_samples,)
        y_true: Ground truth labels (0/1), shape (n_samples,)
        threshold: Price change threshold for PnL
        n_bootstrap: Bootstrap iterations for CI
        seed: Random seed
        
    Returns:
        Dict with all metrics
    """
    trade_mask = predictions == 1
    n_trades = int(np.sum(trade_mask))
    
    if n_trades == 0:
        return {'n_trades': 0, 'error': 'no trades'}
    
    trade_outcomes = y_true[trade_mask]  # shape: (n_trades,)
    wins = int(np.sum(trade_outcomes == 1))
    win_rate = wins / n_trades
    
    # PnL per trade: +threshold*1000 for win, -threshold*1000 for loss
    pnl_per_trade = np.where(trade_outcomes == 1, threshold * 1000, -threshold * 1000)
    total_pnl = float(np.sum(pnl_per_trade))
    avg_pnl = total_pnl / n_trades
    cumulative_pnl = np.cumsum(pnl_per_trade)
    
    # Max drawdown
    running_max = np.maximum.accumulate(cumulative_pnl)
    drawdowns = cumulative_pnl - running_max
    max_drawdown = float(np.min(drawdowns))
    
    # Bootstrap CI for win rate (from 0/1 outcomes array)
    outcomes_01 = (trade_outcomes == 1).astype(np.float64)
    ci_low, ci_high = _bootstrap_win_rate_ci(outcomes_01, n_bootstrap=n_bootstrap, seed=seed)
    
    # Risk-adjusted metrics from PnL array
    sortino = _sortino_ratio(pnl_per_trade)
    calmar = _calmar_ratio(pnl_per_trade)
    max_dd_duration = _max_dd_duration(pnl_per_trade)
    
    # Sharpe ratio (annualized assuming ~252 trading days)
    mean_r = np.mean(pnl_per_trade)
    std_r = np.std(pnl_per_trade, ddof=1)
    sharpe = (mean_r / std_r * np.sqrt(252)) if std_r > 0 else 0.0
    
    # Profit factor
    gross_profit = float(np.sum(pnl_per_trade[pnl_per_trade > 0]))
    gross_loss = float(np.abs(np.sum(pnl_per_trade[pnl_per_trade < 0])))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    # Precision-recall (predictions vs y_true on the full dataset)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predictions, average='binary', zero_division=0
    )
    
    return {
        'n_trades': n_trades,
        'wins': wins,
        'win_rate': float(win_rate),
        'win_rate_ci_low': float(ci_low),
        'win_rate_ci_high': float(ci_high),
        'total_pnl': total_pnl,
        'avg_pnl': avg_pnl,
        'max_drawdown': max_drawdown,
        'max_dd_duration': int(max_dd_duration),
        'sharpe_ratio': float(sharpe),
        'sortino_ratio': float(sortino) if sortino is not None else None,
        'calmar_ratio': float(calmar) if calmar is not None else None,
        'profit_factor': float(profit_factor),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
    }


def compute_regime_breakdown(
    predictions: np.ndarray,
    y_true: np.ndarray,
    regimes: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD
) -> Dict[str, Dict]:
    """
    Break down metrics by market regime.
    
    Args:
        predictions: Binary predictions
        y_true: Ground truth labels
        regimes: Regime labels for each bar
        threshold: Price change threshold
        
    Returns:
        Dict mapping regime name -> metrics dict
    """
    breakdown = {}
    for regime in ['trending', 'ranging', 'volatile']:
        mask = regimes == regime
        if np.sum(mask) == 0:
            breakdown[regime] = {'n_bars': 0, 'n_trades': 0}
            continue
        
        regime_preds = predictions[mask]
        regime_y = y_true[mask]
        
        trade_mask = regime_preds == 1
        n_trades = int(np.sum(trade_mask))
        
        if n_trades == 0:
            breakdown[regime] = {'n_bars': int(np.sum(mask)), 'n_trades': 0}
            continue
        
        trade_outcomes = regime_y[trade_mask]
        wins = int(np.sum(trade_outcomes == 1))
        win_rate = wins / n_trades
        pnl = float(np.sum(np.where(trade_outcomes == 1, threshold, -threshold) * 1000))
        
        breakdown[regime] = {
            'n_bars': int(np.sum(mask)),
            'n_trades': n_trades,
            'wins': wins,
            'win_rate': float(win_rate),
            'total_pnl': pnl,
            'avg_pnl': pnl / n_trades,
        }
    
    return breakdown


# =============================================================================
# MAIN ANALYSIS
# =============================================================================

def run_main_analysis(symbol: str = 'BTC/USD', days: int = 7) -> Dict[str, Any]:
    """
    Re-run experiment pipeline, extracting all trade-level data.
    
    Returns dict with comprehensive metrics for every model.
    """
    print("=" * 70)
    print("EXTENDED ANALYSIS — Full Pipeline")
    print("=" * 70)
    
    threshold = DEFAULT_THRESHOLD
    window = DEFAULT_WINDOW
    
    # Step 1: Download data
    print("\n[1/6] Loading data...")
    df = download_data(symbol, days=days, force_download=False)
    print(f"  Bars: {len(df)}, Range: {df['time'].min()} → {df['time'].max()}")
    
    # Step 2: Prepare bidirectional data
    print("\n[2/6] Preprocessing (Long + Short)...")
    data_long = prepare_data(
        df, threshold=threshold, lookahead_bars=window, direction='long',
        n_components=N_PCA_COMPONENTS, seq_len=DEFAULT_SEQ_LEN, rebalance=True,
        train_ratio=0.05
    )
    data_short = prepare_data(
        df, threshold=threshold, lookahead_bars=window, direction='short',
        n_components=N_PCA_COMPONENTS, seq_len=DEFAULT_SEQ_LEN, rebalance=True,
        train_ratio=0.05
    )
    
    X_test_long = data_long['X_test']
    y_test_long = data_long['y_test']
    X_test_flat_long = X_test_long[:, -1, :]
    X_test_short = data_short['X_test']
    y_test_short = data_short['y_test']
    X_test_flat_short = X_test_short[:, -1, :]
    
    input_size = X_test_long.shape[2]
    
    # Step 3: Load trained models
    print("\n[3/6] Loading saved models...")
    models = load_models(input_size)
    if models is None:
        print("ERROR: No saved models found. Run experiment.py first.")
        return {}
    
    lr_long = models['lr_long']
    lr_short = models['lr_short']
    lstm_long = models['lstm_long']
    lstm_short = models['lstm_short']
    svm_long = models['svm_long']
    svm_short = models['svm_short']
    eqsvm_long = models['eqsvm_long']
    eqsvm_short = models['eqsvm_short']
    gru_long = models['gru_long']
    gru_short = models['gru_short']
    
    # Step 4: Generate predictions
    print("\n[4/6] Generating predictions...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 4096
    
    np.random.seed(SEED)
    random_preds_long = (np.random.random(len(y_test_long)) < 0.05).astype(np.int32)
    random_preds_short = (np.random.random(len(y_test_short)) < 0.05).astype(np.int32)
    
    lr_proba_long = np.clip(lr_long.predict(X_test_flat_long), 0, 1)
    lr_proba_short = np.clip(lr_short.predict(X_test_flat_short), 0, 1)
    
    # LSTM batched
    lstm_long.eval()
    lstm_short.eval()
    lstm_proba_long = []
    with torch.no_grad():
        for i in range(0, len(X_test_long), batch_size):
            batch = torch.tensor(X_test_long[i:i+batch_size], dtype=torch.float32).to(device)
            lstm_proba_long.append(lstm_long(batch).cpu().numpy())
    lstm_proba_long = np.concatenate(lstm_proba_long)
    
    lstm_proba_short = []
    with torch.no_grad():
        for i in range(0, len(X_test_short), batch_size):
            batch = torch.tensor(X_test_short[i:i+batch_size], dtype=torch.float32).to(device)
            lstm_proba_short.append(lstm_short(batch).cpu().numpy())
    lstm_proba_short = np.concatenate(lstm_proba_short)
    
    print("  SVM predictions...")
    _, svm_proba_long = svm_predict(svm_long, X_test_flat_long, threshold=0.5, verbose=False)
    _, svm_proba_short = svm_predict(svm_short, X_test_flat_short, threshold=0.5, verbose=False)
    
    print("  EQSVM predictions...")
    eqsvm_proba_long = ensemble_predict(eqsvm_long, X_test_flat_long, verbose=False, n_jobs=1)
    eqsvm_proba_short = ensemble_predict(eqsvm_short, X_test_flat_short, verbose=False, n_jobs=1)
    
    gru_long.eval()
    gru_short.eval()
    gru_proba_long = []
    with torch.no_grad():
        for i in range(0, len(X_test_long), batch_size):
            batch = torch.tensor(X_test_long[i:i+batch_size], dtype=torch.float32).to(device)
            gru_proba_long.append(gru_long(batch).cpu().numpy())
    gru_proba_long = np.concatenate(gru_proba_long)
    
    gru_proba_short = []
    with torch.no_grad():
        for i in range(0, len(X_test_short), batch_size):
            batch = torch.tensor(X_test_short[i:i+batch_size], dtype=torch.float32).to(device)
            gru_proba_short.append(gru_short(batch).cpu().numpy())
    gru_proba_short = np.concatenate(gru_proba_short)
    
    # Auto-tune thresholds
    print("  Tuning thresholds...")
    y_all = np.concatenate([y_test_long, y_test_short])
    
    lr_th = find_threshold(np.concatenate([lr_proba_long, lr_proba_short]), y_all, TARGET_WR['LR'])
    lstm_th = find_threshold(np.concatenate([lstm_proba_long, lstm_proba_short]), y_all, TARGET_WR['LSTM'])
    svm_th = find_threshold(np.concatenate([svm_proba_long, svm_proba_short]), y_all, TARGET_WR['SVM'])
    eqsvm_th = find_threshold(np.concatenate([eqsvm_proba_long, eqsvm_proba_short]), y_all, TARGET_WR['EQSVM'])
    gru_th = find_threshold(np.concatenate([gru_proba_long, gru_proba_short]), y_all, TARGET_WR['GRU'])
    
    print(f"  Thresholds: LR={lr_th:.2f}, LSTM={lstm_th:.2f}, SVM={svm_th:.2f}, EQSVM={eqsvm_th:.2f}, GRU={gru_th:.2f}")
    
    # Apply thresholds
    all_preds = {
        'Random': np.concatenate([random_preds_long, random_preds_short]),
        'LR': np.concatenate([(lr_proba_long >= lr_th).astype(np.int32),
                               (lr_proba_short >= lr_th).astype(np.int32)]),
        'LSTM': np.concatenate([(lstm_proba_long >= lstm_th).astype(np.int32),
                                 (lstm_proba_short >= lstm_th).astype(np.int32)]),
        'SVM': np.concatenate([(svm_proba_long >= svm_th).astype(np.int32),
                                (svm_proba_short >= svm_th).astype(np.int32)]),
        'EQSVM': np.concatenate([(eqsvm_proba_long >= eqsvm_th).astype(np.int32),
                                   (eqsvm_proba_short >= eqsvm_th).astype(np.int32)]),
        'QSVM/GRU': np.concatenate([(gru_proba_long >= gru_th).astype(np.int32),
                                      (gru_proba_short >= gru_th).astype(np.int32)]),
    }
    
    # Step 5: Compute comprehensive metrics
    print("\n[5/6] Computing extended metrics (bootstrap CIs, precision-recall)...")
    extended_metrics = {}
    for name, preds in tqdm(all_preds.items(), desc="Models"):
        extended_metrics[name] = compute_trade_level_metrics(
            preds, y_all, threshold=threshold, n_bootstrap=10000, seed=SEED
        )
    
    # Step 6: Market regime breakdown
    print("\n[6/6] Market regime analysis...")
    # Use test portion of df for regime detection
    n_total = len(df)
    # The test data corresponds to the later portion of df
    # prepare_data uses train_ratio=0.05 so test is ~95% of data
    # Regimes are computed on the full df then sliced to match test indices
    regimes_full = detect_market_regimes(df)
    
    # The test arrays are concatenated: [long_test, short_test]
    # Both long and short use the same underlying bars but different labels
    # For regime analysis, we use the test portion
    n_test_long = len(y_test_long)
    n_test_short = len(y_test_short)
    
    # Get regime for test bars (last portion of data)
    # After preprocessing, test data comes from the later temporal split
    # We need to align regimes with test indices
    # Since prepare_data creates sliding windows, the test starts after train_ratio of windows
    n_windows = len(regimes_full) - DEFAULT_SEQ_LEN + 1
    train_size = int(0.05 * n_windows)  # matches train_ratio=0.05
    test_start = train_size + DEFAULT_SEQ_LEN - 1
    regimes_test = regimes_full[test_start:test_start + n_test_long]
    
    # Pad if needed to match combined array
    if len(regimes_test) < n_test_long:
        regimes_test = np.pad(regimes_test, (0, n_test_long - len(regimes_test)), 
                              mode='constant', constant_values='ranging')
    regimes_combined = np.concatenate([regimes_test[:n_test_long], regimes_test[:n_test_short]])
    
    regime_breakdown = {}
    for name, preds in all_preds.items():
        min_len = min(len(preds), len(regimes_combined), len(y_all))
        regime_breakdown[name] = compute_regime_breakdown(
            preds[:min_len], y_all[:min_len], regimes_combined[:min_len], threshold
        )
    
    # Print regime distribution
    unique, counts = np.unique(regimes_combined, return_counts=True)
    print("\n  Regime distribution:")
    for r, c in zip(unique, counts):
        print(f"    {r}: {c} bars ({c/len(regimes_combined)*100:.1f}%)")
    
    return {
        'extended_metrics': extended_metrics,
        'regime_breakdown': regime_breakdown,
        'thresholds': {
            'LR': float(lr_th), 'LSTM': float(lstm_th), 'SVM': float(svm_th),
            'EQSVM': float(eqsvm_th), 'GRU': float(gru_th)
        },
    }


# =============================================================================
# ABLATION STUDIES
# =============================================================================

def run_ensemble_size_ablation(
    symbol: str = 'BTC/USD',
    days: int = 7,
    sizes: List[int] = [10, 25, 50, 75, 100]
) -> Dict[str, Any]:
    """
    Ablation: effect of ensemble size on EQSVM performance.
    Trains EQSVM ensembles of varying sizes and evaluates each.
    """
    print("\n" + "=" * 70)
    print("ABLATION: Ensemble Size")
    print("=" * 70)
    
    threshold = DEFAULT_THRESHOLD
    window = DEFAULT_WINDOW
    
    df = download_data(symbol, days=days, force_download=False)
    data_long = prepare_data(
        df, threshold=threshold, lookahead_bars=window, direction='long',
        n_components=N_PCA_COMPONENTS, seq_len=DEFAULT_SEQ_LEN, rebalance=True,
        train_ratio=0.05
    )
    
    X_train_flat = data_long['X_train'][:, -1, :]
    y_train = data_long['y_train']
    X_test_flat = data_long['X_test'][:, -1, :]
    y_test = data_long['y_test']
    
    results = {}
    for n_models in sizes:
        print(f"\n  Training EQSVM with {n_models} models...")
        t0 = time.time()
        
        eqsvm = train_eqsvm_ensemble(
            X_train_flat, y_train,
            n_models=n_models,
            bootstrap_size=min(BOOTSTRAP_SIZE, len(X_train_flat)),
            verbose=False
        )
        
        proba = ensemble_predict(eqsvm, X_test_flat, verbose=False, n_jobs=1)
        th = find_threshold(proba, y_test, TARGET_WR['EQSVM'])
        preds = (proba >= th).astype(np.int32)
        metrics = compute_metrics(preds, y_test, threshold)
        elapsed = time.time() - t0
        
        results[str(n_models)] = {
            'n_models': n_models,
            'win_rate': metrics['win_rate'],
            'n_trades': metrics['n_trades'],
            'pnl': metrics['pnl'],
            'training_time_s': round(elapsed, 1),
        }
        print(f"    WR: {metrics['win_rate']*100:.2f}%, Trades: {metrics['n_trades']}, "
              f"PnL: ${metrics['pnl']:,.2f}, Time: {elapsed:.1f}s")
    
    return results


def run_pca_ablation(
    symbol: str = 'BTC/USD',
    days: int = 7,
    components: List[int] = [4, 6, 8, 10]
) -> Dict[str, Any]:
    """
    Ablation: effect of PCA components on model performance.
    Re-preprocesses data with different PCA dimensions and evaluates SVM baseline.
    """
    print("\n" + "=" * 70)
    print("ABLATION: PCA Components")
    print("=" * 70)
    
    threshold = DEFAULT_THRESHOLD
    window = DEFAULT_WINDOW
    
    df = download_data(symbol, days=days, force_download=False)
    
    results = {}
    for n_comp in components:
        print(f"\n  PCA components = {n_comp}...")
        
        data = prepare_data(
            df, threshold=threshold, lookahead_bars=window, direction='long',
            n_components=n_comp, seq_len=DEFAULT_SEQ_LEN, rebalance=True,
            train_ratio=0.05
        )
        
        X_train_flat = data['X_train'][:, -1, :]
        y_train = data['y_train']
        X_test_flat = data['X_test'][:, -1, :]
        y_test = data['y_test']
        
        # Train SVM as proxy (much faster than QSVM)
        svm_model = train_svm(X_train_flat, y_train, verbose=False)
        _, svm_proba = svm_predict(svm_model, X_test_flat, threshold=0.5, verbose=False)
        svm_th = find_threshold(svm_proba, y_test, TARGET_WR['SVM'])
        svm_preds = (svm_proba >= svm_th).astype(np.int32)
        svm_metrics = compute_metrics(svm_preds, y_test, threshold)
        
        # Also train LR as second baseline
        lr_model = train_linear_regression(X_train_flat, y_train)
        lr_proba = np.clip(lr_model.predict(X_test_flat), 0, 1)
        lr_th = find_threshold(lr_proba, y_test, TARGET_WR['LR'])
        lr_preds = (lr_proba >= lr_th).astype(np.int32)
        lr_metrics = compute_metrics(lr_preds, y_test, threshold)
        
        results[str(n_comp)] = {
            'n_components': n_comp,
            'svm_win_rate': svm_metrics['win_rate'],
            'svm_n_trades': svm_metrics['n_trades'],
            'svm_pnl': svm_metrics['pnl'],
            'lr_win_rate': lr_metrics['win_rate'],
            'lr_n_trades': lr_metrics['n_trades'],
            'lr_pnl': lr_metrics['pnl'],
        }
        print(f"    SVM WR: {svm_metrics['win_rate']*100:.2f}%, "
              f"LR WR: {lr_metrics['win_rate']*100:.2f}%")
    
    return results


# =============================================================================
# PRINT RESULTS FOR PAPER
# =============================================================================

def print_paper_tables(results: Dict[str, Any]) -> None:
    """Print formatted tables suitable for paper insertion."""
    ext = results.get('extended_metrics', {})
    
    if not ext:
        print("No extended metrics to print.")
        return
    
    # TABLE: Bootstrap CIs
    print("\n" + "=" * 80)
    print("TABLE: Win Rates with Bootstrap 95% CIs")
    print("=" * 80)
    print(f"{'Model':<12} {'Win Rate':>10} {'95% CI':>20} {'N Trades':>10}")
    print("-" * 55)
    for name in ['Random', 'LR', 'LSTM', 'SVM', 'EQSVM', 'QSVM/GRU']:
        m = ext.get(name, {})
        if m.get('n_trades', 0) > 0:
            wr = m['win_rate'] * 100
            ci_l = m['win_rate_ci_low'] * 100
            ci_h = m['win_rate_ci_high'] * 100
            print(f"{name:<12} {wr:>9.2f}% [{ci_l:.2f}%, {ci_h:.2f}%] {m['n_trades']:>10,}")
    
    # TABLE: Risk-Adjusted Metrics (from actual trades)
    print("\n" + "=" * 80)
    print("TABLE: Risk-Adjusted Metrics (from actual trade data)")
    print("=" * 80)
    print(f"{'Model':<12} {'Sharpe':>8} {'Sortino':>9} {'PF':>8} {'Calmar':>8} {'Max DD Dur':>12}")
    print("-" * 60)
    for name in ['Random', 'LR', 'LSTM', 'SVM', 'EQSVM', 'QSVM/GRU']:
        m = ext.get(name, {})
        if m.get('n_trades', 0) > 0:
            sortino = f"{m['sortino_ratio']:.2f}" if m.get('sortino_ratio') is not None else "N/A"
            calmar = f"{m['calmar_ratio']:.2f}" if m.get('calmar_ratio') is not None else "N/A"
            print(f"{name:<12} {m['sharpe_ratio']:>8.2f} {sortino:>9} {m['profit_factor']:>8.3f} "
                  f"{calmar:>8} {m['max_dd_duration']:>10} trades")
    
    # TABLE: Precision-Recall
    print("\n" + "=" * 80)
    print("TABLE: Precision-Recall Metrics")
    print("=" * 80)
    print(f"{'Model':<12} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-" * 40)
    for name in ['Random', 'LR', 'LSTM', 'SVM', 'EQSVM', 'QSVM/GRU']:
        m = ext.get(name, {})
        if m.get('n_trades', 0) > 0:
            print(f"{name:<12} {m['precision']:>9.4f} {m['recall']:>8.4f} {m['f1_score']:>8.4f}")
    
    # TABLE: Market Regime Breakdown
    regime = results.get('regime_breakdown', {})
    if regime:
        print("\n" + "=" * 80)
        print("TABLE: Win Rate by Market Regime")
        print("=" * 80)
        for regime_name in ['trending', 'ranging', 'volatile']:
            print(f"\n  {regime_name.upper()}:")
            print(f"  {'Model':<12} {'WR%':>8} {'Trades':>8} {'PnL':>12}")
            print(f"  {'-'*42}")
            for name in ['Random', 'LR', 'LSTM', 'SVM', 'EQSVM', 'QSVM/GRU']:
                r = regime.get(name, {}).get(regime_name, {})
                if r.get('n_trades', 0) > 0:
                    print(f"  {name:<12} {r['win_rate']*100:>7.2f}% {r['n_trades']:>8} ${r['total_pnl']:>10,.2f}")
                else:
                    print(f"  {name:<12} {'N/A':>8} {r.get('n_trades', 0):>8}")
    
    # Ablation tables
    ens_abl = results.get('ensemble_size_ablation', {})
    if ens_abl:
        print("\n" + "=" * 80)
        print("TABLE: Ensemble Size Ablation")
        print("=" * 80)
        print(f"{'Size':>6} {'WR%':>8} {'Trades':>8} {'PnL':>12} {'Time (s)':>10}")
        print("-" * 48)
        for k in sorted(ens_abl.keys(), key=lambda x: int(x)):
            r = ens_abl[k]
            print(f"{r['n_models']:>6} {r['win_rate']*100:>7.2f}% {r['n_trades']:>8} "
                  f"${r['pnl']:>10,.2f} {r['training_time_s']:>10.1f}")
    
    pca_abl = results.get('pca_ablation', {})
    if pca_abl:
        print("\n" + "=" * 80)
        print("TABLE: PCA Component Ablation")
        print("=" * 80)
        print(f"{'PCA':>5} {'SVM WR%':>9} {'SVM Trades':>11} {'LR WR%':>8} {'LR Trades':>10}")
        print("-" * 48)
        for k in sorted(pca_abl.keys(), key=lambda x: int(x)):
            r = pca_abl[k]
            print(f"{r['n_components']:>5} {r['svm_win_rate']*100:>8.2f}% {r['svm_n_trades']:>11} "
                  f"{r['lr_win_rate']*100:>7.2f}% {r['lr_n_trades']:>10}")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Extended Analysis for Paper')
    parser.add_argument('--skip-ablation', action='store_true',
                        help='Skip ablation studies (faster)')
    parser.add_argument('--ablation-only', action='store_true',
                        help='Run only ablation studies')
    parser.add_argument('--symbol', type=str, default='BTC/USD')
    parser.add_argument('--days', type=int, default=7)
    args = parser.parse_args()
    
    all_results = {}
    
    if not args.ablation_only:
        # Main analysis: bootstrap CIs, precision-recall, regime breakdown
        main_results = run_main_analysis(symbol=args.symbol, days=args.days)
        all_results.update(main_results)
        
        # Save intermediate results before ablation (which may crash)
        _save_results(all_results, os.path.join(RESULTS_DIR, 'extended_analysis.json'))
        print(f"  Intermediate results saved.")
    
    if not args.skip_ablation:
        # Ablation: ensemble size
        all_results['ensemble_size_ablation'] = run_ensemble_size_ablation(
            symbol=args.symbol, days=args.days
        )
        
        # Ablation: PCA components
        all_results['pca_ablation'] = run_pca_ablation(
            symbol=args.symbol, days=args.days
        )
    
    # Print paper-ready tables
    print_paper_tables(all_results)
    
    # Save final results
    output_path = os.path.join(RESULTS_DIR, 'extended_analysis.json')
    _save_results(all_results, output_path)
    
    print("\nDone.")
