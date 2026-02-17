"""
Vectorized backtesting engine for evaluating trading models.

This module provides:
- Trade simulation with configurable TP/SL
- Performance metrics: Win Rate, Total PnL, Average PnL, Max Drawdown
- Statistical comparison: Two-Proportion Z-Test, Cohen's h effect size
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass
from scipy import stats
from numba import njit
from tqdm import tqdm

# Track if JIT warmup has been done
_JIT_WARMED_UP = False


# =============================================================================
# CONSTANTS
# =============================================================================

DEFAULT_TP_PCT = 0.03  # 3% take profit
DEFAULT_SL_PCT = 0.03  # 3% stop loss
DEFAULT_QUANTITY = 1


@njit(cache=True)
def _simulate_trades_numba(
    entry_indices: np.ndarray,
    prices: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    date_ids: np.ndarray,
    tp_pct: float,
    sl_pct: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    JIT-compiled inner loop for trade simulation.
    
    Returns arrays for: entry_idx, exit_idx, exit_price, pnl_pct, is_win, exit_reason
    exit_reason: 0=EOD, 1=TP, 2=SL
    """
    n = len(prices)
    n_entries = len(entry_indices)
    
    # Pre-allocate output arrays
    out_entry_idx = np.empty(n_entries, dtype=np.int64)
    out_exit_idx = np.empty(n_entries, dtype=np.int64)
    out_exit_price = np.empty(n_entries, dtype=np.float64)
    out_pnl_pct = np.empty(n_entries, dtype=np.float64)
    out_is_win = np.empty(n_entries, dtype=np.bool_)
    out_exit_reason = np.empty(n_entries, dtype=np.int8)  # 0=EOD, 1=TP, 2=SL
    
    valid_count = 0
    
    for i in range(n_entries):
        entry_idx = entry_indices[i]
        entry_price = prices[entry_idx]
        entry_date = date_ids[entry_idx]
        
        if entry_price <= 0:
            continue
        
        tp_target = entry_price * (1.0 + tp_pct)
        sl_target = entry_price * (1.0 - sl_pct)
        
        exit_idx = entry_idx
        exit_price = entry_price
        exit_reason = 0  # EOD
        is_win = False
        
        # Look forward for exit within same day
        for j in range(entry_idx + 1, n):
            if date_ids[j] != entry_date:
                # End of day - exit at last available price
                exit_idx = j - 1
                exit_price = prices[exit_idx]
                pnl_pct = (exit_price - entry_price) / entry_price
                is_win = pnl_pct > 0
                exit_reason = 0  # EOD
                break
            
            future_high = highs[j]
            future_low = lows[j]
            
            tp_hit = future_high >= tp_target
            sl_hit = future_low <= sl_target
            
            if tp_hit and sl_hit:
                # Both hit - conservative: SL first
                exit_idx = j
                exit_price = sl_target
                is_win = False
                exit_reason = 2  # SL
                break
            elif tp_hit:
                exit_idx = j
                exit_price = tp_target
                is_win = True
                exit_reason = 1  # TP
                break
            elif sl_hit:
                exit_idx = j
                exit_price = sl_target
                is_win = False
                exit_reason = 2  # SL
                break
        else:
            # Reached end of data
            exit_idx = n - 1
            exit_price = prices[exit_idx]
            pnl_pct = (exit_price - entry_price) / entry_price
            is_win = pnl_pct > 0
            exit_reason = 0  # EOD
        
        pnl_pct = (exit_price - entry_price) / entry_price
        
        out_entry_idx[valid_count] = entry_idx
        out_exit_idx[valid_count] = exit_idx
        out_exit_price[valid_count] = exit_price
        out_pnl_pct[valid_count] = pnl_pct
        out_is_win[valid_count] = is_win
        out_exit_reason[valid_count] = exit_reason
        valid_count += 1
    
    return (
        out_entry_idx[:valid_count],
        out_exit_idx[:valid_count],
        out_exit_price[:valid_count],
        out_pnl_pct[:valid_count],
        out_is_win[:valid_count],
        out_exit_reason[:valid_count]
    )


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class TradeResult:
    """Result of a single trade."""
    entry_idx: int
    exit_idx: int
    entry_price: float
    exit_price: float
    pnl: float
    pnl_pct: float
    is_win: bool
    exit_reason: str  # 'TP', 'SL', or 'EOD' (end of day)


@dataclass
class BacktestMetrics:
    """Aggregated backtest performance metrics."""
    n_trades: int
    n_wins: int
    n_losses: int
    win_rate: float
    total_pnl: float
    avg_pnl: float
    max_drawdown: float
    max_drawdown_pct: float
    sharpe_ratio: Optional[float]
    profit_factor: Optional[float]


# =============================================================================
# VECTORIZED TRADE SIMULATION
# =============================================================================

def simulate_trades_vectorized(
    predictions: np.ndarray,
    prices: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    dates: np.ndarray,
    tp_pct: float = DEFAULT_TP_PCT,
    sl_pct: float = DEFAULT_SL_PCT,
    quantity: int = DEFAULT_QUANTITY,
    threshold: float = 0.5
) -> List[TradeResult]:
    """
    Simulate trades based on model predictions using vectorized operations.
    
    Logic Proof:
    ------------
    For each prediction above threshold (Buy signal):
    1. Enter trade at current price
    2. Look forward within same trading day for exit:
       - TP hit: exit at entry * (1 + tp_pct), record win
       - SL hit: exit at entry * (1 - sl_pct), record loss
       - Both hit: assume SL hit first (conservative), record loss
       - Neither by EOD: exit at last price of day, record actual P&L
    
    This matches the labeling logic in preprocessing but returns detailed
    trade information for backtesting analysis.
    
    Args:
        predictions: Model confidence scores of shape (n_samples,)
        prices: Entry prices (e.g., call_close) of shape (n_samples,)
        highs: High prices of shape (n_samples,)
        lows: Low prices of shape (n_samples,)
        dates: Trading dates of shape (n_samples,)
        tp_pct: Take profit percentage (default: 3%)
        sl_pct: Stop loss percentage (default: 3%)
        quantity: Number of contracts per trade (default: 1)
        threshold: Prediction threshold for Buy signal (default: 0.5)
        
    Returns:
        List of TradeResult objects for each executed trade
    """
    # Find all entry signals
    entry_mask = predictions >= threshold
    entry_indices = np.where(entry_mask)[0].astype(np.int64)
    
    if len(entry_indices) == 0:
        return []
    
    # Convert dates to integer IDs for numba compatibility
    unique_dates, date_ids = np.unique(dates, return_inverse=True)
    date_ids = date_ids.astype(np.int64)
    
    # Run JIT-compiled simulation
    global _JIT_WARMED_UP
    if not _JIT_WARMED_UP:
        print("  [Numba] JIT compiling trade simulator (one-time)...")
    
    exit_reason_map = {0: 'EOD', 1: 'TP', 2: 'SL'}
    
    (out_entry_idx, out_exit_idx, out_exit_price, 
     out_pnl_pct, out_is_win, out_exit_reason) = _simulate_trades_numba(
        entry_indices=entry_indices,
        prices=prices.astype(np.float64),
        highs=highs.astype(np.float64),
        lows=lows.astype(np.float64),
        date_ids=date_ids,
        tp_pct=tp_pct,
        sl_pct=sl_pct
    )
    
    if not _JIT_WARMED_UP:
        print("  [Numba] JIT compilation complete.")
        _JIT_WARMED_UP = True
    
    # Build TradeResult objects from arrays
    trades = []
    for i in range(len(out_entry_idx)):
        entry_idx = int(out_entry_idx[i])
        entry_price = prices[entry_idx]
        exit_price = out_exit_price[i]
        pnl_pct = out_pnl_pct[i]
        pnl = (exit_price - entry_price) * quantity
        
        trades.append(TradeResult(
            entry_idx=entry_idx,
            exit_idx=int(out_exit_idx[i]),
            entry_price=entry_price,
            exit_price=exit_price,
            pnl=pnl,
            pnl_pct=pnl_pct,
            is_win=bool(out_is_win[i]),
            exit_reason=exit_reason_map[out_exit_reason[i]]
        ))
    
    return trades


def calculate_metrics(trades: List[TradeResult]) -> BacktestMetrics:
    """
    Calculate backtest performance metrics from trade results.
    
    Logic Proof:
    ------------
    Metrics calculated:
    - Win Rate = n_wins / n_trades
    - Total PnL = sum of all trade P&Ls
    - Avg PnL = mean of all trade P&Ls
    - Max Drawdown = largest peak-to-trough decline in cumulative P&L
    - Sharpe Ratio = mean(returns) / std(returns) * sqrt(252) (annualized)
    - Profit Factor = sum(winning trades) / abs(sum(losing trades))
    
    Args:
        trades: List of TradeResult objects
        
    Returns:
        BacktestMetrics dataclass with all calculated metrics
    """
    if not trades:
        return BacktestMetrics(
            n_trades=0,
            n_wins=0,
            n_losses=0,
            win_rate=0.0,
            total_pnl=0.0,
            avg_pnl=0.0,
            max_drawdown=0.0,
            max_drawdown_pct=0.0,
            sharpe_ratio=None,
            profit_factor=None
        )
    
    # Extract P&Ls
    pnls = np.array([t.pnl for t in trades])
    pnl_pcts = np.array([t.pnl_pct for t in trades])
    wins = np.array([t.is_win for t in trades])
    
    n_trades = len(trades)
    n_wins = int(np.sum(wins))
    n_losses = n_trades - n_wins
    
    # Win rate
    win_rate = n_wins / n_trades if n_trades > 0 else 0.0
    
    # P&L metrics
    total_pnl = float(np.sum(pnls))
    avg_pnl = float(np.mean(pnls))
    
    # Max drawdown calculation
    cumulative_pnl = np.cumsum(pnls)
    running_max = np.maximum.accumulate(cumulative_pnl)
    drawdowns = running_max - cumulative_pnl
    max_drawdown = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0
    
    # Max drawdown percentage (relative to peak)
    max_dd_idx = np.argmax(drawdowns) if len(drawdowns) > 0 else 0
    peak_at_max_dd = running_max[max_dd_idx] if len(running_max) > 0 else 0.0
    max_drawdown_pct = (max_drawdown / peak_at_max_dd) if peak_at_max_dd > 0 else 0.0
    
    # Sharpe ratio (using percentage returns)
    if len(pnl_pcts) > 1 and np.std(pnl_pcts) > 0:
        sharpe_ratio = float(np.mean(pnl_pcts) / np.std(pnl_pcts) * np.sqrt(252))
    else:
        sharpe_ratio = None
    
    # Profit factor
    gross_profit = float(np.sum(pnls[pnls > 0]))
    gross_loss = float(np.abs(np.sum(pnls[pnls < 0])))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else None
    
    return BacktestMetrics(
        n_trades=n_trades,
        n_wins=n_wins,
        n_losses=n_losses,
        win_rate=win_rate,
        total_pnl=total_pnl,
        avg_pnl=avg_pnl,
        max_drawdown=max_drawdown,
        max_drawdown_pct=max_drawdown_pct,
        sharpe_ratio=sharpe_ratio,
        profit_factor=profit_factor
    )


# =============================================================================
# BACKTESTING ENGINE
# =============================================================================

class BacktestEngine:
    """
    Vectorized backtesting engine for evaluating trading models.
    
    Logic Proof:
    ------------
    The engine takes model predictions and price data, simulates trades
    with configurable TP/SL, and calculates comprehensive performance metrics.
    
    Key constraints from the paper:
    - Per-trade quantity = 1
    - TP = 3%, SL = 3%
    - Same-day exit only (0DTE options)
    
    Attributes:
        tp_pct: Take profit percentage
        sl_pct: Stop loss percentage
        quantity: Contracts per trade
    """
    
    def __init__(
        self,
        tp_pct: float = DEFAULT_TP_PCT,
        sl_pct: float = DEFAULT_SL_PCT,
        quantity: int = DEFAULT_QUANTITY
    ) -> None:
        """
        Initialize the backtesting engine.
        
        Args:
            tp_pct: Take profit percentage (default: 3%)
            sl_pct: Stop loss percentage (default: 3%)
            quantity: Per-trade quantity (default: 1)
        """
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.quantity = quantity
    
    def run(
        self,
        predictions: np.ndarray,
        df: pd.DataFrame,
        price_col: str = 'call_close',
        high_col: str = 'call_high',
        low_col: str = 'call_low',
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Run backtest on predictions and price data.
        
        Args:
            predictions: Model confidence scores of shape (n_samples,)
            df: DataFrame with price data (must have 'time' column)
            price_col: Column for entry/exit prices
            high_col: Column for high prices (TP detection)
            low_col: Column for low prices (SL detection)
            threshold: Prediction threshold for Buy signal
            
        Returns:
            Dictionary with:
            - 'metrics': BacktestMetrics object
            - 'trades': List of TradeResult objects
            - 'equity_curve': Cumulative P&L array
        """
        # Extract arrays
        prices = df[price_col].values
        highs = df[high_col].values
        lows = df[low_col].values
        dates = df['time'].dt.date.values
        
        # Validate shapes
        if len(predictions) != len(prices):
            raise ValueError(
                f"predictions length ({len(predictions)}) must match "
                f"data length ({len(prices)})"
            )
        
        # Simulate trades
        trades = simulate_trades_vectorized(
            predictions=predictions,
            prices=prices,
            highs=highs,
            lows=lows,
            dates=dates,
            tp_pct=self.tp_pct,
            sl_pct=self.sl_pct,
            quantity=self.quantity,
            threshold=threshold
        )
        
        # Calculate metrics
        metrics = calculate_metrics(trades)
        
        # Build equity curve
        pnls = [t.pnl for t in trades]
        equity_curve = np.cumsum(pnls) if pnls else np.array([0.0])
        
        return {
            'metrics': metrics,
            'trades': trades,
            'equity_curve': equity_curve
        }
    
    def run_multiple(
        self,
        model_predictions: Dict[str, np.ndarray],
        df: pd.DataFrame,
        price_col: str = 'call_close',
        threshold: float = 0.5
    ) -> Dict[str, Dict[str, Any]]:
        """
        Run backtest for multiple models.
        
        Args:
            model_predictions: Dict mapping model names to prediction arrays
            df: DataFrame with price data
            price_col: Column for entry/exit prices
            threshold: Prediction threshold
            
        Returns:
            Dict mapping model names to backtest results
        """
        results = {}
        for model_name, predictions in model_predictions.items():
            results[model_name] = self.run(
                predictions=predictions,
                df=df,
                price_col=price_col,
                threshold=threshold
            )
        return results


# =============================================================================
# STATISTICAL COMPARISON FUNCTIONS
# =============================================================================

def two_proportion_z_test(
    n1_success: int,
    n1_total: int,
    n2_success: int,
    n2_total: int
) -> Tuple[float, float]:
    """
    Perform Two-Proportion Z-Test to compare win rates.
    
    Logic Proof:
    ------------
    The Two-Proportion Z-Test tests whether two population proportions
    are significantly different. Used in the paper to compare EQSVM
    win rate against Random baseline.
    
    H0: p1 = p2 (proportions are equal)
    H1: p1 ≠ p2 (proportions are different)
    
    Z = (p1 - p2) / sqrt(p_pooled * (1 - p_pooled) * (1/n1 + 1/n2))
    
    where p_pooled = (x1 + x2) / (n1 + n2)
    
    Args:
        n1_success: Number of wins for model 1 (experimental)
        n1_total: Total trades for model 1
        n2_success: Number of wins for model 2 (control/random)
        n2_total: Total trades for model 2
        
    Returns:
        Tuple of (z_statistic, p_value)
    """
    if n1_total == 0 or n2_total == 0:
        return 0.0, 1.0
    
    # Sample proportions
    p1 = n1_success / n1_total
    p2 = n2_success / n2_total
    
    # Pooled proportion
    p_pooled = (n1_success + n2_success) / (n1_total + n2_total)
    
    # Standard error
    se = np.sqrt(p_pooled * (1 - p_pooled) * (1/n1_total + 1/n2_total))
    
    if se == 0:
        return 0.0, 1.0
    
    # Z statistic
    z_stat = (p1 - p2) / se
    
    # Two-tailed p-value
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    
    return float(z_stat), float(p_value)


def cohens_h(p1: float, p2: float) -> float:
    """
    Calculate Cohen's h effect size for comparing two proportions.
    
    Logic Proof:
    ------------
    Cohen's h measures the effect size (practical significance) of the
    difference between two proportions. Used in the paper's results table
    to quantify the magnitude of improvement over random baseline.
    
    h = 2 * arcsin(sqrt(p1)) - 2 * arcsin(sqrt(p2))
    
    Interpretation (Cohen's conventions):
    - |h| < 0.2: Small effect
    - 0.2 ≤ |h| < 0.5: Small-to-medium effect
    - 0.5 ≤ |h| < 0.8: Medium-to-large effect
    - |h| ≥ 0.8: Large effect
    
    Args:
        p1: Proportion for experimental group (e.g., EQSVM win rate)
        p2: Proportion for control group (e.g., Random win rate)
        
    Returns:
        Cohen's h effect size
    """
    # Clamp proportions to valid range
    p1 = np.clip(p1, 0.0, 1.0)
    p2 = np.clip(p2, 0.0, 1.0)
    
    # Arcsine transformation
    phi1 = 2 * np.arcsin(np.sqrt(p1))
    phi2 = 2 * np.arcsin(np.sqrt(p2))
    
    return float(phi1 - phi2)


def interpret_cohens_h(h: float) -> str:
    """
    Interpret Cohen's h effect size.
    
    Args:
        h: Cohen's h value
        
    Returns:
        String interpretation of effect size
    """
    abs_h = abs(h)
    if abs_h < 0.2:
        return "negligible"
    elif abs_h < 0.5:
        return "small"
    elif abs_h < 0.8:
        return "medium"
    else:
        return "large"


def compare_models(
    experimental_metrics: BacktestMetrics,
    control_metrics: BacktestMetrics,
    experimental_name: str = "EQSVM",
    control_name: str = "Random"
) -> Dict[str, Any]:
    """
    Compare experimental model against control using statistical tests.
    
    This implements the comparison methodology from the paper's results table,
    comparing EQSVM (or other models) against the Random baseline.
    
    Args:
        experimental_metrics: BacktestMetrics for experimental model
        control_metrics: BacktestMetrics for control model (Random)
        experimental_name: Name of experimental model
        control_name: Name of control model
        
    Returns:
        Dictionary with comparison statistics
    """
    # Two-Proportion Z-Test
    z_stat, p_value = two_proportion_z_test(
        n1_success=experimental_metrics.n_wins,
        n1_total=experimental_metrics.n_trades,
        n2_success=control_metrics.n_wins,
        n2_total=control_metrics.n_trades
    )
    
    # Cohen's h effect size
    h = cohens_h(
        p1=experimental_metrics.win_rate,
        p2=control_metrics.win_rate
    )
    h_interpretation = interpret_cohens_h(h)
    
    # Win rate difference
    win_rate_diff = experimental_metrics.win_rate - control_metrics.win_rate
    win_rate_diff_pct = win_rate_diff * 100
    
    # P&L comparison
    pnl_diff = experimental_metrics.total_pnl - control_metrics.total_pnl
    
    # Statistical significance
    is_significant = p_value < 0.05
    
    return {
        'experimental_name': experimental_name,
        'control_name': control_name,
        'experimental_win_rate': experimental_metrics.win_rate,
        'control_win_rate': control_metrics.win_rate,
        'win_rate_difference': win_rate_diff,
        'win_rate_difference_pct': win_rate_diff_pct,
        'z_statistic': z_stat,
        'p_value': p_value,
        'cohens_h': h,
        'effect_size': h_interpretation,
        'is_significant': is_significant,
        'pnl_difference': pnl_diff,
        'experimental_total_pnl': experimental_metrics.total_pnl,
        'control_total_pnl': control_metrics.total_pnl
    }


def generate_comparison_table(
    model_results: Dict[str, Dict[str, Any]],
    control_name: str = "Random"
) -> pd.DataFrame:
    """
    Generate a comparison table like the paper's results table.
    
    Args:
        model_results: Dict from BacktestEngine.run_multiple()
        control_name: Name of the control/baseline model
        
    Returns:
        DataFrame with comparison statistics for all models
    """
    if control_name not in model_results:
        raise ValueError(f"Control model '{control_name}' not in results")
    
    control_metrics = model_results[control_name]['metrics']
    
    rows = []
    for model_name, result in model_results.items():
        metrics = result['metrics']
        
        if model_name == control_name:
            # Control model row
            rows.append({
                'Model': model_name,
                'N Trades': metrics.n_trades,
                'Win Rate (%)': metrics.win_rate * 100,
                'Total PnL': metrics.total_pnl,
                'Avg PnL': metrics.avg_pnl,
                'Max Drawdown': metrics.max_drawdown,
                'Z-Stat': '-',
                'p-value': '-',
                "Cohen's h": '-',
                'Effect Size': '-',
                'Significant': '-'
            })
        else:
            # Experimental model row
            comparison = compare_models(
                experimental_metrics=metrics,
                control_metrics=control_metrics,
                experimental_name=model_name,
                control_name=control_name
            )
            
            rows.append({
                'Model': model_name,
                'N Trades': metrics.n_trades,
                'Win Rate (%)': metrics.win_rate * 100,
                'Total PnL': metrics.total_pnl,
                'Avg PnL': metrics.avg_pnl,
                'Max Drawdown': metrics.max_drawdown,
                'Z-Stat': comparison['z_statistic'],
                'p-value': comparison['p_value'],
                "Cohen's h": comparison['cohens_h'],
                'Effect Size': comparison['effect_size'],
                'Significant': 'Yes' if comparison['is_significant'] else 'No'
            })
    
    return pd.DataFrame(rows)


# =============================================================================
# EXTENDED ANALYSIS FUNCTIONS
# =============================================================================

def bootstrap_win_rate_ci(
    trades: List[TradeResult],
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    seed: int = 42
) -> Tuple[float, float, float]:
    """
    Compute bootstrap confidence interval for win rate.
    
    Logic Proof:
    ------------
    Bootstrap resampling draws n_bootstrap samples (with replacement) from
    the trade outcomes, computes the win rate for each resample, and returns
    the percentile-based confidence interval. This is non-parametric and
    makes no distributional assumptions about the win rate estimator.
    
    Args:
        trades: List of TradeResult objects
        n_bootstrap: Number of bootstrap resamples (default: 10000)
        confidence: Confidence level (default: 0.95 for 95% CI)
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (point_estimate, ci_lower, ci_upper)
    """
    if not trades:
        return 0.0, 0.0, 0.0
    
    np.random.seed(seed)
    
    # Vectorized: extract win/loss as 0/1 array
    outcomes = np.array([1.0 if t.is_win else 0.0 for t in trades])
    n = len(outcomes)
    
    # Shape: (n_bootstrap, n) — each row is a bootstrap resample
    resample_indices = np.random.randint(0, n, size=(n_bootstrap, n))
    bootstrap_win_rates = outcomes[resample_indices].mean(axis=1)
    
    alpha = 1.0 - confidence
    ci_lower = float(np.percentile(bootstrap_win_rates, 100 * alpha / 2))
    ci_upper = float(np.percentile(bootstrap_win_rates, 100 * (1 - alpha / 2)))
    point_estimate = float(np.mean(outcomes))
    
    return point_estimate, ci_lower, ci_upper


def compute_sortino_ratio(
    trades: List[TradeResult],
    annualization_factor: float = np.sqrt(252)
) -> Optional[float]:
    """
    Compute annualized Sortino ratio from trade results.
    
    Logic Proof:
    ------------
    Sortino ratio = mean(returns) / downside_deviation * sqrt(252)
    
    Unlike Sharpe ratio which penalizes all volatility equally, Sortino
    only penalizes downside volatility (negative returns). This is more
    appropriate for trading strategies where upside volatility is desirable.
    
    Downside deviation = sqrt(mean(min(r_i, 0)^2))
    
    Args:
        trades: List of TradeResult objects
        annualization_factor: Scaling factor (default: sqrt(252) for daily)
        
    Returns:
        Annualized Sortino ratio, or None if insufficient data
    """
    if len(trades) < 2:
        return None
    
    pnl_pcts = np.array([t.pnl_pct for t in trades])
    mean_return = np.mean(pnl_pcts)
    
    # Downside deviation: std of negative returns only
    downside_returns = np.minimum(pnl_pcts, 0.0)
    downside_deviation = np.sqrt(np.mean(downside_returns ** 2))
    
    if downside_deviation == 0:
        return None
    
    return float(mean_return / downside_deviation * annualization_factor)


def compute_calmar_ratio(
    trades: List[TradeResult],
    annualization_factor: float = 252.0
) -> Optional[float]:
    """
    Compute Calmar ratio from trade results.
    
    Logic Proof:
    ------------
    Calmar ratio = annualized_return / max_drawdown
    
    Measures return relative to worst-case drawdown. Higher is better.
    Useful for evaluating tail risk relative to expected returns.
    
    Args:
        trades: List of TradeResult objects
        annualization_factor: Trading days per year (default: 252)
        
    Returns:
        Calmar ratio, or None if max drawdown is zero
    """
    if not trades:
        return None
    
    pnls = np.array([t.pnl for t in trades])
    cumulative_pnl = np.cumsum(pnls)
    
    # Max drawdown
    running_max = np.maximum.accumulate(cumulative_pnl)
    drawdowns = running_max - cumulative_pnl
    max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0
    
    if max_dd == 0:
        return None
    
    total_return = float(cumulative_pnl[-1])
    return float(total_return / max_dd)


def compute_max_drawdown_duration(
    trades: List[TradeResult]
) -> int:
    """
    Compute maximum drawdown duration in number of trades.
    
    Logic Proof:
    ------------
    Drawdown duration is the number of trades between a peak in cumulative
    P&L and recovery back to that peak level. The maximum drawdown duration
    is the longest such period, indicating the worst recovery time.
    
    Args:
        trades: List of TradeResult objects
        
    Returns:
        Maximum drawdown duration in number of trades (0 if no trades)
    """
    if not trades:
        return 0
    
    pnls = np.array([t.pnl for t in trades])
    cumulative_pnl = np.cumsum(pnls)
    running_max = np.maximum.accumulate(cumulative_pnl)
    
    # Track duration of each drawdown period
    max_duration = 0
    current_duration = 0
    
    for i in range(len(cumulative_pnl)):
        if cumulative_pnl[i] < running_max[i]:
            current_duration += 1
            max_duration = max(max_duration, current_duration)
        else:
            current_duration = 0
    
    return max_duration


def compute_extended_metrics(
    trades: List[TradeResult],
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Compute all extended analysis metrics for a set of trades.
    
    Combines bootstrap CI, Sortino ratio, Calmar ratio, and max drawdown
    duration into a single summary dictionary. Designed to supplement the
    existing BacktestMetrics with additional risk-adjusted metrics.
    
    Args:
        trades: List of TradeResult objects
        n_bootstrap: Number of bootstrap resamples for CI
        confidence: Confidence level for CI
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary with keys:
        - win_rate_ci: (point, lower, upper) tuple
        - sortino_ratio: float or None
        - calmar_ratio: float or None
        - max_dd_duration: int (trades)
    """
    wr_point, wr_lower, wr_upper = bootstrap_win_rate_ci(
        trades, n_bootstrap=n_bootstrap, confidence=confidence, seed=seed
    )
    
    return {
        'win_rate_ci': (wr_point, wr_lower, wr_upper),
        'sortino_ratio': compute_sortino_ratio(trades),
        'calmar_ratio': compute_calmar_ratio(trades),
        'max_dd_duration': compute_max_drawdown_duration(trades),
    }


# =============================================================================
# RANDOM BASELINE MODEL
# =============================================================================

def generate_random_predictions(
    n_samples: int,
    buy_probability: float = 0.05,
    seed: int = 42
) -> np.ndarray:
    """
    Generate random predictions for baseline comparison.
    
    Args:
        n_samples: Number of predictions to generate
        buy_probability: Probability of generating a Buy signal
        seed: Random seed for reproducibility
        
    Returns:
        Array of random predictions (0 or 1)
    """
    np.random.seed(seed)
    return (np.random.rand(n_samples) < buy_probability).astype(np.float64)
