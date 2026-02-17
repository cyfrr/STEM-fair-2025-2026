"""
Compute extended risk-adjusted metrics from paper results.

Uses the same simplified PnL model as experiment.py:
  win  -> +threshold * $1000
  loss -> -threshold * $1000

This allows analytical computation of Sharpe, Sortino, Profit Factor,
and Calmar ratio from the win rates, trade counts, and max drawdowns
already reported in the paper.

Max Drawdown Duration cannot be computed without the actual trade sequence.
"""

import numpy as np
from typing import Dict, Any, Optional


# =============================================================================
# PAPER TABLE 1 DATA (from actual experiment output)
# =============================================================================

THRESHOLD = 0.0014  # DEFAULT_THRESHOLD from preprocessing.py
TRADE_SIZE = 1000   # $1000 per trade (from experiment.py compute_metrics)

PAPER_RESULTS = {
    'Random':   {'win_rate': 0.5347, 'n_trades': 33_981,  'total_pnl': 3_297.00,  'max_drawdown': 4_878.00},
    'LR':       {'win_rate': 0.5584, 'n_trades': 509_845, 'total_pnl': 83_340.60, 'max_drawdown': 1_815.90},
    'LSTM':     {'win_rate': 0.5383, 'n_trades': 544_592, 'total_pnl': 58_366.00, 'max_drawdown': 2_933.10},
    'SVM':      {'win_rate': 0.5520, 'n_trades': 582_264, 'total_pnl': 84_728.00, 'max_drawdown': 3_382.50},
    'EQSVM':    {'win_rate': 0.5882, 'n_trades': 169_451, 'total_pnl': 41_850.20, 'max_drawdown': 2_058.30},
    'QSVM/GRU': {'win_rate': 0.5740, 'n_trades': 350_986, 'total_pnl': 72_696.40, 'max_drawdown': 3_514.20},
}


# =============================================================================
# ANALYTICAL METRIC COMPUTATION
# =============================================================================

def compute_sharpe_analytical(
    win_rate: float,
    threshold: float = THRESHOLD,
    annualization: float = np.sqrt(252)
) -> float:
    """
    Sharpe = mean(r) / std(r) * sqrt(252)

    With binary returns ±threshold:
      mean = threshold * (2*wr - 1)
      std  = 2 * threshold * sqrt(wr * (1 - wr))
    """
    wr = win_rate
    mean_r = threshold * (2 * wr - 1)
    std_r = 2 * threshold * np.sqrt(wr * (1 - wr))
    if std_r == 0:
        return float('inf') if mean_r > 0 else 0.0
    return float(mean_r / std_r * annualization)


def compute_sortino_analytical(
    win_rate: float,
    threshold: float = THRESHOLD,
    annualization: float = np.sqrt(252)
) -> Optional[float]:
    """
    Sortino = mean(r) / downside_dev * sqrt(252)

    downside_dev = sqrt(E[min(r, 0)^2])
    With binary returns: only losses contribute = threshold * sqrt(1 - wr)
    """
    wr = win_rate
    mean_r = threshold * (2 * wr - 1)
    downside_dev = threshold * np.sqrt(1 - wr)
    if downside_dev == 0:
        return None
    return float(mean_r / downside_dev * annualization)


def compute_profit_factor_analytical(win_rate: float) -> Optional[float]:
    """
    Profit Factor = gross_profit / gross_loss = n_wins / n_losses = wr / (1 - wr)
    (when all wins and losses are equal magnitude)
    """
    if win_rate >= 1.0:
        return None
    return float(win_rate / (1 - win_rate))


def compute_calmar_ratio(
    total_pnl: float,
    max_drawdown: float,
) -> Optional[float]:
    """
    Calmar = annualized_return / max_drawdown
    Test period ≈ 1 year (2025), so annualized_return ≈ total_pnl.
    """
    if max_drawdown == 0:
        return None
    return float(total_pnl / max_drawdown)


def compute_all_extended(data: Dict[str, Any]) -> Dict[str, Any]:
    """Compute all extended metrics for one model."""
    wr = data['win_rate']
    return {
        'sharpe_ratio': compute_sharpe_analytical(wr),
        'sortino_ratio': compute_sortino_analytical(wr),
        'profit_factor': compute_profit_factor_analytical(wr),
        'calmar_ratio': compute_calmar_ratio(data['total_pnl'], data['max_drawdown']),
    }


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    print("=" * 80)
    print("EXTENDED RISK-ADJUSTED METRICS (computed from paper TABLE 1 data)")
    print("=" * 80)
    print(f"PnL model: ±{THRESHOLD} × ${TRADE_SIZE} per trade")
    print(f"Annualization: √252 for Sharpe/Sortino, 1× for Calmar (test ≈ 1 year)\n")

    # Compute
    results = {}
    for name, data in PAPER_RESULTS.items():
        results[name] = compute_all_extended(data)

    # Print table header
    models = list(PAPER_RESULTS.keys())
    header = f"{'Metric':<20}" + "".join(f"{m:>12}" for m in models)
    print(header)
    print("-" * len(header))

    # Sharpe
    row = f"{'Sharpe Ratio':<20}"
    for m in models:
        row += f"{results[m]['sharpe_ratio']:>12.2f}"
    print(row)

    # Sortino
    row = f"{'Sortino Ratio':<20}"
    for m in models:
        v = results[m]['sortino_ratio']
        row += f"{v:>12.2f}" if v is not None else f"{'N/A':>12}"
    print(row)

    # Profit Factor
    row = f"{'Profit Factor':<20}"
    for m in models:
        v = results[m]['profit_factor']
        row += f"{v:>12.3f}" if v is not None else f"{'N/A':>12}"
    print(row)

    # Calmar
    row = f"{'Calmar Ratio':<20}"
    for m in models:
        v = results[m]['calmar_ratio']
        row += f"{v:>12.2f}" if v is not None else f"{'N/A':>12}"
    print(row)

    # Markdown table for paper
    print("\n\nMARKDOWN TABLE (copy to paper.md TABLE 3):")
    print("-" * 80)
    print("| Metric | " + " | ".join(models) + " |")
    print("| :---- | " + " | ".join([":----"] * len(models)) + " |")

    row = "| **Sharpe Ratio** |"
    for m in models:
        row += f" {results[m]['sharpe_ratio']:.2f} |"
    print(row)

    row = "| **Sortino Ratio** |"
    for m in models:
        v = results[m]['sortino_ratio']
        row += f" {v:.2f} |" if v is not None else " N/A |"
    print(row)

    row = "| **Profit Factor** |"
    for m in models:
        v = results[m]['profit_factor']
        row += f" {v:.3f} |" if v is not None else " N/A |"
    print(row)

    row = "| **Calmar Ratio** |"
    for m in models:
        v = results[m]['calmar_ratio']
        row += f" {v:.2f} |" if v is not None else " N/A |"
    print(row)

    print("\nNote: Max DD Duration requires the actual trade sequence and cannot")
    print("be computed analytically. Re-run experiment.py to obtain this metric.")
