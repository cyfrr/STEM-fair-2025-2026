"""
Unit tests for the backtesting engine.
"""

import pytest
import numpy as np
import pandas as pd

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtesting import (
    TradeResult,
    BacktestMetrics,
    simulate_trades_vectorized,
    calculate_metrics,
    BacktestEngine,
    two_proportion_z_test,
    cohens_h,
    interpret_cohens_h,
    compare_models,
    generate_comparison_table,
    generate_random_predictions,
    bootstrap_win_rate_ci,
    compute_sortino_ratio,
    compute_calmar_ratio,
    compute_max_drawdown_duration,
    compute_extended_metrics,
    DEFAULT_TP_PCT,
    DEFAULT_SL_PCT
)


def create_mock_price_data(
    n_samples: int = 100,
    base_price: float = 100.0,
    seed: int = 42
) -> pd.DataFrame:
    """Create mock price data for testing."""
    np.random.seed(seed)
    
    # Generate dates (multiple trading days)
    dates = pd.date_range('2025-01-02', periods=n_samples, freq='5min')
    
    # Generate prices with some volatility
    returns = np.random.randn(n_samples) * 0.01
    prices = base_price * np.cumprod(1 + returns)
    
    # Generate high/low around close
    highs = prices * (1 + np.abs(np.random.randn(n_samples) * 0.02))
    lows = prices * (1 - np.abs(np.random.randn(n_samples) * 0.02))
    
    return pd.DataFrame({
        'time': dates,
        'call_close': prices,
        'call_high': highs,
        'call_low': lows
    })


# =============================================================================
# TRADE SIMULATION TESTS
# =============================================================================

class TestSimulateTradesVectorized:
    
    def test_returns_list_of_trades(self):
        df = create_mock_price_data(n_samples=50)
        predictions = np.ones(50) * 0.8  # All buy signals
        
        trades = simulate_trades_vectorized(
            predictions=predictions,
            prices=df['call_close'].values,
            highs=df['call_high'].values,
            lows=df['call_low'].values,
            dates=df['time'].dt.date.values
        )
        
        assert isinstance(trades, list)
        assert all(isinstance(t, TradeResult) for t in trades)
    
    def test_no_trades_below_threshold(self):
        df = create_mock_price_data(n_samples=50)
        predictions = np.ones(50) * 0.3  # Below threshold
        
        trades = simulate_trades_vectorized(
            predictions=predictions,
            prices=df['call_close'].values,
            highs=df['call_high'].values,
            lows=df['call_low'].values,
            dates=df['time'].dt.date.values,
            threshold=0.5
        )
        
        assert len(trades) == 0
    
    def test_trade_has_valid_pnl(self):
        df = create_mock_price_data(n_samples=50)
        predictions = np.array([0.9] + [0.0] * 49)  # One trade
        
        trades = simulate_trades_vectorized(
            predictions=predictions,
            prices=df['call_close'].values,
            highs=df['call_high'].values,
            lows=df['call_low'].values,
            dates=df['time'].dt.date.values
        )
        
        if len(trades) > 0:
            trade = trades[0]
            expected_pnl = trade.exit_price - trade.entry_price
            assert np.isclose(trade.pnl, expected_pnl)
    
    def test_tp_exit_is_win(self):
        # Create data where TP will definitely hit
        n = 20
        dates = pd.date_range('2025-01-02', periods=n, freq='5min')
        prices = np.array([100.0] * n)
        highs = np.array([100.0] + [110.0] * (n-1))  # High enough to hit 3% TP
        lows = np.array([100.0] * n)
        predictions = np.array([0.9] + [0.0] * (n-1))
        
        trades = simulate_trades_vectorized(
            predictions=predictions,
            prices=prices,
            highs=highs,
            lows=lows,
            dates=dates.date,
            tp_pct=0.03
        )
        
        assert len(trades) == 1
        assert trades[0].is_win is True
        assert trades[0].exit_reason == 'TP'
    
    def test_sl_exit_is_loss(self):
        # Create data where SL will definitely hit
        n = 20
        dates = pd.date_range('2025-01-02', periods=n, freq='5min')
        prices = np.array([100.0] * n)
        highs = np.array([100.0] * n)
        lows = np.array([100.0] + [90.0] * (n-1))  # Low enough to hit 3% SL
        predictions = np.array([0.9] + [0.0] * (n-1))
        
        trades = simulate_trades_vectorized(
            predictions=predictions,
            prices=prices,
            highs=highs,
            lows=lows,
            dates=dates.date,
            sl_pct=0.03
        )
        
        assert len(trades) == 1
        assert trades[0].is_win is False
        assert trades[0].exit_reason == 'SL'


# =============================================================================
# METRICS CALCULATION TESTS
# =============================================================================

class TestCalculateMetrics:
    
    def test_empty_trades_returns_zeros(self):
        metrics = calculate_metrics([])
        
        assert metrics.n_trades == 0
        assert metrics.win_rate == 0.0
        assert metrics.total_pnl == 0.0
    
    def test_all_wins(self):
        trades = [
            TradeResult(0, 1, 100.0, 103.0, 3.0, 0.03, True, 'TP'),
            TradeResult(2, 3, 100.0, 103.0, 3.0, 0.03, True, 'TP'),
        ]
        
        metrics = calculate_metrics(trades)
        
        assert metrics.n_trades == 2
        assert metrics.n_wins == 2
        assert metrics.win_rate == 1.0
    
    def test_all_losses(self):
        trades = [
            TradeResult(0, 1, 100.0, 97.0, -3.0, -0.03, False, 'SL'),
            TradeResult(2, 3, 100.0, 97.0, -3.0, -0.03, False, 'SL'),
        ]
        
        metrics = calculate_metrics(trades)
        
        assert metrics.n_trades == 2
        assert metrics.n_losses == 2
        assert metrics.win_rate == 0.0
    
    def test_mixed_results(self):
        trades = [
            TradeResult(0, 1, 100.0, 103.0, 3.0, 0.03, True, 'TP'),
            TradeResult(2, 3, 100.0, 97.0, -3.0, -0.03, False, 'SL'),
            TradeResult(4, 5, 100.0, 103.0, 3.0, 0.03, True, 'TP'),
            TradeResult(6, 7, 100.0, 97.0, -3.0, -0.03, False, 'SL'),
        ]
        
        metrics = calculate_metrics(trades)
        
        assert metrics.n_trades == 4
        assert metrics.n_wins == 2
        assert metrics.n_losses == 2
        assert metrics.win_rate == 0.5
        assert metrics.total_pnl == 0.0
        assert metrics.avg_pnl == 0.0
    
    def test_max_drawdown_calculation(self):
        # Sequence: +3, -3, -3, +3 -> cumulative: 3, 0, -3, 0
        # Peak at 3, trough at -3, drawdown = 6
        trades = [
            TradeResult(0, 1, 100.0, 103.0, 3.0, 0.03, True, 'TP'),
            TradeResult(2, 3, 100.0, 97.0, -3.0, -0.03, False, 'SL'),
            TradeResult(4, 5, 100.0, 97.0, -3.0, -0.03, False, 'SL'),
            TradeResult(6, 7, 100.0, 103.0, 3.0, 0.03, True, 'TP'),
        ]
        
        metrics = calculate_metrics(trades)
        
        assert metrics.max_drawdown == 6.0


# =============================================================================
# BACKTEST ENGINE TESTS
# =============================================================================

class TestBacktestEngine:
    
    def test_init_default_params(self):
        engine = BacktestEngine()
        
        assert engine.tp_pct == DEFAULT_TP_PCT
        assert engine.sl_pct == DEFAULT_SL_PCT
        assert engine.quantity == 1
    
    def test_init_custom_params(self):
        engine = BacktestEngine(tp_pct=0.05, sl_pct=0.02, quantity=10)
        
        assert engine.tp_pct == 0.05
        assert engine.sl_pct == 0.02
        assert engine.quantity == 10
    
    def test_run_returns_expected_keys(self):
        engine = BacktestEngine()
        df = create_mock_price_data(n_samples=50)
        predictions = np.random.rand(50)
        
        result = engine.run(predictions, df)
        
        assert 'metrics' in result
        assert 'trades' in result
        assert 'equity_curve' in result
    
    def test_run_raises_on_length_mismatch(self):
        engine = BacktestEngine()
        df = create_mock_price_data(n_samples=50)
        predictions = np.random.rand(30)  # Wrong length
        
        with pytest.raises(ValueError, match="length"):
            engine.run(predictions, df)
    
    def test_run_multiple_returns_all_models(self):
        engine = BacktestEngine()
        df = create_mock_price_data(n_samples=50)
        
        model_predictions = {
            'Model_A': np.random.rand(50),
            'Model_B': np.random.rand(50),
            'Random': np.random.rand(50)
        }
        
        results = engine.run_multiple(model_predictions, df)
        
        assert 'Model_A' in results
        assert 'Model_B' in results
        assert 'Random' in results


# =============================================================================
# STATISTICAL COMPARISON TESTS
# =============================================================================

class TestTwoProportionZTest:
    
    def test_identical_proportions(self):
        z_stat, p_value = two_proportion_z_test(50, 100, 50, 100)
        
        assert np.isclose(z_stat, 0.0)
        assert np.isclose(p_value, 1.0)
    
    def test_different_proportions(self):
        z_stat, p_value = two_proportion_z_test(70, 100, 50, 100)
        
        assert z_stat > 0  # First proportion is higher
        assert p_value < 0.05  # Significant difference
    
    def test_handles_zero_totals(self):
        z_stat, p_value = two_proportion_z_test(0, 0, 50, 100)
        
        assert z_stat == 0.0
        assert p_value == 1.0
    
    def test_symmetric(self):
        z1, p1 = two_proportion_z_test(70, 100, 50, 100)
        z2, p2 = two_proportion_z_test(50, 100, 70, 100)
        
        assert np.isclose(z1, -z2)
        assert np.isclose(p1, p2)


class TestCohensH:
    
    def test_identical_proportions(self):
        h = cohens_h(0.5, 0.5)
        
        assert np.isclose(h, 0.0)
    
    def test_positive_when_p1_greater(self):
        h = cohens_h(0.7, 0.5)
        
        assert h > 0
    
    def test_negative_when_p1_smaller(self):
        h = cohens_h(0.3, 0.5)
        
        assert h < 0
    
    def test_handles_extreme_values(self):
        h1 = cohens_h(0.0, 0.5)
        h2 = cohens_h(1.0, 0.5)
        
        assert h1 < 0
        assert h2 > 0
    
    def test_clamps_invalid_proportions(self):
        # Should not raise even with out-of-range values
        h = cohens_h(1.5, -0.5)
        assert np.isfinite(h)


class TestInterpretCohensH:
    
    def test_negligible(self):
        assert interpret_cohens_h(0.1) == "negligible"
        assert interpret_cohens_h(-0.1) == "negligible"
    
    def test_small(self):
        assert interpret_cohens_h(0.3) == "small"
        assert interpret_cohens_h(-0.3) == "small"
    
    def test_medium(self):
        assert interpret_cohens_h(0.6) == "medium"
        assert interpret_cohens_h(-0.6) == "medium"
    
    def test_large(self):
        assert interpret_cohens_h(0.9) == "large"
        assert interpret_cohens_h(-0.9) == "large"


class TestCompareModels:
    
    def test_returns_expected_keys(self):
        exp_metrics = BacktestMetrics(
            n_trades=100, n_wins=60, n_losses=40,
            win_rate=0.6, total_pnl=100.0, avg_pnl=1.0,
            max_drawdown=20.0, max_drawdown_pct=0.1,
            sharpe_ratio=1.5, profit_factor=1.5
        )
        ctrl_metrics = BacktestMetrics(
            n_trades=100, n_wins=50, n_losses=50,
            win_rate=0.5, total_pnl=0.0, avg_pnl=0.0,
            max_drawdown=30.0, max_drawdown_pct=0.15,
            sharpe_ratio=0.0, profit_factor=1.0
        )
        
        comparison = compare_models(exp_metrics, ctrl_metrics)
        
        assert 'z_statistic' in comparison
        assert 'p_value' in comparison
        assert 'cohens_h' in comparison
        assert 'is_significant' in comparison
    
    def test_significant_difference_detected(self):
        exp_metrics = BacktestMetrics(
            n_trades=100, n_wins=70, n_losses=30,
            win_rate=0.7, total_pnl=200.0, avg_pnl=2.0,
            max_drawdown=10.0, max_drawdown_pct=0.05,
            sharpe_ratio=2.0, profit_factor=2.5
        )
        ctrl_metrics = BacktestMetrics(
            n_trades=100, n_wins=50, n_losses=50,
            win_rate=0.5, total_pnl=0.0, avg_pnl=0.0,
            max_drawdown=30.0, max_drawdown_pct=0.15,
            sharpe_ratio=0.0, profit_factor=1.0
        )
        
        comparison = compare_models(exp_metrics, ctrl_metrics)
        
        assert comparison['is_significant'] is True
        assert comparison['cohens_h'] > 0


class TestGenerateComparisonTable:
    
    def test_returns_dataframe(self):
        engine = BacktestEngine()
        df = create_mock_price_data(n_samples=50)
        
        model_predictions = {
            'EQSVM': np.random.rand(50),
            'Random': np.random.rand(50)
        }
        
        results = engine.run_multiple(model_predictions, df)
        table = generate_comparison_table(results, control_name='Random')
        
        assert isinstance(table, pd.DataFrame)
        assert len(table) == 2
    
    def test_raises_without_control(self):
        engine = BacktestEngine()
        df = create_mock_price_data(n_samples=50)
        
        model_predictions = {
            'EQSVM': np.random.rand(50),
        }
        
        results = engine.run_multiple(model_predictions, df)
        
        with pytest.raises(ValueError, match="Control model"):
            generate_comparison_table(results, control_name='Random')


class TestGenerateRandomPredictions:
    
    def test_output_shape(self):
        preds = generate_random_predictions(100)
        
        assert preds.shape == (100,)
    
    def test_reproducibility(self):
        preds1 = generate_random_predictions(100, seed=42)
        preds2 = generate_random_predictions(100, seed=42)
        
        np.testing.assert_array_equal(preds1, preds2)
    
    def test_probability_affects_distribution(self):
        preds_low = generate_random_predictions(1000, buy_probability=0.2, seed=42)
        preds_high = generate_random_predictions(1000, buy_probability=0.8, seed=42)
        
        assert preds_low.mean() < preds_high.mean()


# =============================================================================
# EXTENDED ANALYSIS FUNCTION TESTS
# =============================================================================

def _make_trades(win_pattern: list, pnl_magnitude: float = 30.0) -> list:
    """Helper: create TradeResult list from a win/loss pattern."""
    trades = []
    for i, is_win in enumerate(win_pattern):
        pnl = pnl_magnitude if is_win else -pnl_magnitude
        trades.append(TradeResult(
            entry_idx=i, exit_idx=i+1,
            entry_price=100.0,
            exit_price=100.0 + pnl,
            pnl=pnl,
            pnl_pct=pnl / 100.0,
            is_win=bool(is_win),
            exit_reason='TP' if is_win else 'SL'
        ))
    return trades


class TestBootstrapWinRateCI:
    def test_returns_three_floats(self):
        trades = _make_trades([1, 1, 0, 1, 0, 1, 0, 0, 1, 1])
        point, lo, hi = bootstrap_win_rate_ci(trades)
        assert isinstance(point, float)
        assert isinstance(lo, float)
        assert isinstance(hi, float)

    def test_ci_contains_point_estimate(self):
        trades = _make_trades([1, 1, 0, 1, 0] * 20)
        point, lo, hi = bootstrap_win_rate_ci(trades)
        assert lo <= point <= hi

    def test_perfect_win_rate(self):
        trades = _make_trades([1] * 50)
        point, lo, hi = bootstrap_win_rate_ci(trades)
        assert point == 1.0
        assert lo == 1.0
        assert hi == 1.0

    def test_empty_trades(self):
        point, lo, hi = bootstrap_win_rate_ci([])
        assert point == 0.0 and lo == 0.0 and hi == 0.0

    def test_reproducibility(self):
        trades = _make_trades([1, 0, 1, 0, 1] * 10)
        r1 = bootstrap_win_rate_ci(trades, seed=42)
        r2 = bootstrap_win_rate_ci(trades, seed=42)
        assert r1 == r2


class TestComputeSortinoRatio:
    def test_all_wins_returns_positive(self):
        trades = _make_trades([1] * 20)
        result = compute_sortino_ratio(trades)
        # All positive returns → no downside → None
        assert result is None

    def test_mixed_returns(self):
        trades = _make_trades([1, 0, 1, 1, 0, 1, 0, 1, 1, 0])
        result = compute_sortino_ratio(trades)
        assert result is not None
        assert isinstance(result, float)

    def test_all_losses(self):
        trades = _make_trades([0] * 20)
        result = compute_sortino_ratio(trades)
        assert result is not None
        assert result < 0

    def test_insufficient_data(self):
        trades = _make_trades([1])
        assert compute_sortino_ratio(trades) is None


class TestComputeCalmarRatio:
    def test_positive_return_positive_dd(self):
        # Win, lose, win, win → net positive, has drawdown
        trades = _make_trades([1, 0, 1, 1])
        result = compute_calmar_ratio(trades)
        assert result is not None
        assert result > 0

    def test_empty_trades(self):
        assert compute_calmar_ratio([]) is None

    def test_no_drawdown(self):
        trades = _make_trades([1] * 10)
        # All wins → no drawdown → None
        assert compute_calmar_ratio(trades) is None


class TestComputeMaxDrawdownDuration:
    def test_no_drawdown(self):
        trades = _make_trades([1] * 10)
        assert compute_max_drawdown_duration(trades) == 0

    def test_single_loss_duration(self):
        # Win, lose, win → drawdown lasts 1 trade (the loss), then recovery
        trades = _make_trades([1, 0, 1, 1])
        duration = compute_max_drawdown_duration(trades)
        assert duration >= 1

    def test_extended_drawdown(self):
        # Loss streak creates extended drawdown
        trades = _make_trades([1, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        duration = compute_max_drawdown_duration(trades)
        assert duration >= 4

    def test_empty_trades(self):
        assert compute_max_drawdown_duration([]) == 0


class TestComputeExtendedMetrics:
    def test_returns_all_keys(self):
        trades = _make_trades([1, 0, 1, 1, 0] * 10)
        result = compute_extended_metrics(trades)
        assert 'win_rate_ci' in result
        assert 'sortino_ratio' in result
        assert 'calmar_ratio' in result
        assert 'max_dd_duration' in result

    def test_ci_tuple_has_three_elements(self):
        trades = _make_trades([1, 0, 1, 1, 0] * 10)
        result = compute_extended_metrics(trades)
        assert len(result['win_rate_ci']) == 3


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
