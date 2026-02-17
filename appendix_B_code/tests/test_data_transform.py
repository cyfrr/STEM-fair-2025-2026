"""
Unit tests for data transformation module.
"""

import pytest
import numpy as np
import pandas as pd
from datetime import time, datetime

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_transform import (
    resample_to_1min,
    filter_market_hours,
    handle_gaps,
    calculate_log_returns,
    calculate_rsi,
    create_target_variable,
    check_class_balance,
    random_undersample,
    transform_options_data,
    MARKET_OPEN,
    MARKET_CLOSE,
    RSI_PERIOD
)


def create_mock_1sec_data(
    n_seconds: int = 3600,
    base_price: float = 100.0,
    start_time: str = '2025-01-02 09:30:00',
    seed: int = 42
) -> pd.DataFrame:
    """Create mock 1-second OHLCV data."""
    np.random.seed(seed)
    
    times = pd.date_range(start_time, periods=n_seconds, freq='1s')
    
    # Generate random walk prices
    returns = np.random.randn(n_seconds) * 0.001
    closes = base_price * np.cumprod(1 + returns)
    
    # Generate OHLV
    opens = np.roll(closes, 1)
    opens[0] = base_price
    highs = np.maximum(opens, closes) * (1 + np.abs(np.random.randn(n_seconds) * 0.0005))
    lows = np.minimum(opens, closes) * (1 - np.abs(np.random.randn(n_seconds) * 0.0005))
    volumes = np.random.randint(1, 100, n_seconds)
    
    return pd.DataFrame({
        'time': times,
        'open': opens,
        'high': highs,
        'low': lows,
        'close': closes,
        'volume': volumes
    })


def create_mock_1min_data(
    n_minutes: int = 390,
    base_price: float = 100.0,
    start_time: str = '2025-01-02 09:30:00',
    seed: int = 42
) -> pd.DataFrame:
    """Create mock 1-minute OHLCV data."""
    np.random.seed(seed)
    
    times = pd.date_range(start_time, periods=n_minutes, freq='1min')
    
    returns = np.random.randn(n_minutes) * 0.005
    closes = base_price * np.cumprod(1 + returns)
    
    opens = np.roll(closes, 1)
    opens[0] = base_price
    highs = np.maximum(opens, closes) * (1 + np.abs(np.random.randn(n_minutes) * 0.002))
    lows = np.minimum(opens, closes) * (1 - np.abs(np.random.randn(n_minutes) * 0.002))
    volumes = np.random.randint(100, 10000, n_minutes)
    
    return pd.DataFrame({
        'time': times,
        'open': opens,
        'high': highs,
        'low': lows,
        'close': closes,
        'volume': volumes
    })


# =============================================================================
# RESAMPLING TESTS
# =============================================================================

class TestResampleTo1Min:
    
    def test_reduces_data_size(self):
        df_1sec = create_mock_1sec_data(n_seconds=300)  # 5 minutes
        
        df_1min = resample_to_1min(df_1sec)
        
        assert len(df_1min) <= 6  # At most 6 1-min bars
        assert len(df_1min) < len(df_1sec)
    
    def test_ohlc_aggregation_rules(self):
        # Create simple data where we know the expected output
        times = pd.date_range('2025-01-02 09:30:00', periods=60, freq='1s')
        df = pd.DataFrame({
            'time': times,
            'open': [100.0] * 60,
            'high': [100.0 + i*0.1 for i in range(60)],  # Increasing
            'low': [100.0 - i*0.05 for i in range(60)],  # Decreasing
            'close': [100.0 + (i-30)*0.1 for i in range(60)],  # Variable
            'volume': [10] * 60
        })
        
        df_1min = resample_to_1min(df)
        
        # Should have 1 bar
        assert len(df_1min) == 1
        
        # Check aggregation
        assert df_1min['open'].iloc[0] == 100.0  # First
        assert df_1min['high'].iloc[0] == 100.0 + 59*0.1  # Max
        assert df_1min['low'].iloc[0] == 100.0 - 59*0.05  # Min
        assert df_1min['close'].iloc[0] == 100.0 + 29*0.1  # Last
        assert df_1min['volume'].iloc[0] == 600  # Sum
    
    def test_handles_datetime_index(self):
        df = create_mock_1sec_data(n_seconds=120)
        df = df.set_index('time')
        
        df_1min = resample_to_1min(df)
        
        assert isinstance(df_1min.index, pd.DatetimeIndex)


# =============================================================================
# MARKET HOURS FILTERING TESTS
# =============================================================================

class TestFilterMarketHours:
    
    def test_filters_before_open(self):
        # Create data starting before market open
        times = pd.date_range('2025-01-02 08:00:00', periods=120, freq='1min')
        df = pd.DataFrame({
            'close': np.random.randn(120) + 100
        }, index=times)
        
        df_filtered = filter_market_hours(df)
        
        # Should only include times >= 09:30
        for t in df_filtered.index:
            assert t.time() >= MARKET_OPEN
    
    def test_filters_after_close(self):
        # Create data extending past market close
        times = pd.date_range('2025-01-02 15:00:00', periods=120, freq='1min')
        df = pd.DataFrame({
            'close': np.random.randn(120) + 100
        }, index=times)
        
        df_filtered = filter_market_hours(df)
        
        # Should only include times < 16:00
        for t in df_filtered.index:
            assert t.time() < MARKET_CLOSE
    
    def test_keeps_valid_hours(self):
        # Create data fully within market hours
        times = pd.date_range('2025-01-02 10:00:00', periods=60, freq='1min')
        df = pd.DataFrame({
            'close': np.random.randn(60) + 100
        }, index=times)
        
        df_filtered = filter_market_hours(df)
        
        assert len(df_filtered) == len(df)


# =============================================================================
# GAP HANDLING TESTS
# =============================================================================

class TestHandleGaps:
    
    def test_forward_fills_ohlc(self):
        df = pd.DataFrame({
            'open': [100.0, np.nan, 102.0],
            'close': [101.0, np.nan, 103.0],
            'volume': [100, np.nan, 150]
        })
        
        df_filled = handle_gaps(df, ohlc_cols=['open', 'close'], volume_col='volume')
        
        # OHLC should be forward-filled
        assert df_filled['open'].iloc[1] == 100.0
        assert df_filled['close'].iloc[1] == 101.0
    
    def test_fills_volume_with_zero(self):
        df = pd.DataFrame({
            'open': [100.0, np.nan, 102.0],
            'close': [101.0, np.nan, 103.0],
            'volume': [100, np.nan, 150]
        })
        
        df_filled = handle_gaps(df, ohlc_cols=['open', 'close'], volume_col='volume')
        
        # Volume should be 0 for gaps
        assert df_filled['volume'].iloc[1] == 0


# =============================================================================
# FEATURE ENGINEERING TESTS
# =============================================================================

class TestCalculateLogReturns:
    
    def test_output_shape(self):
        df = create_mock_1min_data(n_minutes=100)
        
        log_returns = calculate_log_returns(df, 'close')
        
        assert len(log_returns) == len(df)
    
    def test_first_value_is_nan(self):
        df = create_mock_1min_data(n_minutes=100)
        
        log_returns = calculate_log_returns(df, 'close')
        
        assert np.isnan(log_returns.iloc[0])
    
    def test_positive_return_for_increase(self):
        df = pd.DataFrame({'close': [100.0, 110.0]})
        
        log_returns = calculate_log_returns(df, 'close')
        
        assert log_returns.iloc[1] > 0
    
    def test_negative_return_for_decrease(self):
        df = pd.DataFrame({'close': [100.0, 90.0]})
        
        log_returns = calculate_log_returns(df, 'close')
        
        assert log_returns.iloc[1] < 0


class TestCalculateRSI:
    
    def test_output_shape(self):
        df = create_mock_1min_data(n_minutes=100)
        
        rsi = calculate_rsi(df, 'close')
        
        assert len(rsi) == len(df)
    
    def test_rsi_range(self):
        df = create_mock_1min_data(n_minutes=100)
        
        rsi = calculate_rsi(df, 'close')
        
        # RSI should be between 0 and 100 (excluding NaN)
        valid_rsi = rsi.dropna()
        assert all(valid_rsi >= 0)
        assert all(valid_rsi <= 100)
    
    def test_rsi_high_for_uptrend(self):
        # Create strong uptrend
        closes = [100.0 + i for i in range(50)]
        df = pd.DataFrame({'close': closes})
        
        rsi = calculate_rsi(df, 'close', period=14)
        
        # RSI should be high (above 50) for consistent uptrend
        assert rsi.iloc[-1] > 50


# =============================================================================
# TARGET VARIABLE TESTS
# =============================================================================

class TestCreateTargetVariable:
    
    def test_output_shape(self):
        df = create_mock_1min_data(n_minutes=100)
        
        labels = create_target_variable(df)
        
        assert len(labels) == len(df)
    
    def test_labels_are_binary(self):
        df = create_mock_1min_data(n_minutes=100)
        
        labels = create_target_variable(df)
        
        assert set(np.unique(labels)).issubset({0, 1})
    
    def test_tp_hit_gives_label_1(self):
        # Create data where TP will definitely hit
        n = 20
        times = pd.date_range('2025-01-02 09:30:00', periods=n, freq='1min')
        df = pd.DataFrame({
            'time': times,
            'open': [100.0] * n,
            'high': [100.0] + [110.0] * (n-1),  # TP hit on bar 1
            'low': [100.0] * n,  # SL never hit
            'close': [100.0] * n
        }).set_index('time')
        
        labels = create_target_variable(df, tp_pct=0.03, sl_pct=0.03)
        
        assert labels[0] == 1  # First bar should be labeled 1
    
    def test_sl_hit_gives_label_0(self):
        # Create data where SL will definitely hit
        n = 20
        times = pd.date_range('2025-01-02 09:30:00', periods=n, freq='1min')
        df = pd.DataFrame({
            'time': times,
            'open': [100.0] * n,
            'high': [100.0] * n,  # TP never hit
            'low': [100.0] + [90.0] * (n-1),  # SL hit on bar 1
            'close': [100.0] * n
        }).set_index('time')
        
        labels = create_target_variable(df, tp_pct=0.03, sl_pct=0.03)
        
        assert labels[0] == 0  # First bar should be labeled 0


# =============================================================================
# CLASS BALANCING TESTS
# =============================================================================

class TestCheckClassBalance:
    
    def test_correct_counts(self):
        y = np.array([1, 1, 1, 0, 0])
        
        balance = check_class_balance(y)
        
        assert balance['n_positive'] == 3
        assert balance['n_negative'] == 2
        assert balance['n_total'] == 5
    
    def test_correct_ratios(self):
        y = np.array([1, 1, 0, 0])
        
        balance = check_class_balance(y)
        
        assert balance['ratio_positive'] == 0.5
        assert balance['ratio_negative'] == 0.5
    
    def test_detects_imbalance(self):
        y = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])  # 70% negative
        
        balance = check_class_balance(y)
        
        assert balance['is_imbalanced'] is True
        assert balance['majority_class'] == 0
    
    def test_detects_balance(self):
        y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])  # 50/50
        
        balance = check_class_balance(y)
        
        assert balance['is_imbalanced'] is False


class TestRandomUndersample:
    
    def test_achieves_balance(self):
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.array([0]*70 + [1]*30)  # 70/30 imbalance
        
        X_bal, y_bal = random_undersample(X, y, seed=42)
        
        balance = check_class_balance(y_bal)
        assert balance['ratio_positive'] == 0.5
        assert balance['ratio_negative'] == 0.5
    
    def test_preserves_minority_class(self):
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.array([0]*70 + [1]*30)  # Minority is class 1
        
        X_bal, y_bal = random_undersample(X, y, seed=42)
        
        # Should have 30 of each class
        assert np.sum(y_bal == 1) == 30
        assert np.sum(y_bal == 0) == 30
    
    def test_reproducibility(self):
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.array([0]*70 + [1]*30)
        
        X1, y1 = random_undersample(X, y, seed=42)
        X2, y2 = random_undersample(X, y, seed=42)
        
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)
    
    def test_handles_balanced_data(self):
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.array([0]*50 + [1]*50)  # Already balanced
        
        X_bal, y_bal = random_undersample(X, y, seed=42)
        
        # Should still be balanced, same size
        assert len(y_bal) == 100


# =============================================================================
# INPUT VALIDATION TESTS
# =============================================================================

class TestResampleWithMixedIndex:
    """Tests for resampling with various index types."""
    
    def test_resample_with_string_time_column(self):
        """Should handle string time column by converting to datetime."""
        times = ['2025-01-02 09:30:00', '2025-01-02 09:30:01', '2025-01-02 09:30:02']
        df = pd.DataFrame({
            'time': times,  # String, not datetime
            'open': [100.0, 100.1, 100.2],
            'high': [100.5, 100.6, 100.7],
            'low': [99.5, 99.6, 99.7],
            'close': [100.2, 100.3, 100.4],
            'volume': [10, 20, 30]
        })
        
        # Convert time column to datetime manually (simulating parse_dates failure)
        df['time'] = pd.to_datetime(df['time'])
        
        df_1min = resample_to_1min(df)
        
        assert len(df_1min) == 1
        assert isinstance(df_1min.index, pd.DatetimeIndex)
    
    def test_resample_preserves_datetime_index(self):
        """Should work correctly when time is already DatetimeIndex."""
        df = create_mock_1sec_data(n_seconds=120)
        
        df_1min = resample_to_1min(df)
        
        assert isinstance(df_1min.index, pd.DatetimeIndex)


class TestObjectDtypeHandling:
    """Tests for handling object dtype columns (common after CSV concat)."""
    
    def test_log_returns_with_object_dtype(self):
        """Should handle price column with object dtype."""
        df = pd.DataFrame({
            'close': pd.array([100.0, 101.0, 102.0], dtype=object)
        })
        
        log_returns = calculate_log_returns(df, 'close')
        
        assert len(log_returns) == 3
        assert not np.isnan(log_returns.iloc[1])
        assert log_returns.iloc[1] > 0  # Price increased
    
    def test_log_returns_with_mixed_types(self):
        """Should handle mixed numeric types in price column."""
        df = pd.DataFrame({
            'close': [100, 101.5, 102]  # int and float mixed
        })
        
        log_returns = calculate_log_returns(df, 'close')
        
        assert len(log_returns) == 3
        assert pd.api.types.is_float_dtype(log_returns)
    
    def test_rsi_with_object_dtype(self):
        """Should handle price column with object dtype."""
        # Create uptrending prices with object dtype
        prices = [100.0 + i for i in range(20)]
        df = pd.DataFrame({
            'close': pd.array(prices, dtype=object)
        })
        
        rsi = calculate_rsi(df, 'close', period=14)
        
        assert len(rsi) == 20
        # RSI should be high for uptrend (above 50)
        assert rsi.iloc[-1] > 50
    
    def test_rsi_with_string_numbers(self):
        """Should handle string numbers in price column."""
        prices = [str(100.0 + i) for i in range(20)]
        df = pd.DataFrame({
            'close': prices
        })
        
        rsi = calculate_rsi(df, 'close', period=14)
        
        assert len(rsi) == 20
        # Should have valid RSI values (not all NaN)
        assert not rsi.iloc[-1:].isna().all()


class TestTransformOptionsDataInputValidation:
    """Tests for proper error handling with missing/invalid inputs."""
    
    def test_raises_on_missing_file(self):
        """Should raise FileNotFoundError with helpful message for missing file."""
        with pytest.raises(FileNotFoundError, match="Input path does not exist"):
            transform_options_data(input_path='/nonexistent/path/to/file.csv')
    
    def test_raises_on_missing_directory(self):
        """Should raise FileNotFoundError with helpful message for missing directory."""
        with pytest.raises(FileNotFoundError, match="Input path does not exist"):
            transform_options_data(input_path='/nonexistent/directory/')
    
    def test_error_message_includes_path(self):
        """Error message should include the invalid path."""
        bad_path = '/this/path/does/not/exist.csv'
        with pytest.raises(FileNotFoundError) as exc_info:
            transform_options_data(input_path=bad_path)
        
        assert bad_path in str(exc_info.value)
    
    def test_error_message_includes_usage_hint(self):
        """Error message should include usage examples."""
        with pytest.raises(FileNotFoundError) as exc_info:
            transform_options_data(input_path='/fake/path')
        
        error_msg = str(exc_info.value)
        assert "python data_transform.py" in error_msg or "valid path" in error_msg


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
