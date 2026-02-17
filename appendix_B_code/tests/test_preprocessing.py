"""
Unit tests for preprocessing module.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing import (
    compute_log_returns,
    compute_rsi,
    compute_volatility,
    extract_features,
    generate_labels,
    apply_scaling_and_pca,
    create_sliding_windows,
    split_train_test,
    rebalance_classes,
    prepare_data,
    SEED
)


# =============================================================================
# FIXTURES
# =============================================================================

def create_mock_ohlcv(n_rows: int = 1000) -> pd.DataFrame:
    """Create mock OHLCV DataFrame for crypto data."""
    np.random.seed(SEED)
    
    base_time = datetime.now() - timedelta(days=7)
    times = [base_time + timedelta(minutes=i) for i in range(n_rows)]
    
    # Simulate random walk prices
    returns = np.random.randn(n_rows) * 0.001
    close = 50000 * np.exp(np.cumsum(returns))
    
    high = close * (1 + np.abs(np.random.randn(n_rows) * 0.002))
    low = close * (1 - np.abs(np.random.randn(n_rows) * 0.002))
    open_price = close * (1 + np.random.randn(n_rows) * 0.001)
    volume = np.random.randint(100, 10000, n_rows).astype(float)
    
    return pd.DataFrame({
        'time': times,
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    })


# =============================================================================
# LOG RETURNS TESTS
# =============================================================================

class TestComputeLogReturns:
    def test_output_shape(self):
        prices = np.array([100.0, 105.0, 110.0, 108.0])
        result = compute_log_returns(prices)
        assert result.shape == prices.shape
    
    def test_first_value_is_zero(self):
        prices = np.array([100.0, 105.0, 110.0])
        result = compute_log_returns(prices)
        assert result[0] == 0.0
    
    def test_correct_formula(self):
        prices = np.array([100.0, 105.0])
        result = compute_log_returns(prices)
        expected = np.log(105.0 / 100.0)
        np.testing.assert_almost_equal(result[1], expected, decimal=10)
    
    def test_empty_array(self):
        prices = np.array([])
        result = compute_log_returns(prices)
        assert len(result) == 0


# =============================================================================
# RSI TESTS
# =============================================================================

class TestComputeRSI:
    def test_output_shape(self):
        prices = np.linspace(100, 110, 50)
        result = compute_rsi(prices)
        assert result.shape == prices.shape
    
    def test_rsi_range(self):
        np.random.seed(SEED)
        prices = 100 + np.cumsum(np.random.randn(100))
        result = compute_rsi(prices)
        assert np.all(result >= 0)
        assert np.all(result <= 100)
    
    def test_rising_prices_high_rsi(self):
        prices = np.linspace(100, 150, 50)
        result = compute_rsi(prices)
        assert result[-1] > 70
    
    def test_falling_prices_low_rsi(self):
        prices = np.linspace(150, 100, 50)
        result = compute_rsi(prices)
        assert result[-1] < 30
    
    def test_empty_array(self):
        prices = np.array([])
        result = compute_rsi(prices)
        assert len(result) == 0


# =============================================================================
# VOLATILITY TESTS
# =============================================================================

class TestComputeVolatility:
    def test_output_shape(self):
        prices = np.linspace(100, 110, 50)
        result = compute_volatility(prices)
        assert result.shape == prices.shape
    
    def test_non_negative(self):
        np.random.seed(SEED)
        prices = 100 + np.cumsum(np.random.randn(100))
        result = compute_volatility(prices)
        assert np.all(result >= 0)
    
    def test_constant_prices_zero_volatility(self):
        prices = np.ones(50) * 100
        result = compute_volatility(prices)
        assert result[-1] == 0.0
    
    def test_empty_array(self):
        prices = np.array([])
        result = compute_volatility(prices)
        assert len(result) == 0


# =============================================================================
# FEATURE EXTRACTION TESTS
# =============================================================================

class TestExtractFeatures:
    def test_output_shape(self):
        df = create_mock_ohlcv(100)
        result = extract_features(df)
        assert result.shape == (100, 10)
    
    def test_no_nan_values(self):
        df = create_mock_ohlcv(100)
        result = extract_features(df)
        assert not np.any(np.isnan(result))
    
    def test_no_inf_values(self):
        df = create_mock_ohlcv(100)
        result = extract_features(df)
        assert not np.any(np.isinf(result))
    
    def test_raises_on_empty_df(self):
        df = pd.DataFrame(columns=['open', 'high', 'low', 'close', 'volume'])
        with pytest.raises(ValueError, match="Empty DataFrame"):
            extract_features(df)


# =============================================================================
# LABEL GENERATION TESTS
# =============================================================================

class TestGenerateLabels:
    def test_output_shape(self):
        df = create_mock_ohlcv(500)
        result = generate_labels(df, threshold=0.01)
        assert result.shape == (500,)
    
    def test_binary_labels(self):
        df = create_mock_ohlcv(500)
        result = generate_labels(df, threshold=0.01)
        assert set(np.unique(result)).issubset({0, 1})
    
    def test_zero_price_labels_loss(self):
        df = create_mock_ohlcv(100)
        df.loc[50, 'close'] = 0.0
        result = generate_labels(df, threshold=0.01)
        assert result[50] == 0
    
    def test_tp_hit_labels_win(self):
        df = create_mock_ohlcv(20)
        df['close'] = 100.0
        df['high'] = 100.0
        df['low'] = 100.0
        df.loc[5, 'high'] = 101.5  # 1.5% above entry
        result = generate_labels(df, threshold=0.01, lookahead_bars=10)
        assert result[0] == 1
    
    def test_sl_hit_labels_loss(self):
        df = create_mock_ohlcv(20)
        df['close'] = 100.0
        df['high'] = 100.0
        df['low'] = 100.0
        df.loc[5, 'low'] = 98.5  # 1.5% below entry
        result = generate_labels(df, threshold=0.01, lookahead_bars=10)
        assert result[0] == 0


# =============================================================================
# SCALING AND PCA TESTS
# =============================================================================

class TestApplyScalingAndPCA:
    def test_output_shape(self):
        np.random.seed(SEED)
        X_train = np.random.randn(100, 10)
        X_test = np.random.randn(50, 10)
        
        X_train_pca, X_test_pca, scaler, pca = apply_scaling_and_pca(
            X_train, X_test, n_components=6
        )
        
        assert X_train_pca.shape == (100, 6)
        assert X_test_pca.shape == (50, 6)
    
    def test_scaler_fitted(self):
        np.random.seed(SEED)
        X_train = np.random.randn(100, 10)
        X_test = np.random.randn(50, 10)
        
        _, _, scaler, _ = apply_scaling_and_pca(X_train, X_test, n_components=6)
        
        assert hasattr(scaler, 'mean_')
        assert len(scaler.mean_) == 10
    
    def test_pca_fitted(self):
        np.random.seed(SEED)
        X_train = np.random.randn(100, 10)
        X_test = np.random.randn(50, 10)
        
        _, _, _, pca = apply_scaling_and_pca(X_train, X_test, n_components=6)
        
        assert hasattr(pca, 'components_')
        assert pca.n_components_ == 6
    
    def test_clamps_components(self):
        """Test that n_components > n_features is clamped with warning."""
        np.random.seed(SEED)
        X_train = np.random.randn(100, 5)
        X_test = np.random.randn(50, 5)
        
        with pytest.warns(UserWarning):
            X_train_pca, _, _, _ = apply_scaling_and_pca(X_train, X_test, n_components=10)
        
        assert X_train_pca.shape[1] == 5


# =============================================================================
# SLIDING WINDOWS TESTS
# =============================================================================

class TestCreateSlidingWindows:
    def test_output_shape(self):
        features = np.random.randn(500, 6)
        labels = np.random.randint(0, 2, 500)
        
        X, y = create_sliding_windows(features, labels, window_size=60)
        
        assert X.shape == (441, 60, 6)
        assert y.shape == (441,)
    
    def test_window_content(self):
        features = np.arange(10).reshape(-1, 1).astype(float)
        labels = np.arange(10)
        
        X, y = create_sliding_windows(features, labels, window_size=3)
        
        np.testing.assert_array_equal(X[0, :, 0], [0, 1, 2])
        np.testing.assert_array_equal(X[1, :, 0], [1, 2, 3])
        assert y[0] == 2
        assert y[1] == 3
    
    def test_raises_on_insufficient_samples(self):
        features = np.random.randn(50, 6)
        labels = np.random.randint(0, 2, 50)
        
        with pytest.raises(ValueError, match="Not enough samples"):
            create_sliding_windows(features, labels, window_size=100)


# =============================================================================
# TRAIN/TEST SPLIT TESTS
# =============================================================================

class TestSplitTrainTest:
    def test_split_sizes(self):
        features = np.random.randn(1000, 6)
        labels = np.random.randint(0, 2, 1000)
        
        X_train, X_test, y_train, y_test = split_train_test(
            features, labels, train_ratio=0.7
        )
        
        assert len(X_train) == 700
        assert len(X_test) == 300
    
    def test_temporal_order(self):
        """Ensure train data comes before test data."""
        features = np.arange(100).reshape(-1, 1).astype(float)
        labels = np.zeros(100)
        
        X_train, X_test, _, _ = split_train_test(features, labels, train_ratio=0.7)
        
        assert X_train.max() < X_test.min()


# =============================================================================
# REBALANCING TESTS
# =============================================================================

class TestRebalanceClasses:
    def test_balanced_output(self):
        np.random.seed(SEED)
        X = np.random.randn(1000, 6)
        y = np.zeros(1000, dtype=np.int32)
        y[:50] = 1  # 5% minority class
        
        X_bal, y_bal = rebalance_classes(X, y)
        
        assert np.mean(y_bal) == 0.5
    
    def test_handles_3d_input(self):
        np.random.seed(SEED)
        X = np.random.randn(100, 60, 6)
        y = np.zeros(100, dtype=np.int32)
        y[:10] = 1
        
        X_bal, y_bal = rebalance_classes(X, y)
        
        assert len(X_bal.shape) == 3
        assert X_bal.shape[1:] == (60, 6)
        assert np.mean(y_bal) == 0.5


# =============================================================================
# FULL PIPELINE TESTS
# =============================================================================

class TestPrepareData:
    def test_output_keys(self):
        df = create_mock_ohlcv(500)
        
        result = prepare_data(df, seq_len=60, rebalance=False)
        
        expected_keys = {'X_train', 'X_test', 'y_train', 'y_test',
                         'scaler', 'pca', 'metadata'}
        assert set(result.keys()) == expected_keys
    
    def test_output_shapes(self):
        df = create_mock_ohlcv(500)
        
        result = prepare_data(df, seq_len=60, n_components=6, rebalance=False)
        
        assert result['X_train'].shape[1] == 60
        assert result['X_train'].shape[2] == 6
        assert result['X_test'].shape[1] == 60
        assert result['X_test'].shape[2] == 6
    
    def test_metadata_contents(self):
        df = create_mock_ohlcv(500)
        
        result = prepare_data(df, threshold=0.01, seq_len=60)
        
        metadata = result['metadata']
        assert metadata['threshold'] == 0.01
        assert metadata['seq_len'] == 60
        assert 'n_train_samples' in metadata
        assert 'train_win_rate' in metadata
    
    def test_rebalancing_effect(self):
        df = create_mock_ohlcv(1000)
        
        result = prepare_data(df, seq_len=60, rebalance=True)
        
        # Training set should be 50/50 after rebalancing
        assert result['metadata']['train_win_rate'] == 0.5


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
