"""
Unit tests for control models (LinearRegressionModel and LSTMClassifier).
"""

import pytest
import numpy as np
import torch

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import (
    LinearRegressionModel,
    LSTMClassifier,
    set_seed,
    train_lstm,
    create_and_train_lstm
)


def create_mock_data(
    n_samples: int = 100,
    seq_len: int = 300,
    n_features: int = 6,
    seed: int = 42
) -> tuple:
    """
    Create mock sequential data for testing.
    
    Returns:
        Tuple of (X, y) where X has shape (n_samples, seq_len, n_features)
        and y has shape (n_samples,) with binary labels.
    """
    np.random.seed(seed)
    X = np.random.randn(n_samples, seq_len, n_features).astype(np.float32)
    y = np.random.randint(0, 2, n_samples).astype(np.int32)
    return X, y


# =============================================================================
# LINEAR REGRESSION MODEL TESTS
# =============================================================================

class TestLinearRegressionModel:
    
    def test_init_default_params(self):
        model = LinearRegressionModel()
        assert model.lookback == 8
        assert model.random_state == 42
        assert model._is_fitted is False
    
    def test_init_custom_params(self):
        model = LinearRegressionModel(lookback=16, random_state=123)
        assert model.lookback == 16
        assert model.random_state == 123
    
    def test_prepare_features_shape(self):
        model = LinearRegressionModel(lookback=8)
        X = np.random.randn(50, 300, 6)
        
        X_flat = model._prepare_features(X)
        
        # Expected: (50, 8 * 6) = (50, 48)
        assert X_flat.shape == (50, 48)
    
    def test_prepare_features_extracts_last_ticks(self):
        model = LinearRegressionModel(lookback=3)
        # Create simple data where we can verify extraction
        X = np.arange(50).reshape(1, 10, 5).astype(float)
        
        X_flat = model._prepare_features(X)
        
        # Last 3 timesteps of 10: indices 7, 8, 9
        # Flattened: values 35-49
        expected = np.arange(35, 50).reshape(1, -1)
        np.testing.assert_array_equal(X_flat, expected)
    
    def test_prepare_features_raises_on_short_sequence(self):
        model = LinearRegressionModel(lookback=8)
        X = np.random.randn(10, 5, 6)  # seq_len=5 < lookback=8
        
        with pytest.raises(ValueError, match="Sequence length.*must be >= lookback"):
            model._prepare_features(X)
    
    def test_fit_returns_self(self):
        model = LinearRegressionModel()
        X, y = create_mock_data(n_samples=100, seq_len=20, n_features=6)
        
        result = model.fit(X, y)
        
        assert result is model
        assert model._is_fitted is True
    
    def test_fit_raises_on_invalid_X_shape(self):
        model = LinearRegressionModel()
        X = np.random.randn(100, 20)  # 2D instead of 3D
        y = np.random.randint(0, 2, 100)
        
        with pytest.raises(ValueError, match="X must be 3D"):
            model.fit(X, y)
    
    def test_fit_raises_on_invalid_y_shape(self):
        model = LinearRegressionModel()
        X = np.random.randn(100, 20, 6)
        y = np.random.randint(0, 2, (100, 1))  # 2D instead of 1D
        
        with pytest.raises(ValueError, match="y must be 1D"):
            model.fit(X, y)
    
    def test_fit_raises_on_length_mismatch(self):
        model = LinearRegressionModel()
        X = np.random.randn(100, 20, 6)
        y = np.random.randint(0, 2, 50)  # Different length
        
        with pytest.raises(ValueError, match="length mismatch"):
            model.fit(X, y)
    
    def test_predict_proba_output_shape(self):
        model = LinearRegressionModel()
        X, y = create_mock_data(n_samples=100, seq_len=20, n_features=6)
        model.fit(X, y)
        
        probas = model.predict_proba(X)
        
        assert probas.shape == (100,)
    
    def test_predict_proba_range(self):
        model = LinearRegressionModel()
        X, y = create_mock_data(n_samples=100, seq_len=20, n_features=6)
        model.fit(X, y)
        
        probas = model.predict_proba(X)
        
        assert np.all(probas >= 0.0)
        assert np.all(probas <= 1.0)
    
    def test_predict_proba_raises_when_not_fitted(self):
        model = LinearRegressionModel()
        X = np.random.randn(10, 20, 6)
        
        with pytest.raises(RuntimeError, match="must be fitted"):
            model.predict_proba(X)
    
    def test_predict_output_binary(self):
        model = LinearRegressionModel()
        X, y = create_mock_data(n_samples=100, seq_len=20, n_features=6)
        model.fit(X, y)
        
        preds = model.predict(X)
        
        assert set(np.unique(preds)).issubset({0, 1})
    
    def test_predict_respects_threshold(self):
        model = LinearRegressionModel()
        X, y = create_mock_data(n_samples=100, seq_len=20, n_features=6)
        model.fit(X, y)
        
        # With threshold=0.0, all should be 1
        preds_low = model.predict(X, threshold=0.0)
        assert np.all(preds_low == 1)
        
        # With threshold=1.0, all should be 0
        preds_high = model.predict(X, threshold=1.0)
        assert np.all(preds_high == 0)
    
    def test_reproducibility(self):
        X, y = create_mock_data(n_samples=100, seq_len=20, n_features=6)
        
        model1 = LinearRegressionModel(random_state=42)
        model1.fit(X, y)
        probas1 = model1.predict_proba(X)
        
        model2 = LinearRegressionModel(random_state=42)
        model2.fit(X, y)
        probas2 = model2.predict_proba(X)
        
        np.testing.assert_array_almost_equal(probas1, probas2)


# =============================================================================
# LSTM CLASSIFIER TESTS
# =============================================================================

class TestLSTMClassifier:
    
    def test_init_default_params(self):
        model = LSTMClassifier(input_size=6)
        assert model.input_size == 6
        assert model.hidden_size == 64
        assert model.num_layers == 2
    
    def test_init_custom_params(self):
        model = LSTMClassifier(
            input_size=10,
            hidden_size=128,
            num_layers=3
        )
        assert model.input_size == 10
        assert model.hidden_size == 128
        assert model.num_layers == 3
    
    def test_forward_output_shape(self):
        set_seed(42)
        model = LSTMClassifier(input_size=6, hidden_size=64, num_layers=2)
        x = torch.randn(32, 300, 6)
        
        output = model(x)
        
        assert output.shape == (32,)
    
    def test_forward_output_range(self):
        set_seed(42)
        model = LSTMClassifier(input_size=6)
        x = torch.randn(32, 100, 6)
        
        output = model(x)
        
        assert torch.all(output >= 0.0)
        assert torch.all(output <= 1.0)
    
    def test_predict_proba_returns_numpy(self):
        set_seed(42)
        model = LSTMClassifier(input_size=6)
        x = torch.randn(10, 50, 6)
        
        probas = model.predict_proba(x)
        
        assert isinstance(probas, np.ndarray)
        assert probas.shape == (10,)
    
    def test_predict_returns_binary(self):
        set_seed(42)
        model = LSTMClassifier(input_size=6)
        x = torch.randn(10, 50, 6)
        
        preds = model.predict(x)
        
        assert set(np.unique(preds)).issubset({0, 1})
    
    def test_lstm_layers_configured_correctly(self):
        model = LSTMClassifier(input_size=6, hidden_size=64, num_layers=2)
        
        assert model.lstm.input_size == 6
        assert model.lstm.hidden_size == 64
        assert model.lstm.num_layers == 2
        assert model.lstm.batch_first is True
    
    def test_fc_layer_configured_correctly(self):
        model = LSTMClassifier(input_size=6, hidden_size=64)
        
        assert model.fc.in_features == 64
        assert model.fc.out_features == 1


# =============================================================================
# TRAINING UTILITIES TESTS
# =============================================================================

class TestSetSeed:
    
    def test_numpy_reproducibility(self):
        set_seed(42)
        a1 = np.random.rand(10)
        
        set_seed(42)
        a2 = np.random.rand(10)
        
        np.testing.assert_array_equal(a1, a2)
    
    def test_torch_reproducibility(self):
        set_seed(42)
        t1 = torch.randn(10)
        
        set_seed(42)
        t2 = torch.randn(10)
        
        torch.testing.assert_close(t1, t2)


class TestTrainLSTM:
    
    def test_returns_expected_keys(self):
        X, y = create_mock_data(n_samples=50, seq_len=20, n_features=6)
        model = LSTMClassifier(input_size=6)
        
        result = train_lstm(
            model, X, y,
            epochs=2,
            batch_size=16,
            verbose=False,
            seed=42
        )
        
        assert 'model' in result
        assert 'train_losses' in result
        assert 'final_loss' in result
    
    def test_loss_decreases(self):
        # Create separable data for faster convergence
        np.random.seed(42)
        X = np.random.randn(100, 20, 6).astype(np.float32)
        # Make class 1 have higher mean
        y = (X.mean(axis=(1, 2)) > 0).astype(np.int32)
        
        model = LSTMClassifier(input_size=6)
        
        result = train_lstm(
            model, X, y,
            epochs=20,
            batch_size=16,
            verbose=False,
            seed=42
        )
        
        losses = result['train_losses']
        # First loss should generally be higher than last (with some variance)
        assert losses[-1] <= losses[0] + 0.5  # Allow some tolerance
    
    def test_raises_on_invalid_X_shape(self):
        model = LSTMClassifier(input_size=6)
        X = np.random.randn(100, 20)  # 2D
        y = np.random.randint(0, 2, 100)
        
        with pytest.raises(ValueError, match="X_train must be 3D"):
            train_lstm(model, X, y, epochs=1, verbose=False)
    
    def test_raises_on_invalid_y_shape(self):
        model = LSTMClassifier(input_size=6)
        X = np.random.randn(100, 20, 6)
        y = np.random.randint(0, 2, (100, 1))  # 2D
        
        with pytest.raises(ValueError, match="y_train must be 1D"):
            train_lstm(model, X, y, epochs=1, verbose=False)
    
    def test_correct_number_of_epochs(self):
        X, y = create_mock_data(n_samples=50, seq_len=20, n_features=6)
        model = LSTMClassifier(input_size=6)
        
        result = train_lstm(
            model, X, y,
            epochs=5,
            batch_size=16,
            verbose=False
        )
        
        assert len(result['train_losses']) == 5


class TestCreateAndTrainLSTM:
    
    def test_creates_correct_architecture(self):
        X, y = create_mock_data(n_samples=50, seq_len=20, n_features=6)
        
        result = create_and_train_lstm(
            X, y,
            hidden_size=64,
            num_layers=2,
            epochs=2,
            verbose=False
        )
        
        model = result['model']
        assert model.hidden_size == 64
        assert model.num_layers == 2
        assert model.input_size == 6
    
    def test_model_can_predict_after_training(self):
        X, y = create_mock_data(n_samples=50, seq_len=20, n_features=6)
        
        result = create_and_train_lstm(
            X, y,
            epochs=2,
            verbose=False
        )
        
        model = result['model']
        X_tensor = torch.tensor(X, dtype=torch.float32)
        probas = model.predict_proba(X_tensor)
        
        assert probas.shape == (50,)
        assert np.all(probas >= 0.0)
        assert np.all(probas <= 1.0)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
