"""
Unit tests for GRU knowledge distillation model.
"""

import pytest
import numpy as np
import torch

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gru_distillation import (
    GRUDistillation,
    train_gru_distillation,
    create_and_train_gru_distillation,
    set_seed,
    DEFAULT_HIDDEN_SIZE,
    DEFAULT_NUM_LAYERS,
    DEFAULT_EPOCHS
)


def create_mock_data(
    n_samples: int = 100,
    seq_len: int = 10,
    n_features: int = 6,
    seed: int = 42
) -> tuple:
    """
    Create mock 3D sequential data and soft labels for GRU testing.
    
    Returns:
        Tuple of (X, soft_labels) where X has shape (n_samples, seq_len, n_features)
        and soft_labels has shape (n_samples,) with values in [0, 1].
    """
    np.random.seed(seed)
    X = np.random.randn(n_samples, seq_len, n_features).astype(np.float32)
    # Soft labels represent voter confidence (continuous in [0, 1])
    soft_labels = np.random.rand(n_samples).astype(np.float32)
    return X, soft_labels


# =============================================================================
# GRU DISTILLATION MODEL TESTS
# =============================================================================

class TestGRUDistillation:
    
    def test_init_default_params(self):
        model = GRUDistillation(input_size=6)
        
        assert model.input_size == 6
        assert model.hidden_size == DEFAULT_HIDDEN_SIZE
        assert model.num_layers == DEFAULT_NUM_LAYERS
    
    def test_init_custom_params(self):
        model = GRUDistillation(
            input_size=10,
            hidden_size=128,
            num_layers=3
        )
        
        assert model.input_size == 10
        assert model.hidden_size == 128
        assert model.num_layers == 3
    
    def test_forward_output_shape(self):
        model = GRUDistillation(input_size=6)
        X = torch.randn(32, 10, 6)  # (batch, seq_len, features)
        
        output = model(X)
        
        assert output.shape == (32,)
    
    def test_forward_output_range(self):
        model = GRUDistillation(input_size=6)
        X = torch.randn(32, 10, 6)
        
        output = model(X)
        
        # Output should be in [0, 1] due to sigmoid
        assert torch.all(output >= 0.0)
        assert torch.all(output <= 1.0)
    
    def test_predict_proba_returns_numpy(self):
        model = GRUDistillation(input_size=6)
        X = torch.randn(16, 10, 6)
        
        probas = model.predict_proba(X)
        
        assert isinstance(probas, np.ndarray)
        assert probas.shape == (16,)
    
    def test_predict_returns_binary(self):
        model = GRUDistillation(input_size=6)
        X = torch.randn(16, 10, 6)
        
        preds = model.predict(X)
        
        assert set(np.unique(preds)).issubset({0, 1})
    
    def test_predict_respects_threshold(self):
        model = GRUDistillation(input_size=6)
        X = torch.randn(100, 10, 6)
        
        # With threshold=0, all should be 1; with threshold=1, all should be 0
        preds_low = model.predict(X, threshold=0.0)
        preds_high = model.predict(X, threshold=1.0)
        
        assert np.all(preds_low == 1)
        assert np.all(preds_high == 0)
    
    def test_gru_layers_configured_correctly(self):
        model = GRUDistillation(
            input_size=6,
            hidden_size=64,
            num_layers=2
        )
        
        assert model.gru.input_size == 6
        assert model.gru.hidden_size == 64
        assert model.gru.num_layers == 2
    
    def test_fc_layer_configured_correctly(self):
        model = GRUDistillation(input_size=6, hidden_size=64)
        
        assert model.fc.in_features == 64
        assert model.fc.out_features == 1


# =============================================================================
# SET SEED TESTS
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


# =============================================================================
# TRAINING TESTS
# =============================================================================

class TestTrainGRUDistillation:
    
    def test_returns_expected_keys(self):
        model = GRUDistillation(input_size=6)
        X, soft_labels = create_mock_data(n_samples=50, seq_len=10)
        
        result = train_gru_distillation(
            model, X, soft_labels,
            epochs=5,
            verbose=False
        )
        
        assert 'model' in result
        assert 'train_losses' in result
        assert 'final_loss' in result
    
    def test_loss_decreases(self):
        model = GRUDistillation(input_size=6)
        X, soft_labels = create_mock_data(n_samples=100, seq_len=10)
        
        result = train_gru_distillation(
            model, X, soft_labels,
            epochs=50,
            learning_rate=0.01,
            verbose=False,
            seed=42
        )
        
        losses = result['train_losses']
        # Average of first 5 epochs should be > average of last 5 (more robust)
        early_avg = np.mean(losses[:5])
        late_avg = np.mean(losses[-5:])
        assert early_avg > late_avg, f"Early avg {early_avg} not > late avg {late_avg}"
    
    def test_raises_on_invalid_X_shape(self):
        model = GRUDistillation(input_size=6)
        X = np.random.randn(100, 6)  # 2D instead of 3D
        soft_labels = np.random.rand(100)
        
        with pytest.raises(ValueError, match="X_train must be 3D"):
            train_gru_distillation(model, X, soft_labels, epochs=1)
    
    def test_raises_on_invalid_soft_labels_shape(self):
        model = GRUDistillation(input_size=6)
        X = np.random.randn(100, 10, 6)
        soft_labels = np.random.rand(100, 1)  # 2D instead of 1D
        
        with pytest.raises(ValueError, match="soft_labels must be 1D"):
            train_gru_distillation(model, X, soft_labels, epochs=1)
    
    def test_raises_on_length_mismatch(self):
        model = GRUDistillation(input_size=6)
        X = np.random.randn(100, 10, 6)
        soft_labels = np.random.rand(50)  # Different length
        
        with pytest.raises(ValueError, match="length mismatch"):
            train_gru_distillation(model, X, soft_labels, epochs=1)
    
    def test_raises_on_invalid_soft_labels_range(self):
        model = GRUDistillation(input_size=6)
        X = np.random.randn(100, 10, 6)
        soft_labels = np.random.rand(100) * 2  # Values > 1
        
        with pytest.raises(ValueError, match="must be in range"):
            train_gru_distillation(model, X, soft_labels, epochs=1)
    
    def test_correct_number_of_epochs(self):
        model = GRUDistillation(input_size=6)
        X, soft_labels = create_mock_data(n_samples=50)
        
        result = train_gru_distillation(
            model, X, soft_labels,
            epochs=15,
            verbose=False
        )
        
        assert len(result['train_losses']) == 15


class TestCreateAndTrainGRUDistillation:
    
    def test_creates_correct_architecture(self):
        X, soft_labels = create_mock_data(n_samples=50, n_features=6)
        
        result = create_and_train_gru_distillation(
            X, soft_labels,
            hidden_size=64,
            num_layers=2,
            epochs=5,
            verbose=False
        )
        
        model = result['model']
        assert model.hidden_size == 64
        assert model.num_layers == 2
    
    def test_model_can_predict_after_training(self):
        X_train, soft_labels = create_mock_data(n_samples=50, n_features=6)
        X_test = torch.randn(10, 10, 6)
        
        result = create_and_train_gru_distillation(
            X_train, soft_labels,
            epochs=5,
            verbose=False
        )
        
        model = result['model']
        probas = model.predict_proba(X_test)
        
        assert probas.shape == (10,)
        assert np.all(probas >= 0.0)
        assert np.all(probas <= 1.0)
    
    def test_infers_input_size_from_data(self):
        X, soft_labels = create_mock_data(n_samples=50, n_features=8)
        
        result = create_and_train_gru_distillation(
            X, soft_labels,
            epochs=5,
            verbose=False
        )
        
        assert result['model'].input_size == 8


class TestKnowledgeDistillationConcept:
    """Tests verifying the knowledge distillation approach works correctly."""
    
    def test_learns_to_approximate_soft_labels(self):
        """GRU should learn to predict values close to soft labels."""
        np.random.seed(42)
        
        # Create simple pattern: soft_labels based on mean of features
        n_samples = 200
        X = np.random.randn(n_samples, 10, 6).astype(np.float32)
        # Soft labels based on sigmoid of mean feature value
        feature_means = X[:, -1, :].mean(axis=1)
        soft_labels = 1 / (1 + np.exp(-feature_means))  # Sigmoid
        soft_labels = soft_labels.astype(np.float32)
        
        result = create_and_train_gru_distillation(
            X, soft_labels,
            epochs=50,
            learning_rate=0.01,
            verbose=False,
            seed=42
        )
        
        model = result['model']
        X_tensor = torch.tensor(X, dtype=torch.float32)
        predictions = model.predict_proba(X_tensor)
        
        # Predictions should correlate with soft labels
        correlation = np.corrcoef(predictions, soft_labels)[0, 1]
        assert correlation > 0.5, f"Correlation too low: {correlation}"
    
    def test_soft_labels_preserve_information(self):
        """Verify that soft labels contain more info than hard labels."""
        X, soft_labels = create_mock_data(n_samples=100)
        
        # Soft labels have variance (uncertainty information)
        assert soft_labels.std() > 0.1
        
        # Hard labels would lose this information
        hard_labels = (soft_labels >= 0.5).astype(np.float32)
        
        # Check that soft labels aren't all the same
        assert len(np.unique(soft_labels)) > 2


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
