"""
Unit tests for EQSVM (Ensemble QSVM) implementation.
"""

import pytest
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eqsvm import (
    create_bootstrap_samples,
    _train_single_mini_qsvm,
    EQSVM,
    create_and_fit_eqsvm,
    N_ENSEMBLE_MODELS,
    BOOTSTRAP_SAMPLE_SIZE,
)
from qsvm import N_QUBITS


def create_mock_data(
    n_samples: int = 200,
    n_features: int = 6,
    seed: int = 42
) -> tuple:
    """Create mock data for EQSVM testing."""
    np.random.seed(seed)
    X = np.random.randn(n_samples, n_features).astype(np.float64)
    y = np.random.randint(0, 2, n_samples).astype(np.int32)
    return X, y


# =============================================================================
# BOOTSTRAP SAMPLING TESTS
# =============================================================================

class TestCreateBootstrapSamples:
    
    def test_returns_correct_number_of_samples(self):
        X, y = create_mock_data(n_samples=500)
        
        samples = create_bootstrap_samples(X, y, n_samples=50, sample_size=100)
        
        assert len(samples) == 50
    
    def test_each_sample_has_correct_size(self):
        X, y = create_mock_data(n_samples=500)
        
        samples = create_bootstrap_samples(X, y, n_samples=10, sample_size=100)
        
        for X_boot, y_boot in samples:
            assert X_boot.shape == (100, 6)
            assert y_boot.shape == (100,)
    
    def test_samples_are_different(self):
        X, y = create_mock_data(n_samples=500)
        
        samples = create_bootstrap_samples(X, y, n_samples=5, sample_size=100)
        
        # Check that samples are not identical
        X_samples = [s[0] for s in samples]
        for i in range(len(X_samples)):
            for j in range(i + 1, len(X_samples)):
                # At least some rows should be different
                assert not np.array_equal(X_samples[i], X_samples[j])
    
    def test_reproducibility_with_seed(self):
        X, y = create_mock_data(n_samples=500)
        
        samples1 = create_bootstrap_samples(X, y, n_samples=5, seed=42)
        samples2 = create_bootstrap_samples(X, y, n_samples=5, seed=42)
        
        for (X1, y1), (X2, y2) in zip(samples1, samples2):
            np.testing.assert_array_equal(X1, X2)
            np.testing.assert_array_equal(y1, y2)
    
    def test_raises_on_invalid_X_shape(self):
        X = np.random.randn(100)  # 1D
        y = np.random.randint(0, 2, 100)
        
        with pytest.raises(ValueError, match="X must be 2D"):
            create_bootstrap_samples(X, y)
    
    def test_raises_on_invalid_y_shape(self):
        X = np.random.randn(100, 6)
        y = np.random.randint(0, 2, (100, 1))  # 2D
        
        with pytest.raises(ValueError, match="y must be 1D"):
            create_bootstrap_samples(X, y)
    
    def test_raises_on_length_mismatch(self):
        X = np.random.randn(100, 6)
        y = np.random.randint(0, 2, 50)  # Different length
        
        with pytest.raises(ValueError, match="length mismatch"):
            create_bootstrap_samples(X, y)


# =============================================================================
# MINI-QSVM TRAINING TESTS
# =============================================================================

class TestTrainSingleMiniQSVM:
    
    def test_returns_expected_keys(self):
        X, y = create_mock_data(n_samples=50, n_features=6)
        config = {'n_qubits': 6, 'seed': 42}
        args = (0, X, y, config)
        
        result = _train_single_mini_qsvm(args)
        
        assert 'model_id' in result
        assert 'model' in result
        assert 'n_support_vectors' in result
        assert 'success' in result
        assert 'error' in result
    
    def test_successful_training(self):
        X, y = create_mock_data(n_samples=50, n_features=6)
        config = {'n_qubits': 6, 'seed': 42}
        args = (0, X, y, config)
        
        result = _train_single_mini_qsvm(args)
        
        assert result['success'] is True
        assert result['model'] is not None
        assert result['error'] is None
    
    def test_model_can_predict(self):
        X_train, y_train = create_mock_data(n_samples=50, n_features=6)
        X_test, _ = create_mock_data(n_samples=10, n_features=6, seed=123)
        config = {'n_qubits': 6, 'seed': 42}
        args = (0, X_train, y_train, config)
        
        result = _train_single_mini_qsvm(args)
        model = result['model']
        
        probas = model.predict_proba(X_test)
        
        assert probas.shape == (10,)


# =============================================================================
# EQSVM CLASS TESTS
# =============================================================================

class TestEQSVM:
    
    def test_init_default_params(self):
        eqsvm = EQSVM()
        
        assert eqsvm.n_models == N_ENSEMBLE_MODELS
        assert eqsvm.sample_size == BOOTSTRAP_SAMPLE_SIZE
        assert eqsvm.n_qubits == N_QUBITS
        assert eqsvm._is_fitted is False
    
    def test_init_custom_params(self):
        eqsvm = EQSVM(n_models=10, sample_size=50, n_qubits=4)
        
        assert eqsvm.n_models == 10
        assert eqsvm.sample_size == 50
        assert eqsvm.n_qubits == 4
    
    def test_fit_returns_self(self):
        eqsvm = EQSVM(n_models=3, sample_size=30)
        X, y = create_mock_data(n_samples=100, n_features=6)
        
        result = eqsvm.fit(X, y, verbose=False)  # Sequential by default
        
        assert result is eqsvm
        assert eqsvm._is_fitted is True
    
    def test_fit_creates_models(self):
        eqsvm = EQSVM(n_models=3, sample_size=30)
        X, y = create_mock_data(n_samples=100, n_features=6)
        
        eqsvm.fit(X, y, verbose=False)
        
        assert len(eqsvm.models) > 0
        assert len(eqsvm.models) <= eqsvm.n_models
    
    def test_fit_raises_on_invalid_X_shape(self):
        eqsvm = EQSVM(n_models=3)
        X = np.random.randn(100)  # 1D
        y = np.random.randint(0, 2, 100)
        
        with pytest.raises(ValueError, match="X must be 2D"):
            eqsvm.fit(X, y)
    
    def test_fit_raises_on_wrong_n_features(self):
        eqsvm = EQSVM(n_models=3, n_qubits=6)
        X = np.random.randn(100, 4)  # Wrong n_features
        y = np.random.randint(0, 2, 100)
        
        with pytest.raises(ValueError, match="must have 6 features"):
            eqsvm.fit(X, y)
    
    def test_predict_proba_output_shape(self):
        eqsvm = EQSVM(n_models=3, sample_size=30)
        X_train, y_train = create_mock_data(n_samples=100, n_features=6)
        X_test, _ = create_mock_data(n_samples=15, n_features=6, seed=123)
        
        eqsvm.fit(X_train, y_train, verbose=False)
        voter_conf = eqsvm.predict_proba(X_test)
        
        assert voter_conf.shape == (15,)
    
    def test_predict_proba_range(self):
        eqsvm = EQSVM(n_models=3, sample_size=30)
        X_train, y_train = create_mock_data(n_samples=100, n_features=6)
        X_test, _ = create_mock_data(n_samples=15, n_features=6, seed=123)
        
        eqsvm.fit(X_train, y_train, verbose=False)
        voter_conf = eqsvm.predict_proba(X_test)
        
        # Voter confidence should be in [0, 1]
        assert np.all(voter_conf >= 0.0)
        assert np.all(voter_conf <= 1.0)
    
    def test_predict_proba_raises_when_not_fitted(self):
        eqsvm = EQSVM(n_models=3)
        X = np.random.randn(10, 6)
        
        with pytest.raises(RuntimeError, match="must be fitted"):
            eqsvm.predict_proba(X)
    
    def test_predict_output_binary(self):
        eqsvm = EQSVM(n_models=3, sample_size=30)
        X_train, y_train = create_mock_data(n_samples=100, n_features=6)
        X_test, _ = create_mock_data(n_samples=15, n_features=6, seed=123)
        
        eqsvm.fit(X_train, y_train, verbose=False)
        preds = eqsvm.predict(X_test)
        
        assert set(np.unique(preds)).issubset({0, 1})
    
    def test_get_ensemble_stats(self):
        eqsvm = EQSVM(n_models=3, sample_size=30)
        X, y = create_mock_data(n_samples=100, n_features=6)
        
        eqsvm.fit(X, y, verbose=False)
        stats = eqsvm.get_ensemble_stats()
        
        assert 'n_models_total' in stats
        assert 'n_models_successful' in stats
        assert 'avg_support_vectors' in stats
        assert stats['n_models_total'] == 3


class TestCreateAndFitEQSVM:
    
    def test_returns_expected_keys(self):
        X, y = create_mock_data(n_samples=100, n_features=6)
        
        result = create_and_fit_eqsvm(
            X, y,
            n_models=3,
            sample_size=30,
            verbose=False
        )
        
        assert 'model' in result
        assert 'stats' in result
    
    def test_model_is_fitted(self):
        X, y = create_mock_data(n_samples=100, n_features=6)
        
        result = create_and_fit_eqsvm(
            X, y,
            n_models=3,
            sample_size=30,
            verbose=False
        )
        
        assert result['model']._is_fitted is True
    
    def test_model_can_predict(self):
        X_train, y_train = create_mock_data(n_samples=100, n_features=6)
        X_test, _ = create_mock_data(n_samples=10, n_features=6, seed=123)
        
        result = create_and_fit_eqsvm(
            X_train, y_train,
            n_models=3,
            sample_size=30,
            verbose=False
        )
        
        voter_conf = result['model'].predict_proba(X_test)
        
        assert voter_conf.shape == (10,)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
