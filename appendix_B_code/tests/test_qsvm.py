"""
Unit tests for QSVM implementation.
"""

import pytest
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qsvm import (
    create_zz_feature_map_circuit,
    preprocess_for_quantum,
    apply_nystrom_approximation,
    compute_kernel_matrix,
    QSVM,
    create_and_fit_qsvm,
    N_QUBITS,
    N_FEATURES,
    MAX_SUPPORT_VECTORS,
    NYSTROM_SUBSAMPLE_STEP,
    DEFAULT_TRAINING_SUBSET
)


def create_mock_data(
    n_samples: int = 100,
    n_features: int = 6,
    seed: int = 42
) -> tuple:
    """
    Create mock 2D data for QSVM testing.
    
    Returns:
        Tuple of (X, y) where X has shape (n_samples, n_features)
        and y has shape (n_samples,) with binary labels.
    """
    np.random.seed(seed)
    X = np.random.randn(n_samples, n_features).astype(np.float64)
    y = np.random.randint(0, 2, n_samples).astype(np.int32)
    return X, y


# =============================================================================
# ZZ FEATURE MAP TESTS
# =============================================================================

class TestZZFeatureMapCircuit:
    
    def test_creates_device_and_kernel(self):
        dev, kernel = create_zz_feature_map_circuit(n_qubits=6)
        
        assert dev is not None
        assert callable(kernel)
    
    def test_kernel_returns_scalar(self):
        _, kernel = create_zz_feature_map_circuit(n_qubits=6)
        x1 = np.random.randn(6)
        x2 = np.random.randn(6)
        
        k_val = kernel(x1, x2)
        
        assert np.isscalar(k_val) or k_val.shape == ()
    
    def test_kernel_self_similarity(self):
        _, kernel = create_zz_feature_map_circuit(n_qubits=6)
        x = np.random.randn(6)
        
        k_val = kernel(x, x)
        
        # K(x, x) should be close to 1 (perfect overlap)
        assert k_val > 0.99
    
    def test_kernel_range(self):
        _, kernel = create_zz_feature_map_circuit(n_qubits=6)
        x1 = np.random.randn(6)
        x2 = np.random.randn(6)
        
        k_val = kernel(x1, x2)
        
        assert 0.0 <= k_val <= 1.0
    
    def test_kernel_symmetry(self):
        _, kernel = create_zz_feature_map_circuit(n_qubits=6)
        x1 = np.random.randn(6)
        x2 = np.random.randn(6)
        
        k12 = kernel(x1, x2)
        k21 = kernel(x2, x1)
        
        np.testing.assert_almost_equal(k12, k21, decimal=5)


# =============================================================================
# PREPROCESSING TESTS
# =============================================================================

class TestPreprocessForQuantum:
    
    def test_output_shape(self):
        X = np.random.randn(50, 6)
        
        X_mapped = preprocess_for_quantum(X)
        
        assert X_mapped.shape == X.shape
    
    def test_output_range(self):
        X = np.random.randn(50, 6) * 10  # Large values
        
        X_mapped = preprocess_for_quantum(X)
        
        assert np.all(X_mapped >= 0.0)
        assert np.all(X_mapped <= np.pi)
    
    def test_clipping(self):
        X = np.array([[100.0, -100.0, 0.0, 1.0, -1.0, 3.0]])
        
        X_mapped = preprocess_for_quantum(X, clip_value=3.0)
        
        # All values should be in [0, π]
        assert np.all(X_mapped >= 0.0)
        assert np.all(X_mapped <= np.pi)
    
    def test_zero_maps_to_half_pi(self):
        X = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        
        X_mapped = preprocess_for_quantum(X, clip_value=3.0)
        
        # Zero should map to π/2 (middle of range)
        expected = np.pi / 2
        np.testing.assert_almost_equal(X_mapped[0, 0], expected)


# =============================================================================
# NYSTRÖM APPROXIMATION TESTS
# =============================================================================

class TestNystromApproximation:
    
    def test_output_shapes(self):
        X, y = create_mock_data(n_samples=1000, n_features=6)
        
        X_subset, y_subset, X_nystrom = apply_nystrom_approximation(
            X, y, n_samples=500, subsample_step=4
        )
        
        assert X_subset.shape == (500, 6)
        assert y_subset.shape == (500,)
        assert X_nystrom.shape == (125, 6)  # 500 / 4 = 125
    
    def test_nystrom_is_subset(self):
        X, y = create_mock_data(n_samples=1000, n_features=6)
        
        X_subset, _, X_nystrom = apply_nystrom_approximation(
            X, y, n_samples=500, subsample_step=4
        )
        
        # Every 4th sample from X_subset should be in X_nystrom
        expected = X_subset[::4]
        np.testing.assert_array_equal(X_nystrom, expected)
    
    def test_handles_small_dataset(self):
        X, y = create_mock_data(n_samples=100, n_features=6)
        
        X_subset, y_subset, X_nystrom = apply_nystrom_approximation(
            X, y, n_samples=500, subsample_step=4
        )
        
        # Should use all 100 samples since less than 500
        assert X_subset.shape == (100, 6)
        assert X_nystrom.shape == (25, 6)  # 100 / 4 = 25
    
    def test_raises_on_invalid_X_shape(self):
        X = np.random.randn(100)  # 1D
        y = np.random.randint(0, 2, 100)
        
        with pytest.raises(ValueError, match="X must be 2D"):
            apply_nystrom_approximation(X, y)
    
    def test_raises_on_invalid_y_shape(self):
        X = np.random.randn(100, 6)
        y = np.random.randint(0, 2, (100, 1))  # 2D
        
        with pytest.raises(ValueError, match="y must be 1D"):
            apply_nystrom_approximation(X, y)


# =============================================================================
# KERNEL MATRIX TESTS
# =============================================================================

class TestComputeKernelMatrix:
    
    def test_output_shape(self):
        _, kernel = create_zz_feature_map_circuit(n_qubits=6)
        X1 = np.random.randn(5, 6)
        X2 = np.random.randn(3, 6)
        
        K = compute_kernel_matrix(X1, X2, kernel, symmetric=False)
        
        assert K.shape == (5, 3)
    
    def test_symmetric_output_shape(self):
        _, kernel = create_zz_feature_map_circuit(n_qubits=6)
        X = np.random.randn(5, 6)
        
        K = compute_kernel_matrix(X, X, kernel, symmetric=True)
        
        assert K.shape == (5, 5)
    
    def test_symmetric_matrix(self):
        _, kernel = create_zz_feature_map_circuit(n_qubits=6)
        X = np.random.randn(4, 6)
        
        K = compute_kernel_matrix(X, X, kernel, symmetric=True)
        
        # Should be symmetric
        np.testing.assert_array_almost_equal(K, K.T)
    
    def test_diagonal_is_one(self):
        _, kernel = create_zz_feature_map_circuit(n_qubits=6)
        X = np.random.randn(4, 6)
        
        K = compute_kernel_matrix(X, X, kernel, symmetric=True)
        
        # Diagonal should be 1 (self-similarity)
        np.testing.assert_array_almost_equal(np.diag(K), np.ones(4))


# =============================================================================
# QSVM CLASS TESTS
# =============================================================================

class TestQSVM:
    
    def test_init_default_params(self):
        qsvm = QSVM()
        
        assert qsvm.n_qubits == N_QUBITS
        assert qsvm.max_support_vectors == MAX_SUPPORT_VECTORS
        assert qsvm._is_fitted is False
    
    def test_init_custom_params(self):
        qsvm = QSVM(n_qubits=4, max_support_vectors=30)
        
        assert qsvm.n_qubits == 4
        assert qsvm.max_support_vectors == 30
    
    def test_fit_returns_self(self):
        qsvm = QSVM(n_qubits=6)
        X, y = create_mock_data(n_samples=50, n_features=6)
        
        result = qsvm.fit(X, y, n_training_samples=20, nystrom_step=2)
        
        assert result is qsvm
        assert qsvm._is_fitted is True
    
    def test_fit_raises_on_invalid_X_shape(self):
        qsvm = QSVM(n_qubits=6)
        X = np.random.randn(100)  # 1D
        y = np.random.randint(0, 2, 100)
        
        with pytest.raises(ValueError, match="X must be 2D"):
            qsvm.fit(X, y)
    
    def test_fit_raises_on_wrong_n_features(self):
        qsvm = QSVM(n_qubits=6)
        X = np.random.randn(100, 4)  # Wrong n_features
        y = np.random.randint(0, 2, 100)
        
        with pytest.raises(ValueError, match="must have 6 features"):
            qsvm.fit(X, y)
    
    def test_predict_proba_output_shape(self):
        qsvm = QSVM(n_qubits=6)
        X_train, y_train = create_mock_data(n_samples=50, n_features=6)
        X_test, _ = create_mock_data(n_samples=10, n_features=6, seed=123)
        
        qsvm.fit(X_train, y_train, n_training_samples=20, nystrom_step=2)
        probas = qsvm.predict_proba(X_test)
        
        assert probas.shape == (10,)
    
    def test_predict_proba_range(self):
        qsvm = QSVM(n_qubits=6)
        X_train, y_train = create_mock_data(n_samples=50, n_features=6)
        X_test, _ = create_mock_data(n_samples=10, n_features=6, seed=123)
        
        qsvm.fit(X_train, y_train, n_training_samples=20, nystrom_step=2)
        probas = qsvm.predict_proba(X_test)
        
        assert np.all(probas >= 0.0)
        assert np.all(probas <= 1.0)
    
    def test_predict_proba_raises_when_not_fitted(self):
        qsvm = QSVM(n_qubits=6)
        X = np.random.randn(10, 6)
        
        with pytest.raises(RuntimeError, match="must be fitted"):
            qsvm.predict_proba(X)
    
    def test_predict_output_binary(self):
        qsvm = QSVM(n_qubits=6)
        X_train, y_train = create_mock_data(n_samples=50, n_features=6)
        X_test, _ = create_mock_data(n_samples=10, n_features=6, seed=123)
        
        qsvm.fit(X_train, y_train, n_training_samples=20, nystrom_step=2)
        preds = qsvm.predict(X_test)
        
        assert set(np.unique(preds)).issubset({0, 1})
    
    def test_get_n_support_vectors(self):
        qsvm = QSVM(n_qubits=6)
        X, y = create_mock_data(n_samples=50, n_features=6)
        
        qsvm.fit(X, y, n_training_samples=20, nystrom_step=2)
        n_sv = qsvm.get_n_support_vectors()
        
        assert isinstance(n_sv, int)
        assert n_sv > 0


class TestCreateAndFitQSVM:
    
    def test_returns_expected_keys(self):
        X, y = create_mock_data(n_samples=50, n_features=6)
        
        result = create_and_fit_qsvm(
            X, y,
            n_training_samples=20,
            nystrom_step=2
        )
        
        assert 'model' in result
        assert 'n_support_vectors' in result
        assert 'training_samples' in result
    
    def test_model_is_fitted(self):
        X, y = create_mock_data(n_samples=50, n_features=6)
        
        result = create_and_fit_qsvm(
            X, y,
            n_training_samples=20,
            nystrom_step=2
        )
        
        assert result['model']._is_fitted is True
    
    def test_model_can_predict(self):
        X_train, y_train = create_mock_data(n_samples=50, n_features=6)
        X_test, _ = create_mock_data(n_samples=10, n_features=6, seed=123)
        
        result = create_and_fit_qsvm(
            X_train, y_train,
            n_training_samples=20,
            nystrom_step=2
        )
        
        probas = result['model'].predict_proba(X_test)
        
        assert probas.shape == (10,)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
