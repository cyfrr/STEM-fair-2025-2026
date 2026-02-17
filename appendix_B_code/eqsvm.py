"""
Ensemble Quantum Support Vector Machine (EQSVM) implementation.

Implements an ensemble of mini-QSVMs using bootstrap aggregation (bagging):
- 50 sub-samples of 100 samples each via bootstrap sampling
- Parallel training using ProcessPoolExecutor
- Voter-based confidence scoring (percentage of models signaling buy)
"""

import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Tuple, Optional, Dict, Any
import multiprocessing

from qsvm import (
    QSVM,
    preprocess_for_quantum,
    compute_kernel_matrix,
    create_zz_feature_map_circuit,
    N_QUBITS
)


# =============================================================================
# CONSTANTS
# =============================================================================

N_ENSEMBLE_MODELS = 50
BOOTSTRAP_SAMPLE_SIZE = 100
DEFAULT_MAX_WORKERS = None  # None = use all available CPUs


# =============================================================================
# BOOTSTRAP SAMPLING
# =============================================================================

def create_bootstrap_samples(
    X: np.ndarray,
    y: np.ndarray,
    n_samples: int = N_ENSEMBLE_MODELS,
    sample_size: int = BOOTSTRAP_SAMPLE_SIZE,
    seed: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create bootstrap sub-samples from training data.
    
    Logic Proof:
    ------------
    Bootstrap sampling draws `sample_size` samples WITH REPLACEMENT from
    the original dataset. This creates diverse training sets where:
    - Each sub-sample may contain duplicates
    - ~63.2% of original samples appear in each sub-sample (on average)
    - Diversity enables ensemble learning to reduce variance
    
    Per the paper: "bootstrap the training data into 50 sub-samples 
    of 100 samples each"
    
    Args:
        X: Feature array of shape (n_total, n_features)
        y: Label array of shape (n_total,)
        n_samples: Number of bootstrap sub-samples to create (default: 50)
        sample_size: Size of each sub-sample (default: 100)
        seed: Random seed for reproducibility
        
    Returns:
        List of (X_bootstrap, y_bootstrap) tuples, each of shape
        (sample_size, n_features) and (sample_size,)
    """
    np.random.seed(seed)
    
    # Shape validation
    # X expected: (n_total, n_features)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if y.ndim != 1:
        raise ValueError(f"y must be 1D, got shape {y.shape}")
    if len(X) != len(y):
        raise ValueError(f"X and y length mismatch: {len(X)} vs {len(y)}")
    
    n_total = len(X)
    bootstrap_samples = []
    
    for i in range(n_samples):
        # Draw sample_size indices WITH REPLACEMENT
        # Use different seed offset for each sample for reproducibility
        np.random.seed(seed + i)
        indices = np.random.randint(0, n_total, size=sample_size)
        
        X_bootstrap = X[indices]
        y_bootstrap = y[indices]
        
        bootstrap_samples.append((X_bootstrap, y_bootstrap))
    
    return bootstrap_samples


# =============================================================================
# MINI-QSVM TRAINING (FOR PARALLEL EXECUTION)
# =============================================================================

def _train_single_mini_qsvm(args: Tuple) -> Dict[str, Any]:
    """
    Train a single mini-QSVM on a bootstrap sample.
    
    This function is designed to be called via ProcessPoolExecutor.
    It must be a top-level function (not a method) for pickling.
    
    Note: Returns serializable data only (not the model object) when
    called from multiprocessing, as PennyLane objects aren't picklable.
    
    Args:
        args: Tuple of (model_id, X_bootstrap, y_bootstrap, config_dict)
        
    Returns:
        Dictionary with model_id, trained model (or None for parallel), and training info
    """
    model_id, X_bootstrap, y_bootstrap, config = args
    
    try:
        # Import here to ensure fresh context in worker process
        from qsvm import QSVM
        
        # Create and fit mini-QSVM
        # For mini-QSVM: no Nyström (sample already small), all samples used
        mini_qsvm = QSVM(
            n_qubits=config.get('n_qubits', N_QUBITS),
            n_layers=config.get('n_layers', 2),
            max_support_vectors=config.get('max_support_vectors', 50),
            C=config.get('C', 1.0),
            seed=config.get('seed', 42) + model_id  # Unique seed per model
        )
        
        # Fit without Nyström since bootstrap sample is already small
        mini_qsvm.fit(
            X_bootstrap, y_bootstrap,
            use_nystrom=False,
            n_training_samples=len(X_bootstrap)
        )
        
        return {
            'model_id': model_id,
            'model': mini_qsvm,
            'n_support_vectors': mini_qsvm.get_n_support_vectors(),
            'success': True,
            'error': None
        }
        
    except Exception as e:
        import traceback
        return {
            'model_id': model_id,
            'model': None,
            'n_support_vectors': 0,
            'success': False,
            'error': f"{str(e)}\n{traceback.format_exc()}"
        }


# =============================================================================
# EQSVM CLASS
# =============================================================================

class EQSVM:
    """
    Ensemble Quantum Support Vector Machine using bootstrap aggregation.
    
    Logic Proof:
    ------------
    Ensemble methods reduce variance by averaging predictions from multiple
    models trained on different subsets of data. The EQSVM:
    
    1. Creates 50 bootstrap samples of 100 samples each
    2. Trains a mini-QSVM on each sample in parallel
    3. Aggregates predictions via voting (% of models predicting Buy)
    
    This "voter" confidence score represents ensemble consensus, providing
    more robust predictions than a single QSVM.
    
    Per the paper: "Aggregate the outputs to create a 'voter' confidence 
    score (the percentage of models signaling a buy)"
    
    Attributes:
        n_models: Number of ensemble models (default: 50)
        sample_size: Bootstrap sample size (default: 100)
        models: List of fitted mini-QSVM models
    """
    
    def __init__(
        self,
        n_models: int = N_ENSEMBLE_MODELS,
        sample_size: int = BOOTSTRAP_SAMPLE_SIZE,
        n_qubits: int = N_QUBITS,
        n_layers: int = 2,
        max_support_vectors: int = 50,
        C: float = 1.0,
        max_workers: Optional[int] = DEFAULT_MAX_WORKERS,
        seed: int = 42
    ) -> None:
        """
        Initialize EQSVM.
        
        Args:
            n_models: Number of mini-QSVMs in ensemble (paper: 50)
            sample_size: Size of each bootstrap sample (paper: 100)
            n_qubits: Number of qubits per mini-QSVM
            n_layers: ZZ feature map layers
            max_support_vectors: Max SVs per mini-QSVM
            C: SVC regularization parameter
            max_workers: Max parallel processes (None = all CPUs)
            seed: Random seed for reproducibility
        """
        self.n_models: int = n_models
        self.sample_size: int = sample_size
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.max_support_vectors: int = max_support_vectors
        self.C: float = C
        self.max_workers: Optional[int] = max_workers
        self.seed: int = seed
        
        # Fitted models
        self.models: List[QSVM] = []
        self._is_fitted: bool = False
        
        # Training statistics
        self._n_successful: int = 0
        self._n_failed: int = 0
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        verbose: bool = True,
        parallel: bool = False
    ) -> 'EQSVM':
        """
        Fit the ensemble of mini-QSVMs.
        
        Args:
            X: Training features of shape (n_samples, n_features)
            y: Binary labels of shape (n_samples,)
            verbose: Print progress updates
            parallel: Use parallel training (requires picklable models)
                      Set to False for PennyLane (default) as quantum
                      objects aren't easily picklable.
            
        Returns:
            Self for method chaining
        """
        # Shape validation
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        if X.shape[1] != self.n_qubits:
            raise ValueError(
                f"X must have {self.n_qubits} features, got {X.shape[1]}"
            )
        if y.ndim != 1:
            raise ValueError(f"y must be 1D, got shape {y.shape}")
        
        # Create bootstrap samples
        if verbose:
            print(f"Creating {self.n_models} bootstrap samples "
                  f"of {self.sample_size} samples each...")
        
        bootstrap_samples = create_bootstrap_samples(
            X, y,
            n_samples=self.n_models,
            sample_size=self.sample_size,
            seed=self.seed
        )
        
        # Prepare arguments for parallel execution
        config = {
            'n_qubits': self.n_qubits,
            'n_layers': self.n_layers,
            'max_support_vectors': self.max_support_vectors,
            'C': self.C,
            'seed': self.seed
        }
        
        training_args = [
            (i, X_boot, y_boot, config)
            for i, (X_boot, y_boot) in enumerate(bootstrap_samples)
        ]
        
        # Train models
        self.models = []
        self._n_successful = 0
        self._n_failed = 0
        
        if parallel:
            # Use ProcessPoolExecutor for true parallelism
            # Note: May fail if models contain non-picklable objects
            if verbose:
                print(f"Training {self.n_models} mini-QSVMs in parallel "
                      f"(max_workers={self.max_workers or 'all CPUs'})...")
            
            with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
                futures = {
                    executor.submit(_train_single_mini_qsvm, args): args[0]
                    for args in training_args
                }
                
                results = [None] * self.n_models
                for future in as_completed(futures):
                    model_id = futures[future]
                    try:
                        result = future.result()
                        results[model_id] = result
                        
                        if result['success']:
                            self._n_successful += 1
                            if verbose and self._n_successful % 10 == 0:
                                print(f"  Completed {self._n_successful}/{self.n_models} models...")
                        else:
                            self._n_failed += 1
                            if verbose:
                                print(f"  Model {model_id} failed: {result['error']}")
                                
                    except Exception as e:
                        self._n_failed += 1
                        results[model_id] = {'success': False, 'model': None}
                        if verbose:
                            print(f"  Model {model_id} exception: {e}")
        else:
            # Sequential training (more reliable for PennyLane)
            if verbose:
                print(f"Training {self.n_models} mini-QSVMs sequentially...")
            
            results = []
            for i, args in enumerate(training_args):
                result = _train_single_mini_qsvm(args)
                results.append(result)
                
                if result['success']:
                    self._n_successful += 1
                    if verbose and (i + 1) % 10 == 0:
                        print(f"  Completed {i + 1}/{self.n_models} models...")
                else:
                    self._n_failed += 1
                    if verbose:
                        print(f"  Model {i} failed: {result['error']}")
        
        # Extract successful models
        self.models = [
            r['model'] for r in results 
            if r is not None and r['success']
        ]
        
        if verbose:
            print(f"Training complete: {self._n_successful} successful, "
                  f"{self._n_failed} failed")
            total_svs = sum(m.get_n_support_vectors() for m in self.models)
            avg_svs = total_svs / len(self.models) if self.models else 0
            print(f"Average support vectors per model: {avg_svs:.1f}")
        
        if not self.models:
            raise RuntimeError("All ensemble models failed to train")
        
        self._is_fitted = True
        return self
    
    def predict_proba(
        self,
        X: np.ndarray
    ) -> np.ndarray:
        """
        Predict voter confidence score (percentage of models signaling buy).
        
        Logic Proof:
        ------------
        The voter confidence is the fraction of ensemble models that predict
        class 1 (Buy). This represents ensemble consensus:
        - 1.0 = all models agree on Buy
        - 0.0 = all models agree on Sell/Hold
        - 0.5 = models are split 50-50
        
        This is more robust than single-model probability as it captures
        agreement across diverse training subsets.
        
        Args:
            X: Test features of shape (n_samples, n_features)
            
        Returns:
            Voter confidence scores of shape (n_samples,) in range [0, 1]
        """
        if not self._is_fitted:
            raise RuntimeError("EQSVM must be fitted before prediction")
        
        n_samples = len(X)
        n_models = len(self.models)
        
        # Collect predictions from all models
        # Shape: (n_models, n_samples)
        all_predictions = np.zeros((n_models, n_samples), dtype=np.float64)
        
        for i, model in enumerate(self.models):
            # Get binary predictions (0 or 1) from each model
            all_predictions[i] = model.predict(X, threshold=0.5)
        
        # Voter confidence = fraction of models predicting Buy (class 1)
        # Shape: (n_samples,)
        voter_confidence = np.mean(all_predictions, axis=0)
        
        return voter_confidence
    
    def predict_proba_with_probabilities(
        self,
        X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get both voter confidence and average probability scores.
        
        Returns:
            Tuple of:
            - voter_confidence: Fraction of models predicting Buy (n_samples,)
            - avg_probability: Mean probability across models (n_samples,)
        """
        if not self._is_fitted:
            raise RuntimeError("EQSVM must be fitted before prediction")
        
        n_samples = len(X)
        n_models = len(self.models)
        
        all_probas = np.zeros((n_models, n_samples), dtype=np.float64)
        all_preds = np.zeros((n_models, n_samples), dtype=np.float64)
        
        for i, model in enumerate(self.models):
            all_probas[i] = model.predict_proba(X)
            all_preds[i] = (all_probas[i] >= 0.5).astype(np.float64)
        
        voter_confidence = np.mean(all_preds, axis=0)
        avg_probability = np.mean(all_probas, axis=0)
        
        return voter_confidence, avg_probability
    
    def predict(
        self,
        X: np.ndarray,
        threshold: float = 0.5
    ) -> np.ndarray:
        """
        Predict binary labels using voter confidence threshold.
        
        Args:
            X: Test features of shape (n_samples, n_features)
            threshold: Decision threshold for Buy signal
            
        Returns:
            Binary predictions of shape (n_samples,)
        """
        voter_confidence = self.predict_proba(X)
        return (voter_confidence >= threshold).astype(np.int32)
    
    def get_ensemble_stats(self) -> Dict[str, Any]:
        """Get statistics about the fitted ensemble."""
        if not self._is_fitted:
            raise RuntimeError("EQSVM must be fitted first")
        
        sv_counts = [m.get_n_support_vectors() for m in self.models]
        
        return {
            'n_models_total': self.n_models,
            'n_models_successful': self._n_successful,
            'n_models_failed': self._n_failed,
            'total_support_vectors': sum(sv_counts),
            'avg_support_vectors': np.mean(sv_counts),
            'min_support_vectors': np.min(sv_counts),
            'max_support_vectors': np.max(sv_counts)
        }


def create_and_fit_eqsvm(
    X: np.ndarray,
    y: np.ndarray,
    n_models: int = N_ENSEMBLE_MODELS,
    sample_size: int = BOOTSTRAP_SAMPLE_SIZE,
    n_qubits: int = N_QUBITS,
    max_workers: Optional[int] = DEFAULT_MAX_WORKERS,
    seed: int = 42,
    verbose: bool = True,
    parallel: bool = False
) -> Dict[str, Any]:
    """
    Convenience function to create and fit an EQSVM.
    
    Args:
        X: Training features of shape (n_samples, n_features)
        y: Binary labels of shape (n_samples,)
        n_models: Number of ensemble models (paper: 50)
        sample_size: Bootstrap sample size (paper: 100)
        n_qubits: Number of qubits
        max_workers: Max parallel workers (only used if parallel=True)
        seed: Random seed
        verbose: Print progress
        parallel: Use parallel training (default False for PennyLane compatibility)
        
    Returns:
        Dictionary with fitted model and statistics
    """
    eqsvm = EQSVM(
        n_models=n_models,
        sample_size=sample_size,
        n_qubits=n_qubits,
        max_workers=max_workers,
        seed=seed
    )
    
    eqsvm.fit(X, y, verbose=verbose, parallel=parallel)
    
    return {
        'model': eqsvm,
        'stats': eqsvm.get_ensemble_stats()
    }


# =============================================================================
# MAIN EXECUTION (for testing)
# =============================================================================

if __name__ == '__main__':
    # Protect main for Windows multiprocessing
    multiprocessing.freeze_support()
    
    # Quick test with mock data
    print("Testing EQSVM with mock data...")
    
    np.random.seed(42)
    X_test = np.random.randn(200, 6)
    y_test = np.random.randint(0, 2, 200)
    
    # Use fewer models for quick test
    result = create_and_fit_eqsvm(
        X_test, y_test,
        n_models=5,  # Reduced for quick test
        sample_size=50,
        max_workers=2,
        verbose=True
    )
    
    print(f"\nEnsemble stats: {result['stats']}")
    
    # Test prediction
    X_pred = np.random.randn(10, 6)
    voter_conf = result['model'].predict_proba(X_pred)
    print(f"Voter confidence scores: {voter_conf}")
