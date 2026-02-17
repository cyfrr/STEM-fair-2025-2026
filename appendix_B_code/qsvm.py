"""
Quantum Support Vector Machine (QSVM) implementation using PennyLane.

Implements a QSVM with:
- 6-qubit ZZ Feature Map with entanglement
- Quantum kernel computation via PennyLane
- Nyström approximation for scalability
- Limited support vectors for efficiency
"""

import numpy as np
import pennylane as qml
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from typing import Tuple, Optional, Dict, Any, Callable


# =============================================================================
# CONSTANTS
# =============================================================================

N_QUBITS = 6
N_FEATURES = 6
MAX_SUPPORT_VECTORS = 50
NYSTROM_SUBSAMPLE_STEP = 4
DEFAULT_TRAINING_SUBSET = 500


# =============================================================================
# ZZ FEATURE MAP CIRCUIT
# =============================================================================

def create_zz_feature_map_circuit(
    n_qubits: int = N_QUBITS,
    n_layers: int = 2
) -> Tuple[Any, Callable]:
    """
    Create a quantum device and ZZ Feature Map circuit for kernel computation.
    
    Logic Proof:
    ------------
    The ZZ Feature Map (also known as ZZFeatureMap in Qiskit) encodes classical
    data into quantum states using:
    1. Hadamard gates on all qubits to create superposition
    2. RZ rotations encoding individual features
    3. ZZ entangling gates (CNOT-RZ-CNOT) encoding feature interactions
    
    This creates a feature map φ(x) where the quantum kernel is:
    K(x1, x2) = |<φ(x1)|φ(x2)>|²
    
    The ZZ entanglement captures non-linear feature correlations, making it
    effective for classification tasks. We use 'all-to-all' entanglement for
    maximum expressibility with 6 qubits/features.
    
    Args:
        n_qubits: Number of qubits (must match n_features)
        n_layers: Number of feature map layers (repetitions)
        
    Returns:
        Tuple of (device, kernel_circuit_function)
    """
    dev = qml.device("default.qubit", wires=n_qubits)
    
    @qml.qnode(dev)
    def kernel_circuit(x1: np.ndarray, x2: np.ndarray) -> float:
        """
        Compute quantum kernel between two feature vectors.
        
        The kernel is computed as the probability of measuring |0...0⟩
        after applying φ(x1) followed by φ†(x2).
        
        Args:
            x1: First feature vector of shape (n_features,)
            x2: Second feature vector of shape (n_features,)
            
        Returns:
            Kernel value (overlap probability) in range [0, 1]
        """
        # Encode x1 using ZZ Feature Map
        _apply_zz_feature_map(x1, n_qubits, n_layers)
        
        # Apply adjoint (inverse) of x2 encoding
        qml.adjoint(_apply_zz_feature_map)(x2, n_qubits, n_layers)
        
        # Return probability of |0...0⟩ state
        return qml.probs(wires=range(n_qubits))
    
    def kernel(x1: np.ndarray, x2: np.ndarray) -> float:
        """Extract kernel value (probability of all-zeros state)."""
        probs = kernel_circuit(x1, x2)
        return probs[0]  # Probability of |0...0⟩
    
    return dev, kernel


def _apply_zz_feature_map(
    x: np.ndarray,
    n_qubits: int,
    n_layers: int
) -> None:
    """
    Apply ZZ Feature Map encoding to qubits.
    
    Logic Proof:
    ------------
    ZZ Feature Map structure per layer:
    1. H gates on all qubits: Creates uniform superposition
    2. RZ(2*x_i) on qubit i: Encodes feature x_i as phase
    3. For each pair (i,j): CNOT(i,j) - RZ(2*(π-x_i)*(π-x_j)) - CNOT(i,j)
       This creates ZZ interaction encoding feature correlations
    
    The factor of 2 and (π-x) transformation are standard for ZZ maps,
    mapping features to the full Bloch sphere rotation range.
    
    Args:
        x: Feature vector of shape (n_qubits,) - values should be in [0, π]
        n_qubits: Number of qubits
        n_layers: Number of encoding layers
    """
    for _ in range(n_layers):
        # Layer 1: Hadamard + single-qubit rotations
        for i in range(n_qubits):
            qml.Hadamard(wires=i)
        
        for i in range(n_qubits):
            qml.RZ(2.0 * x[i], wires=i)
        
        # Layer 2: ZZ entangling gates (all-to-all connectivity)
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                # ZZ interaction: encodes (π - x_i)(π - x_j)
                phi = 2.0 * (np.pi - x[i]) * (np.pi - x[j])
                qml.CNOT(wires=[i, j])
                qml.RZ(phi, wires=j)
                qml.CNOT(wires=[i, j])


# =============================================================================
# FEATURE PREPROCESSING FOR QUANTUM ENCODING
# =============================================================================

def preprocess_for_quantum(
    X: np.ndarray,
    clip_value: float = 3.0
) -> np.ndarray:
    """
    Preprocess features for quantum angle encoding.
    
    Logic Proof:
    ------------
    Per the paper: "clipped and mapped to [0, π] for quantum angle encoding"
    
    StandardScaler output can have arbitrary range. We:
    1. Clip to [-clip_value, clip_value] to handle outliers
    2. Map to [0, π] for RZ rotation encoding
    
    This ensures features are properly bounded for the quantum circuit.
    
    Args:
        X: Feature array of shape (n_samples, n_features)
           Expected to be already scaled (e.g., from StandardScaler + PCA)
        clip_value: Maximum absolute value before clipping
        
    Returns:
        Features mapped to [0, π] of shape (n_samples, n_features)
    """
    # X shape: (n_samples, n_features)
    X_clipped = np.clip(X, -clip_value, clip_value)
    
    # Map from [-clip_value, clip_value] to [0, π]
    X_mapped = (X_clipped + clip_value) / (2 * clip_value) * np.pi
    
    return X_mapped


# =============================================================================
# NYSTRÖM APPROXIMATION
# =============================================================================

def apply_nystrom_approximation(
    X: np.ndarray,
    y: np.ndarray,
    n_samples: int = DEFAULT_TRAINING_SUBSET,
    subsample_step: int = NYSTROM_SUBSAMPLE_STEP,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply Nyström approximation by subsampling training data.
    
    Logic Proof:
    ------------
    Per the paper: "Nyström approximation should be used to choose every 
    fourth sample from n to put in m."
    
    Nyström approximation reduces computational complexity of kernel methods
    from O(n²) to O(nm) where m << n is the number of landmark points.
    
    Steps:
    1. Take first `n_samples` from training data (500 per paper)
    2. Select every `subsample_step`th sample for kernel computation
    3. Return both full subset and Nyström landmarks
    
    Args:
        X: Full feature array of shape (n_total, n_features)
        y: Full label array of shape (n_total,)
        n_samples: Number of samples to use for training subset
        subsample_step: Take every nth sample for Nyström (paper: 4)
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of:
        - X_subset: Training subset of shape (n_samples, n_features)
        - y_subset: Labels for subset of shape (n_samples,)
        - X_nystrom: Nyström landmarks of shape (n_samples//subsample_step, n_features)
    """
    np.random.seed(seed)
    
    # Shape validation
    # X expected: (n_total, n_features)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if y.ndim != 1:
        raise ValueError(f"y must be 1D, got shape {y.shape}")
    
    n_total = len(X)
    
    # Take first n_samples (or all if less available)
    n_subset = min(n_samples, n_total)
    X_subset = X[:n_subset]
    y_subset = y[:n_subset]
    
    # Nyström: select every subsample_step-th sample
    nystrom_indices = np.arange(0, n_subset, subsample_step)
    X_nystrom = X_subset[nystrom_indices]
    
    return X_subset, y_subset, X_nystrom


# =============================================================================
# QUANTUM KERNEL MATRIX COMPUTATION
# =============================================================================

def compute_kernel_matrix(
    X1: np.ndarray,
    X2: np.ndarray,
    kernel_fn: Callable[[np.ndarray, np.ndarray], float],
    symmetric: bool = False
) -> np.ndarray:
    """
    Compute the kernel matrix between two sets of samples.
    
    Args:
        X1: First set of samples of shape (n1, n_features)
        X2: Second set of samples of shape (n2, n_features)
        kernel_fn: Kernel function taking two vectors, returning scalar
        symmetric: If True, only compute upper triangle (for X1 == X2)
        
    Returns:
        Kernel matrix of shape (n1, n2)
    """
    n1, n2 = len(X1), len(X2)
    K = np.zeros((n1, n2), dtype=np.float64)
    
    if symmetric:
        # Symmetric case: only compute upper triangle
        for i in range(n1):
            K[i, i] = 1.0  # Diagonal is always 1
            for j in range(i + 1, n2):
                k_val = kernel_fn(X1[i], X2[j])
                K[i, j] = k_val
                K[j, i] = k_val
    else:
        for i in range(n1):
            for j in range(n2):
                K[i, j] = kernel_fn(X1[i], X2[j])
    
    return K


# =============================================================================
# QSVM CLASS
# =============================================================================

class QSVM:
    """
    Quantum Support Vector Machine using PennyLane quantum kernels.
    
    Logic Proof:
    ------------
    The QSVM uses a quantum feature map to compute kernels that capture
    complex feature relationships impossible with classical kernels.
    
    Per the paper specifications:
    - 6 qubits for 6 PCA components
    - ZZ feature map with entanglement
    - Nyström approximation (every 4th sample from 500)
    - Maximum 50 support vectors
    
    The SVC uses a precomputed kernel matrix from quantum circuit evaluations.
    
    Attributes:
        n_qubits: Number of qubits (matches n_features)
        n_layers: ZZ feature map repetitions
        max_sv: Maximum number of support vectors
        svc: Fitted sklearn SVC instance
    """
    
    def __init__(
        self,
        n_qubits: int = N_QUBITS,
        n_layers: int = 2,
        max_support_vectors: int = MAX_SUPPORT_VECTORS,
        C: float = 1.0,
        seed: int = 42
    ) -> None:
        """
        Initialize QSVM.
        
        Args:
            n_qubits: Number of qubits (must match n_features)
            n_layers: Number of ZZ feature map layers
            max_support_vectors: Maximum support vectors for SVC
            C: Regularization parameter for SVC
            seed: Random seed for reproducibility
        """
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.max_support_vectors: int = max_support_vectors
        self.C: float = C
        self.seed: int = seed
        
        # Create quantum kernel
        self._dev, self._kernel_fn = create_zz_feature_map_circuit(
            n_qubits=n_qubits,
            n_layers=n_layers
        )
        
        # SVC with precomputed kernel
        # Note: We limit support vectors indirectly via nu-SVC or by
        # controlling training set size. Standard SVC doesn't have direct
        # max_sv parameter, so we use Nyström to control complexity.
        self.svc: Optional[SVC] = None
        
        # Store training data for kernel computation at prediction time
        self._X_train_quantum: Optional[np.ndarray] = None
        self._is_fitted: bool = False
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        use_nystrom: bool = True,
        n_training_samples: int = DEFAULT_TRAINING_SUBSET,
        nystrom_step: int = NYSTROM_SUBSAMPLE_STEP
    ) -> 'QSVM':
        """
        Fit the QSVM to training data.
        
        Args:
            X: Training features of shape (n_samples, n_features)
               Should be 2D: last timestep of each window, already PCA-transformed
            y: Binary labels of shape (n_samples,)
            use_nystrom: Whether to apply Nyström approximation
            n_training_samples: Max samples for training subset
            nystrom_step: Nyström subsampling step (every nth)
            
        Returns:
            Self for method chaining
        """
        np.random.seed(self.seed)
        
        # Shape validation
        # X expected: (n_samples, n_features) where n_features == n_qubits
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        if X.shape[1] != self.n_qubits:
            raise ValueError(
                f"X must have {self.n_qubits} features, got {X.shape[1]}"
            )
        if y.ndim != 1:
            raise ValueError(f"y must be 1D, got shape {y.shape}")
        
        # Apply Nyström approximation
        if use_nystrom:
            X_subset, y_subset, X_landmarks = apply_nystrom_approximation(
                X, y,
                n_samples=n_training_samples,
                subsample_step=nystrom_step,
                seed=self.seed
            )
        else:
            X_subset = X[:n_training_samples]
            y_subset = y[:n_training_samples]
            X_landmarks = X_subset
        
        # Preprocess for quantum encoding
        X_quantum = preprocess_for_quantum(X_landmarks)
        self._X_train_quantum = X_quantum
        
        # Compute training kernel matrix
        n_landmarks = len(X_quantum)
        K_train = compute_kernel_matrix(
            X_quantum, X_quantum,
            self._kernel_fn,
            symmetric=True
        )
        
        # Ensure kernel matrix is positive semi-definite
        K_train = (K_train + K_train.T) / 2
        min_eig = np.min(np.linalg.eigvalsh(K_train))
        if min_eig < 0:
            K_train += (-min_eig + 1e-8) * np.eye(n_landmarks)
        
        # Get corresponding labels for Nyström landmarks
        if use_nystrom:
            y_landmarks = y_subset[::nystrom_step]
        else:
            y_landmarks = y_subset
        
        # Fit SVC with precomputed kernel
        self.svc = SVC(
            kernel='precomputed',
            C=self.C,
            probability=True,  # Enable probability estimates
            random_state=self.seed
        )
        self.svc.fit(K_train, y_landmarks)
        
        # Check number of support vectors
        n_sv = len(self.svc.support_)
        if n_sv > self.max_support_vectors:
            print(
                f"Warning: {n_sv} support vectors exceeds limit of "
                f"{self.max_support_vectors}. Consider increasing C or "
                "reducing training samples."
            )
        
        self._is_fitted = True
        return self
    
    def predict_proba(
        self,
        X: np.ndarray
    ) -> np.ndarray:
        """
        Predict probability of 'Buy' signal (class 1).
        
        Args:
            X: Test features of shape (n_samples, n_features)
            
        Returns:
            Probabilities of shape (n_samples,) in range [0, 1]
        """
        if not self._is_fitted:
            raise RuntimeError("QSVM must be fitted before prediction")
        
        # Preprocess for quantum encoding
        X_quantum = preprocess_for_quantum(X)
        
        # Compute kernel matrix between test and training data
        K_test = compute_kernel_matrix(
            X_quantum,
            self._X_train_quantum,
            self._kernel_fn,
            symmetric=False
        )
        
        # Get probability estimates
        # predict_proba returns (n_samples, 2)
        probas = self.svc.predict_proba(K_test)[:, 1]
        
        return probas
    
    def predict(
        self,
        X: np.ndarray,
        threshold: float = 0.5
    ) -> np.ndarray:
        """
        Predict binary labels using probability threshold.
        
        Args:
            X: Test features of shape (n_samples, n_features)
            threshold: Decision threshold for Buy signal
            
        Returns:
            Binary predictions of shape (n_samples,)
        """
        probas = self.predict_proba(X)
        return (probas >= threshold).astype(np.int32)
    
    def get_n_support_vectors(self) -> int:
        """Get the number of support vectors after fitting."""
        if not self._is_fitted:
            raise RuntimeError("QSVM must be fitted first")
        return len(self.svc.support_)


def create_and_fit_qsvm(
    X: np.ndarray,
    y: np.ndarray,
    n_qubits: int = N_QUBITS,
    n_layers: int = 2,
    max_support_vectors: int = MAX_SUPPORT_VECTORS,
    n_training_samples: int = DEFAULT_TRAINING_SUBSET,
    nystrom_step: int = NYSTROM_SUBSAMPLE_STEP,
    C: float = 1.0,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Convenience function to create and fit a QSVM.
    
    Args:
        X: Training features of shape (n_samples, n_features)
        y: Binary labels of shape (n_samples,)
        n_qubits: Number of qubits
        n_layers: ZZ feature map layers
        max_support_vectors: Max SVs warning threshold
        n_training_samples: Training subset size
        nystrom_step: Nyström subsampling step
        C: SVC regularization
        seed: Random seed
        
    Returns:
        Dictionary with:
        - 'model': Fitted QSVM
        - 'n_support_vectors': Number of support vectors
        - 'training_samples': Number of training samples used
    """
    qsvm = QSVM(
        n_qubits=n_qubits,
        n_layers=n_layers,
        max_support_vectors=max_support_vectors,
        C=C,
        seed=seed
    )
    
    qsvm.fit(
        X, y,
        use_nystrom=True,
        n_training_samples=n_training_samples,
        nystrom_step=nystrom_step
    )
    
    return {
        'model': qsvm,
        'n_support_vectors': qsvm.get_n_support_vectors(),
        'training_samples': min(n_training_samples, len(X))
    }
